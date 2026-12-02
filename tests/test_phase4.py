import importlib.util
import inspect
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from bluecad_cost.contrastive import infonce_logits, infonce_loss
from bluecad_cost.partial import discover_blocks, select_scope

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Parameter:
    def __init__(self, n): self.n, self.requires_grad = n, True
    def numel(self): return self.n


class Module:
    def __init__(self, n=0, children=None):
        self.own = [Parameter(n)] if n else []
        self.children = children or {}
    def parameters(self):
        yield from self.own
        for child in self.children.values(): yield from child.parameters()
    def named_modules(self, prefix=''):
        yield prefix, self
        for name, child in self.children.items():
            yield from child.named_modules(f'{prefix}.{name}' if prefix else name)


class ModuleList(Module):
    def __init__(self, modules):
        self.modules = modules
        super().__init__(children={str(i): m for i, m in enumerate(modules)})
    def __len__(self): return len(self.modules)
    def __iter__(self): return iter(self.modules)


class InfoNCETests(unittest.TestCase):
    def test_perfect_match_is_near_zero(self):
        # Identical orthonormal pairs: each anchor's own render wins by a
        # wide margin at a small temperature.
        d = [[1.0, 0.0], [0.0, 1.0]]
        self.assertLess(infonce_loss(d, d, [1, 1], temperature=0.01), 1e-9)

    def test_swapped_renders_are_expensive(self):
        d = [[1.0, 0.0], [0.0, 1.0]]
        r = [[0.0, 1.0], [1.0, 0.0]]
        # Each anchor's positive has cosine 0, the negative cosine 1:
        # loss = log(exp(0) + exp(1/0.07)) - 0 ~= 1/0.07.
        self.assertAlmostEqual(infonce_loss(d, r, [1, 1]), 1 / 0.07, places=5)

    def test_negative_pairs_are_not_anchors(self):
        d = [[1.0, 0.0], [0.0, 1.0]]
        r = [[0.0, 1.0], [1.0, 0.0]]
        # Only anchor 0 counts: its positive (r0) has cosine 0, the other
        # render cosine 1 -> same value as the two-anchor swapped case.
        self.assertAlmostEqual(infonce_loss(d, r, [1, 0]), 1 / 0.07, places=5)
        self.assertEqual(infonce_loss(d, r, [0, 0]), 0.0)

    def test_temperature_scales_logits(self):
        import math
        d = [[1.0, 0.0], [0.0, 1.0]]
        r = [[0.0, 1.0], [1.0, 0.0]]
        # Logits are [0, 2] per anchor, positive logit 0:
        # loss = log(exp(0) + exp(2)) - 0 = log(1 + e^2).
        self.assertAlmostEqual(infonce_loss(d, r, [1, 1], temperature=0.5),
                               math.log(1 + math.e ** 2), places=9)
        logits = infonce_logits(d, r, temperature=0.5)
        self.assertAlmostEqual(float(logits[0][1]), 2.0)

    def test_validation(self):
        with self.assertRaises(ValueError): infonce_loss([[1.0]], [[1.0]], [1], temperature=0)
        with self.assertRaises(ValueError): infonce_loss([[1.0, 0.0]], [[1.0, 0.0]], [2])
        with self.assertRaises(ValueError): infonce_loss([[0.0, 0.0]], [[1.0, 0.0]], [1])
        with self.assertRaises(ValueError): infonce_loss([[1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]], [1])


class EG2LossOptionTests(unittest.TestCase):
    def test_train_steps_defaults_keep_bce(self):
        module = load_script('train_embeddinggemma_partial')
        params = inspect.signature(module.train_steps).parameters
        self.assertEqual(params['loss_kind'].default, 'bce')
        self.assertEqual(params['temperature'].default, 0.07)

    def test_help_lists_loss_options(self):
        out = subprocess.run(
            [sys.executable, str(ROOT / 'scripts' / 'train_embeddinggemma_partial.py'), '--help'],
            capture_output=True, text=True)
        self.assertEqual(out.returncode, 0)
        self.assertIn('--loss {bce,infonce}', out.stdout)
        self.assertIn('--temperature', out.stdout)


class SigLIP2PartialTests(unittest.TestCase):
    def setUp(self):
        self.module = load_script('train_siglip2_partial')

    def test_parser_defaults(self):
        args = self.module.make_parser().parse_args([])
        self.assertEqual(args.out_dir, Path('results/siglip2_partial'))
        self.assertEqual(args.seed, 0)
        self.assertIsNone(args.scope)

    def test_trainable_estimate(self):
        # Architecture arithmetic for the base model (hidden 768,
        # intermediate 3072): 2 layers x 7,087,872 + pooling head
        # 7,087,104 + post-layernorm 1,536.
        self.assertEqual(self.module.estimate_trainable_parameters(), 21_264_384)
        self.assertEqual(self.module.estimate_trainable_parameters(k=1), 14_176_512)

    def test_scope_selection_on_fake_model(self):
        layers = ModuleList([Module(10) for _ in range(12)])
        vision = Module(children={
            'encoder': Module(children={'layers': layers}),
            'post_layernorm': Module(3),
            'head': Module(7),
        })
        text = Module(100, children={'head': Module(50)})
        model = Module(children={'vision_model': vision, 'text_model': text})
        blocks = discover_blocks(model)
        self.assertEqual(list(blocks), ['vision_model.encoder.layers'])
        extra = self.module.projections(model, blocks)
        self.assertEqual(sorted(extra), ['vision_model.head', 'vision_model.post_layernorm'])
        count = select_scope(model, 'last_k:vision_model.encoder.layers:2', blocks, extra)
        self.assertEqual(count, 10 + 10 + 3 + 7)
        flags = [p.requires_grad for p in model.parameters()]
        self.assertEqual(flags, [False] * 10 + [True, True] + [True, True] + [False, False])


if __name__ == '__main__':
    unittest.main()
