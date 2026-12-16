"""CPU-only checks for the Qwen inference-cost measurement script (v3).

The GPU paths cannot run here; these tests pin the memory-discipline
contract that fixed the L4 OOM (sdpa attention, inference-mode
forwards, last-position-only prefill logits, --mem-trace) and the
DeepStack normalization that fixed the cache-path crash on
transformers 5.24.1 (get_image_features returns per-image split
tuples grouped layer-major, not per-layer tensors).
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import measure_infer_cost_qwen as qwen


class FakeTensor:
    """Minimal tensor stand-in: shape + detach/cpu + marker identity."""

    def __init__(self, tokens, hidden=4, marker=None):
        self.shape = (tokens, hidden)
        self.marker = marker if marker is not None else (tokens, hidden)

    def detach(self):
        return self

    def cpu(self):
        return self


class FakeStackedTensor:
    """3D [layers, tokens, hidden] stand-in with layer slicing."""

    def __init__(self, layers, tokens, hidden=4):
        self.shape = (layers, tokens, hidden)

    def __getitem__(self, index):
        return FakeTensor(self.shape[1], self.shape[2], marker=('layer', index))

    def detach(self):
        return self

    def cpu(self):
        return self


def fake_is_tensor(value):
    return isinstance(value, (FakeTensor, FakeStackedTensor))


def fake_cat(tensors, dim=0):
    assert dim == 0
    hidden = tensors[0].shape[1]
    assert all(t.shape[1] == hidden for t in tensors)
    return FakeTensor(sum(t.shape[0] for t in tensors), hidden,
                      marker=tuple(t.marker for t in tensors))


def fake_extract(outputs, **kwargs):
    kwargs.setdefault('is_tensor', fake_is_tensor)
    kwargs.setdefault('cat', fake_cat)
    return qwen.extract_image_embeds(outputs, **kwargs)


def layer_major_splits(n_images=2, splits=(256, 256)):
    return [tuple(FakeTensor(splits[i], marker=f'l{k}i{i}') for i in range(n_images))
            for k in range(3)]


class DeepstackNormalizationTest(unittest.TestCase):
    def test_transformers_5241_structure(self):
        # pooler_output: tuple per image; deepstack: list[layer] of
        # tuple[per-image split tensors] (torch.split output).
        outputs = SimpleNamespace(
            pooler_output=(FakeTensor(256, marker='img0'), FakeTensor(256, marker='img1')),
            deepstack_features=[tuple(layer) for layer in layer_major_splits()],
        )
        embeds, deep = fake_extract(outputs, split_sizes=[256, 256],
                                    expected_deepstack_layers=3, expected_hidden_dim=4)
        self.assertEqual(embeds.shape, (512, 4))
        self.assertEqual(embeds.marker, ('img0', 'img1'))
        self.assertEqual([d.shape for d in deep], [(512, 4)] * 3)
        # Layer grouping preserved: layer k concatenates its own splits.
        self.assertEqual([d.marker for d in deep],
                         [('l0i0', 'l0i1'), ('l1i0', 'l1i1'), ('l2i0', 'l2i1')])

    def test_concatenated_layer_tensors(self):
        outputs = {
            'pooler_output': FakeTensor(512, marker='embeds'),
            'deepstack_features': [FakeTensor(512, marker=f'l{k}') for k in range(3)],
        }
        embeds, deep = fake_extract(outputs, split_sizes=[256, 256],
                                    expected_deepstack_layers=3)
        self.assertEqual([d.marker for d in deep], ['l0', 'l1', 'l2'])

    def test_image_major_transposed(self):
        # Unequal splits disambiguate orientation: groups are images.
        deep = [
            (FakeTensor(256, marker='l0i0'), FakeTensor(256, marker='l1i0'),
             FakeTensor(256, marker='l2i0')),
            (FakeTensor(512, marker='l0i1'), FakeTensor(512, marker='l1i1'),
             FakeTensor(512, marker='l2i1')),
        ]
        outputs = SimpleNamespace(
            pooler_output=(FakeTensor(256, marker='img0'), FakeTensor(512, marker='img1')),
            deepstack_features=deep)
        _, layers = fake_extract(outputs, split_sizes=[256, 512],
                                 expected_deepstack_layers=3)
        self.assertEqual([d.marker for d in layers],
                         [('l0i0', 'l0i1'), ('l1i0', 'l1i1'), ('l2i0', 'l2i1')])

    def test_dict_and_nested_wrappers(self):
        outputs = {
            'pooler_output': [[FakeTensor(256, marker='img0')], (FakeTensor(256, marker='img1'),)],
            'deepstack_features': {
                '2': (FakeTensor(256, marker='l2i0'), FakeTensor(256, marker='l2i1')),
                '0': {'features': (FakeTensor(256, marker='l0i0'), FakeTensor(256, marker='l0i1'))},
                '1': [(FakeTensor(256, marker='l1i0'), FakeTensor(256, marker='l1i1'))],
            },
        }
        embeds, deep = fake_extract(outputs, split_sizes=[256, 256],
                                    expected_deepstack_layers=3)
        self.assertEqual(embeds.marker, ('img0', 'img1'))
        self.assertEqual([d.marker for d in deep],
                         [('l0i0', 'l0i1'), ('l1i0', 'l1i1'), ('l2i0', 'l2i1')])

    def test_stacked_3d_tensor(self):
        outputs = SimpleNamespace(pooler_output=FakeTensor(512, marker='embeds'),
                                  deepstack_features=FakeStackedTensor(3, 512))
        _, deep = fake_extract(outputs, split_sizes=[256, 256],
                               expected_deepstack_layers=3)
        self.assertEqual([d.marker for d in deep],
                         [('layer', 0), ('layer', 1), ('layer', 2)])

    def test_tuple_output_picks_pooler_by_token_total(self):
        # ModelOutput.to_tuple order: last_hidden_state (pre-merge
        # tokens), pooler_output, deepstack_features.
        outputs = (
            FakeTensor(2048, marker='last_hidden'),
            (FakeTensor(256, marker='img0'), FakeTensor(256, marker='img1')),
            [tuple(layer) for layer in layer_major_splits()],
        )
        embeds, deep = fake_extract(outputs, split_sizes=[256, 256],
                                    expected_deepstack_layers=3)
        self.assertEqual(embeds.marker, ('img0', 'img1'))
        self.assertEqual(len(deep), 3)

    def test_single_image(self):
        outputs = SimpleNamespace(
            pooler_output=(FakeTensor(256, marker='img0'),),
            deepstack_features=[(FakeTensor(256, marker=f'l{k}i0'),) for k in range(3)])
        embeds, deep = fake_extract(outputs, split_sizes=[256],
                                    expected_deepstack_layers=3)
        self.assertEqual(embeds.shape, (256, 4))
        self.assertEqual([d.marker for d in deep], ['l0i0', 'l1i0', 'l2i0'])

    def test_wrong_layer_count_fails(self):
        outputs = SimpleNamespace(
            pooler_output=FakeTensor(512),
            deepstack_features=[FakeTensor(512), FakeTensor(512)])
        with self.assertRaises(ValueError):
            fake_extract(outputs, split_sizes=[256, 256], expected_deepstack_layers=3)

    def test_wrong_token_count_fails(self):
        outputs = SimpleNamespace(
            pooler_output=(FakeTensor(256), FakeTensor(128)),
            deepstack_features=[tuple(layer) for layer in layer_major_splits()])
        with self.assertRaises(ValueError):
            fake_extract(outputs, split_sizes=[256, 256], expected_deepstack_layers=3)

    def test_wrong_hidden_dim_fails(self):
        outputs = SimpleNamespace(
            pooler_output=FakeTensor(512, hidden=8),
            deepstack_features=[FakeTensor(512, hidden=8) for _ in range(3)])
        with self.assertRaises(ValueError):
            fake_extract(outputs, split_sizes=[256, 256], expected_deepstack_layers=3,
                         expected_hidden_dim=4)

    def test_mixed_tensor_and_group_fails(self):
        outputs = SimpleNamespace(
            pooler_output=FakeTensor(512),
            deepstack_features=[FakeTensor(512),
                                (FakeTensor(256), FakeTensor(256)),
                                FakeTensor(512)])
        with self.assertRaises(TypeError):
            fake_extract(outputs, split_sizes=[256, 256], expected_deepstack_layers=3)

    def test_detach_cpu_rejects_tuple(self):
        # Regression: v2 called .detach() on split tuples.
        with self.assertRaises(TypeError):
            qwen.detach_cpu_tensors([(FakeTensor(256), FakeTensor(256))])
        self.assertEqual(qwen.detach_cpu_tensor(FakeTensor(256)).shape, (256, 4))


class QwenMeasureConfigTest(unittest.TestCase):
    def test_version_and_attention(self):
        self.assertEqual(qwen.MEASURE_VERSION, 4)
        self.assertEqual(qwen.ATTN_IMPLEMENTATION, 'sdpa')

    def test_summary_fields_record_attention_and_mem_trace(self):
        for field in ('attn_implementation', 'mem_trace', 'mem_trace_growth_gb'):
            self.assertIn(field, qwen.SUMMARY_FIELDS)

    def test_summary_fields_record_adapter_smoke(self):
        for field in ('adapter_modules_expected', 'adapter_modules_matched',
                      'adapter_b_norm_median', 'probe_logit_max_abs_diff',
                      'adapter_smoke_pass'):
            self.assertIn(field, qwen.SUMMARY_FIELDS)

    def test_expected_adapter_sha_flag(self):
        parser = qwen.make_parser()
        args = parser.parse_args(['--condition', 'qwen_ft'])
        self.assertIsNone(args.expected_adapter_sha256)
        args = parser.parse_args(['--condition', 'qwen_ft',
                                  '--expected-adapter-sha256', 'abc'])
        self.assertEqual(args.expected_adapter_sha256, 'abc')

    def test_mem_trace_flag(self):
        parser = qwen.make_parser()
        args = parser.parse_args(['--condition', 'qwen_zs'])
        self.assertFalse(args.mem_trace)
        args = parser.parse_args(['--condition', 'qwen_zs', '--mem-trace'])
        self.assertTrue(args.mem_trace)

    def test_fingerprint_covers_memory_settings(self):
        base = qwen.block_fingerprint('qwen_zs', 'rev', '', 'task1', 'nocache',
                                      1, 50, 20, 2000)
        traced = qwen.block_fingerprint('qwen_zs', 'rev', '', 'task1', 'nocache',
                                        1, 50, 20, 2000, mem_trace=True)
        self.assertNotEqual(base, traced)
        again = qwen.block_fingerprint('qwen_zs', 'rev', '', 'task1', 'nocache',
                                       1, 50, 20, 2000)
        self.assertEqual(base, again)

    def test_source_uses_inference_mode_and_sdpa(self):
        source = Path(qwen.__file__).read_text()
        self.assertIn("attn_implementation=ATTN_IMPLEMENTATION", source)
        self.assertIn("torch.inference_mode()", source)
        # Prefill must not materialize full-sequence logits.
        self.assertIn("out.last_hidden_state[:, -1:, :]", source)
        self.assertNotIn("outputs.logits[:, -1, :]\n        generated", source)


if __name__ == '__main__':
    unittest.main()
