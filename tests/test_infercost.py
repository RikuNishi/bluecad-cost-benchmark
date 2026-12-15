import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from bluecad_cost import infercost


class TestPercentile(unittest.TestCase):
    def test_linear_interpolation(self):
        vals = [10, 20, 30, 40]
        self.assertEqual(infercost.percentile(vals, 0), 10)
        self.assertEqual(infercost.percentile(vals, 50), 25)
        self.assertEqual(infercost.percentile(vals, 95), 38.5)
        self.assertEqual(infercost.percentile(vals, 100), 40)

    def test_single_and_errors(self):
        self.assertEqual(infercost.percentile([7], 95), 7)
        with self.assertRaises(ValueError):
            infercost.percentile([], 50)
        with self.assertRaises(ValueError):
            infercost.percentile([1], 101)


class TestSummarizeLatencies(unittest.TestCase):
    def test_throughput_uses_pass_wall(self):
        s = infercost.summarize_latencies([100.0] * 1000, pass_wall_seconds=200.0)
        self.assertEqual(s['n_items'], 1000)
        self.assertEqual(s['latency_mean_ms'], 100.0)
        self.assertEqual(s['latency_p50_ms'], 100.0)
        self.assertEqual(s['throughput_qps'], 5.0)

    def test_fallback_wall_is_latency_sum(self):
        s = infercost.summarize_latencies([1000.0, 1000.0])
        self.assertEqual(s['pass_wall_seconds'], 2.0)
        self.assertEqual(s['throughput_qps'], 1.0)


class TestPowerIntegration(unittest.TestCase):
    def test_trapezoid_constant_power(self):
        samples = [(0.0, 100.0), (1.0, 100.0), (3.0, 100.0)]
        self.assertEqual(infercost.trapezoid_energy_joules(samples), 300.0)
        self.assertEqual(infercost.mean_power_watts(samples), 100.0)

    def test_trapezoid_ramp_and_monotonic_check(self):
        self.assertEqual(infercost.trapezoid_energy_joules([(0.0, 0.0), (2.0, 100.0)]), 100.0)
        with self.assertRaises(ValueError):
            infercost.trapezoid_energy_joules([(1.0, 10.0), (0.5, 10.0)])

    def test_energy_per_query_net(self):
        samples = [(0.0, 110.0), (10.0, 110.0)]
        out = infercost.energy_per_query(samples, 100, idle_power_watts=10.0,
                                         duration_seconds=10.0)
        self.assertEqual(out['energy_j_per_query_gross'], 11.0)
        self.assertEqual(out['energy_j_per_query_net'], 10.0)

    def test_energy_unmeasured_is_none(self):
        out = infercost.energy_per_query([(0.0, 100.0)], 10)
        self.assertIsNone(out['energy_j_per_query_gross'])
        self.assertIsNone(out['energy_j_per_query_net'])


class TestCumulativeCost(unittest.TestCase):
    def test_curve(self):
        rows = infercost.cumulative_costs(3600.0, 0.5, [0, 1000])
        self.assertEqual(rows[0]['total_seconds'], 3600.0)
        self.assertIsNone(rows[0]['per_query_seconds_amortized'])
        self.assertEqual(rows[1]['total_seconds'], 4100.0)
        self.assertEqual(rows[1]['total_gpu_hours'], 4100.0 / 3600.0)

    def test_breakeven(self):
        # A: 100 + 1.0n ; B: 0 + 2.0n -> cross at n=100.
        self.assertEqual(infercost.breakeven_query_count(100, 1.0, 0, 2.0), 100.0)
        # Parallel lines never cross.
        self.assertIsNone(infercost.breakeven_query_count(100, 1.0, 0, 1.0))
        # A cheaper upfront and per query: crossing at negative n.
        self.assertIsNone(infercost.breakeven_query_count(0, 1.0, 100, 2.0))
        self.assertEqual(math.ceil(infercost.breakeven_query_count(101, 1.0, 0, 2.0)), 101)


class TestSimpleYaml(unittest.TestCase):
    def test_nested_mapping_and_lists(self):
        text = """
# comment
warmup: 20
reps: 3
tasks: [task1, task2]
conditions:
  siglip2_frozen:
    encoder: siglip2
    revision: abc123
    frozen: true
    head_path: checkpoints/head.pt
notes:
  - first
  - second
empty_value:
"""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'c.yaml'
            p.write_text(text)
            cfg = infercost.load_simple_yaml(p)
        self.assertEqual(cfg['warmup'], 20)
        self.assertEqual(cfg['tasks'], ['task1', 'task2'])
        self.assertEqual(cfg['conditions']['siglip2_frozen']['encoder'], 'siglip2')
        self.assertTrue(cfg['conditions']['siglip2_frozen']['frozen'])
        self.assertEqual(cfg['notes'], ['first', 'second'])
        self.assertIsNone(cfg['empty_value'])


class TestCsvRoundtrip(unittest.TestCase):
    def test_atomic_write_and_read(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'sub' / 'rows.csv'
            infercost.write_csv_atomic(p, ['a', 'b'], [{'a': 1, 'b': 'x'}])
            rows = infercost.read_csv_rows(p)
        self.assertEqual(rows, [{'a': '1', 'b': 'x'}])


class TestAdapterSmokeHelpers(unittest.TestCase):
    def test_safetensors_keys_reads_header_only(self):
        import json as _json
        import struct as _struct
        header = {
            '__metadata__': {'format': 'pt'},
            'base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight':
                {'dtype': 'F32', 'shape': [16, 4096], 'data_offsets': [0, 262144]},
            'base_model.model.model.visual.blocks.0.attn.qkv.lora_B.weight':
                {'dtype': 'F32', 'shape': [3456, 16], 'data_offsets': [262144, 483328]},
        }
        raw = _json.dumps(header).encode()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'adapter_model.safetensors'
            p.write_bytes(_struct.pack('<Q', len(raw)) + raw + b'\x00' * 16)
            keys = infercost.safetensors_keys(p)
        self.assertEqual(len(keys), 2)
        self.assertNotIn('__metadata__', keys)

    def test_adapter_module_paths_strips_prefix_and_suffix(self):
        keys = [
            'base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight',
            'base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight',
            'base_model.model.model.visual.blocks.0.attn.qkv.lora_A.weight',
            'base_model.model.model.visual.blocks.0.attn.qkv.lora_B.weight',
            'base_model.model.lm_head.weight',
        ]
        self.assertEqual(infercost.adapter_module_paths(keys), [
            'model.language_model.layers.0.self_attn.q_proj',
            'model.visual.blocks.0.attn.qkv',
        ])

    def test_median_float(self):
        self.assertEqual(infercost.median_float([3, 1, 2]), 2)
        self.assertEqual(infercost.median_float([1, 2, 3, 4]), 2.5)
        with self.assertRaises(ValueError):
            infercost.median_float([])

    def test_smoke_check_passes_for_trained_adapter(self):
        mods = ['model.language_model.layers.0.self_attn.q_proj',
                'model.visual.blocks.0.attn.qkv']
        ok, reasons, stats = infercost.adapter_smoke_check(
            mods, mods, [0.4, 0.5], probe_logit_diff=1.7)
        self.assertTrue(ok, reasons)
        self.assertEqual(stats['adapter_modules_expected'], 2)
        self.assertEqual(stats['adapter_modules_matched'], 2)

    def test_smoke_check_rejects_smoke_adapter(self):
        # 32-sample smoke adapter: modules match but B norms and the
        # probe logit change are negligible (the v3 failure mode).
        mods = ['model.language_model.layers.0.self_attn.q_proj']
        ok, reasons, _ = infercost.adapter_smoke_check(
            mods, mods, [0.0002], probe_logit_diff=0.0005)
        self.assertFalse(ok)
        self.assertEqual(len(reasons), 2)

    def test_smoke_check_rejects_unmatched_modules(self):
        ok, reasons, stats = infercost.adapter_smoke_check(
            ['model.a', 'model.b'], ['model.a'], [0.4], probe_logit_diff=2.0)
        self.assertFalse(ok)
        self.assertEqual(stats['adapter_modules_matched'], 1)
        self.assertTrue(any('not matched' in r for r in reasons))


if __name__ == '__main__':
    unittest.main()
