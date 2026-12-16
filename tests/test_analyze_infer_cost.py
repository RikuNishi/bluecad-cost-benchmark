import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'analyze_infer_cost', ROOT / 'scripts' / 'analyze_infer_cost.py')
ANALYZE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYZE)


def row(item_id, answer, pred, total_ms, **extra):
    base = {'id': item_id, 'answer': answer, 'pred': pred,
            'total_ms': str(total_ms)}
    base.update(extra)
    return base


class TestRecomputeBlockMetrics(unittest.TestCase):
    def test_accuracy_answer_rate_and_latency(self):
        rows = [
            row('a', 'yes', 'yes', 10),
            row('b', 'no', 'yes', 20),
            row('c', 'yes', '', 30),
            row('d', 'no', 'no', 40),
        ]
        rec = ANALYZE.recompute_block_metrics(rows, 'task1')
        self.assertEqual(rec['n_items'], 4)
        self.assertEqual(rec['n_answered'], 3)
        self.assertEqual(rec['accuracy_all'], 0.5)
        self.assertAlmostEqual(rec['accuracy_answered'], 2 / 3)
        self.assertEqual(rec['answer_rate'], 0.75)
        self.assertEqual(rec['latency_mean_ms'], 25.0)
        self.assertEqual(rec['latency_p50_ms'], 25.0)


class TestAgreementRow(unittest.TestCase):
    def test_flip_breakdown(self):
        pairs = [
            (1, row('a', 'yes', 'yes', 1), row('a', 'yes', 'no', 1)),
            (1, row('b', 'no', 'yes', 1), row('b', 'no', 'no', 1)),
            (1, row('c', 'A', 'B', 1), row('c', 'A', 'C', 1)),
            (1, row('d', 'B', 'B', 1), row('d', 'B', 'B', 1)),
        ]
        out = ANALYZE.agreement_row('qwen_zs', 'task2', pairs)
        self.assertEqual(out['agreement_rate'], 0.25)
        self.assertEqual(out['n_flips'], 3)
        self.assertEqual(out['nocache_only_correct'], 1)
        self.assertEqual(out['cache_only_correct'], 1)
        self.assertEqual(out['both_wrong_flips'], 1)
        self.assertEqual(out['accuracy_diff_cache_minus_nocache'], 0.0)


class TestBreakeven(unittest.TestCase):
    def test_crossing_and_never(self):
        n, _ = ANALYZE.breakeven(100.0, 1.0, 0.0, 2.0)
        self.assertEqual(n, 100)
        n, note = ANALYZE.breakeven(100.0, 2.0, 0.0, 1.0)
        self.assertIsNone(n)
        self.assertIn('never', note)
        n, _ = ANALYZE.breakeven(0.0, 1.0, 100.0, 2.0)
        self.assertEqual(n, 0)


class TestEncoderMargin(unittest.TestCase):
    def test_task1_and_task2_margins(self):
        r1 = row('a', 'yes', 'yes', 1, score='0.75')
        self.assertAlmostEqual(
            ANALYZE.encoder_margin(r1, 'task1', 0.5), 0.25)
        r2 = row('b', 'A', 'A', 1, score_a='0.6', score_b='0.3',
                 score_c='0.2', score_d='0.1')
        self.assertAlmostEqual(
            ANALYZE.encoder_margin(r2, 'task2', None), 0.3)


if __name__ == '__main__':
    unittest.main()
