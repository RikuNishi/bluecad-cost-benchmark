import csv
import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bluecad_cost.m7 import read_items, read_predictions


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = load_script('analyze_phase4_qwen')
BASE = ROOT / 'results' / 'phase4_qwen'
ITEMS = {t: read_items(ROOT / 'data' / 'official_items' / f'{t}_items.json')
         for t in ('task1', 'task1_dim', 'task2')}


class Phase4QwenTests(unittest.TestCase):
    def test_verify_letter_gen_passes(self):
        # Raises on any mismatch between recomputed and saved metrics.
        mod.verify_letter_gen(BASE, ITEMS)

    def test_verify_controls_passes(self):
        # Raises on any mismatch in accuracies, confusions, tuned
        # thresholds, pairwise argmax, or the letter-shift tables.
        mod.verify_controls(BASE, ITEMS)

    def test_shift_csv_matches_recomputation(self):
        with (BASE / 'shift_task2.csv').open(encoding='utf8') as f:
            rows = list(csv.DictReader(f))
        retrain = [r for r in rows if r['run'] == 'phase4_qwen_retrain']
        self.assertEqual(len(retrain), 1)
        row = retrain[0]
        preds = {r['id']: r for r in read_predictions(BASE / 'qwen3vl8b_ft' / 'task2_predictions.jsonl')}
        summary, _ = mod.FOLLOWUP.shift_analysis(ITEMS['task2'], preds)
        self.assertEqual(int(row['exact_correct']), summary['exact_correct'])
        self.assertEqual(int(row['one_past']), summary['one_past'])
        self.assertEqual(int(row['one_before']), summary['one_before'])
        self.assertEqual(int(row['shifted_back_correct']), summary['shifted_back_correct'])
        self.assertAlmostEqual(float(row['shifted_back_accuracy_all']), 0.887)
        # The retrained collapse is strictly worse than every M7 FT seed.
        m7_ft = [r for r in rows if r['run'] == 'm7' and r['condition'] == 'qwen3vl8b_ft']
        self.assertEqual(len(m7_ft), 3)
        self.assertTrue(all(float(r['one_past_share_all']) < 0.887 for r in m7_ft))

    def test_cost_ledger_total(self):
        total = 0.0
        n_rows = 0
        for line in (BASE / 'costs.jsonl').read_text(encoding='utf8').splitlines():
            if line.strip():
                total += json.loads(line)['gpu_hours']
                n_rows += 1
        self.assertEqual(n_rows, 22)
        self.assertAlmostEqual(total, 13.1912, places=3)


if __name__ == '__main__':
    unittest.main()
