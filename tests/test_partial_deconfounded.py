import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = load_script('analyze_partial_deconfounded')

ITEMS = [
    {'id': 'i1', 'answer': 'yes', 'meta': {'tier': 'positive'}},
    {'id': 'i2', 'answer': 'yes', 'meta': {'tier': 'positive'}},
    {'id': 'i3', 'answer': 'no', 'meta': {'tier': 'easy_neg'}},
    {'id': 'i4', 'answer': 'no', 'meta': {'tier': 'hard_neg'}},
    {'id': 'i5', 'answer': 'no', 'meta': {'tier': 'easy_neg'}},
]
STRATUM = {('task1', 'i1'): 'clean', ('task1', 'i2'): 'clean',
           ('task1', 'i3'): 'clean', ('task1', 'i4'): 'clean',
           ('task1', 'i5'): 'train_overlap'}
PREDS_A = {'i1': {'pred': 'yes'}, 'i2': {'pred': 'no'}, 'i3': {'pred': 'no'},
           'i4': {'pred': 'yes'}, 'i5': {'pred': 'no'}}
PREDS_B = {'i1': {'pred': 'no'}, 'i2': {'pred': 'yes'}, 'i3': {'pred': 'no'},
           'i4': {'pred': 'no'}, 'i5': {'pred': 'yes'}}


def find(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


class PartialDeconfoundedTests(unittest.TestCase):
    def test_paired_counts(self):
        self.assertEqual(mod.paired_counts(ITEMS, PREDS_A, PREDS_B, 'task1'),
                         (1, 0, 2, 2))

    def test_mcnemar_row_balanced_discordants(self):
        row = mod.mcnemar_row('task1', ITEMS, PREDS_A, PREDS_B)
        self.assertEqual(row['accuracy_partial'], 0.6)
        self.assertEqual(row['accuracy_frozen_eg2'], 0.6)
        self.assertEqual(row['accuracy_difference_partial_minus_frozen'], 0.0)
        self.assertEqual(row['mcnemar_exact_p'], 1.0)

    def test_fmt_p_keeps_tiny_p(self):
        self.assertEqual(mod.fmt_p(0.053647), 0.053647)
        self.assertEqual(mod.fmt_p(8.15e-08), 8.15e-08)
        self.assertEqual(mod.fmt_p(0.0), 0.0)

    def test_deconfounded_rows_all_negative_stratum(self):
        rows = mod.deconfounded_rows('task1', ITEMS, PREDS_A, STRATUM)
        train_all = find(rows, stratum='train_overlap', subset='all')[0]
        self.assertEqual((train_all['n'], train_all['correct'], train_all['accuracy']),
                         (1, 1, 1.0))
        self.assertEqual(train_all['balanced_accuracy'], '')
        self.assertIn('no positive items', train_all['note'])
        clean_all = find(rows, stratum='clean', subset='all')[0]
        self.assertEqual((clean_all['n'], clean_all['correct']), (4, 2))
        self.assertEqual(clean_all['sensitivity'], 0.5)
        self.assertEqual(clean_all['specificity'], 0.5)
        self.assertEqual(clean_all['balanced_accuracy'], 0.5)
        self.assertEqual(find(rows, stratum='clean', subset='easy_neg')[0]['accuracy'], 1.0)
        self.assertEqual(find(rows, stratum='clean', subset='hard_neg')[0]['accuracy'], 0.0)
        all_all = find(rows, stratum='all', subset='all')[0]
        self.assertEqual(all_all['accuracy'], 0.6)
        self.assertAlmostEqual(all_all['balanced_accuracy'], 0.583333, places=6)


if __name__ == '__main__':
    unittest.main()
