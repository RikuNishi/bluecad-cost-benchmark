"""Unit tests for the pure (GPU-free) helpers in eval_qwen_controls.py."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import eval_qwen_controls as eqc


class FakeTokenizer:
    """Minimal tokenizer stub: encode returns fixed ids per surface form."""

    TABLE = {'Yes': [111], ' Yes': [222], 'No': [333], ' No': [444]}

    def encode(self, text, add_special_tokens=False):
        return list(self.TABLE[text])


class TestResolveYesNoIds(unittest.TestCase):
    def test_prefers_plain_forms(self):
        yes, no, how = eqc.resolve_yes_no_ids(FakeTokenizer())
        self.assertEqual((yes, no), (111, 333))
        self.assertEqual(how, 'plain/plain')

    def test_falls_back_to_leading_space(self):
        class NoPlain(FakeTokenizer):
            TABLE = {'Yes': [111, 999], ' Yes': [222], 'No': [333, 999], ' No': [444]}

        yes, no, how = eqc.resolve_yes_no_ids(NoPlain())
        self.assertEqual((yes, no), (222, 444))
        self.assertEqual(how, 'leading-space/leading-space')

    def test_raises_when_no_single_token(self):
        class Multi(FakeTokenizer):
            TABLE = {'Yes': [1, 2], ' Yes': [3, 4], 'No': [5], ' No': [6]}

        with self.assertRaises(ValueError):
            eqc.resolve_yes_no_ids(Multi())


class TestTuneThreshold(unittest.TestCase):
    def test_perfect_separation(self):
        t, acc = eqc.tune_threshold([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
        self.assertEqual(acc, 1.0)
        self.assertGreaterEqual(t, 0.2)
        self.assertLessEqual(t, 0.8)

    def test_tie_breaks_toward_half(self):
        # Every threshold in [0.3, 0.7] gives the same accuracy; 0.5 must win.
        t, acc = eqc.tune_threshold([0.3, 0.7], [0, 1])
        self.assertEqual(acc, 1.0)
        self.assertEqual(t, 0.5)

    def test_imperfect_case(self):
        # Best threshold is 0.85 (midpoint of 0.8/0.9): 3 of 4 correct.
        t, acc = eqc.tune_threshold([0.9, 0.1, 0.8, 0.2], [1, 1, 0, 0])
        self.assertEqual(acc, 0.75)
        self.assertAlmostEqual(t, 0.85)

    def test_empty_input(self):
        t, acc = eqc.tune_threshold([], [])
        self.assertEqual((t, acc), (0.5, 0.0))


class TestConfusion(unittest.TestCase):
    def test_counts(self):
        c = eqc.confusion_from([0.9, 0.4, 0.6, 0.1], [1, 0, 0, 1], 0.5)
        self.assertEqual(c, {'tp': 1, 'tn': 1, 'fp': 1, 'fn': 1})


class TestArgmaxCandidate(unittest.TestCase):
    def test_picks_max(self):
        self.assertEqual(eqc.argmax_candidate([0.1, 0.7, 0.4, 0.2]), 1)

    def test_ties_go_to_earliest(self):
        self.assertEqual(eqc.argmax_candidate([0.5, 0.5, 0.5, 0.5]), 0)


class TestLetterShiftTable(unittest.TestCase):
    def test_counts(self):
        table = eqc.letter_shift_table(
            ['B', 'C', 'D', 'B', None], ['A', 'B', 'D', 'C'], ['A', 'B', 'D', 'C'])
        self.assertEqual(table['n'], 4)
        self.assertEqual(table['agree'], 1)
        self.assertEqual(table['letter_one_past_argmax'], 2)
        self.assertEqual(table['letter_one_before_argmax'], 1)
        self.assertEqual(table['other'], 0)
        self.assertEqual(table['argmax_correct'], 4)
        self.assertEqual(table['letter_one_past_when_argmax_correct'], 2)


class TestMessagesFor(unittest.TestCase):
    def test_train_variant_uses_system_prompt_and_drawing_first(self):
        msgs = eqc.messages_for('task1', {}, 'train', 'DRAW', 'RENDER')
        self.assertEqual(msgs[0]['role'], 'system')
        self.assertIn('mechanical engineer', msgs[0]['content'][0]['text'])
        user_images = [c['image'] for c in msgs[1]['content'] if c['type'] == 'image']
        self.assertEqual(user_images, ['DRAW', 'RENDER'])
        self.assertIn('first image is a 2D', msgs[1]['content'][2]['text'])

    def test_eval_variant_has_no_system_prompt_and_render_first(self):
        msgs = eqc.messages_for('task1', {}, 'eval', 'DRAW', 'RENDER')
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]['role'], 'user')
        user_images = [c['image'] for c in msgs[0]['content'] if c['type'] == 'image']
        self.assertEqual(user_images, ['RENDER', 'DRAW'])


class TestConstants(unittest.TestCase):
    def test_pinned_revision_is_m4_revision(self):
        self.assertEqual(eqc.PINNED_REVISION,
                         '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b')

    def test_prompts_match_training_and_eval_scripts(self):
        import train_qwen_lora
        import run_qwen_eval
        self.assertEqual(eqc.SYSTEM_PROMPT, train_qwen_lora.SYSTEM_PROMPT)
        self.assertEqual(eqc.QUESTION, train_qwen_lora.QUESTION)
        self.assertEqual(eqc.EVAL_PROMPT, run_qwen_eval.PROMPTS['task1_verification'])


if __name__ == '__main__':
    unittest.main()
