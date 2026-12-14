import unittest

from equational.exploration.compress_cutoff import cutoff_guide
from equational.exploration.guides import Guide
from equational.inference.tokens import count_tokens


class GuideCutoffTests(unittest.TestCase):
    def guide(self, notes):
        return Guide("model", "theory", 0, notes, source={"target_tokens": 500})

    def test_short_and_exact_limit_text_is_preserved(self):
        notes = "A useful result.\n"
        for limit in (count_tokens(notes), 700):
            with self.subTest(limit=limit):
                original = self.guide(notes)
                result = cutoff_guide(original, limit)
                self.assertEqual(result.notes, notes)
                self.assertEqual(result.source["cutoff"]["method"], "unchanged")
                self.assertFalse(result.source["cutoff"]["truncated"])
                self.assertEqual(result.source["cutoff"]["original_guide_id"], original.id)
                self.assertNotIn("cutoff", original.source)
                self.assertEqual(cutoff_guide(result, limit).id, result.id)

    def test_last_sentence_before_cap_and_original_are_saved(self):
        complete = "First finding. Second finding (with qualifications.)"
        notes = complete + " Additional unfinished reasoning" * 100
        original = self.guide(notes)
        limit = count_tokens(complete + " Additional unfinished")
        result = cutoff_guide(original, limit)
        self.assertEqual(result.notes, complete)
        self.assertEqual(result.source["cutoff"]["original_notes"], notes)
        self.assertEqual(result.source["cutoff"]["original_tokens"], count_tokens(notes))
        self.assertEqual(result.source["cutoff"]["delivered_tokens"], count_tokens(complete))
        self.assertEqual(result.source["guide_tokens"], count_tokens(complete))
        self.assertEqual(result.source["cutoff"]["method"], "boundary")
        self.assertNotEqual(result.id, original.id)

    def test_numbering_abbreviations_and_decimals_are_not_sentence_ends(self):
        complete = "Established result."
        for introduction in ("\n3. ", " For example, e.g. ", " The value is 3.14 "):
            with self.subTest(introduction=introduction):
                notes = complete + introduction + "further reasoning " * 100
                limit = count_tokens(complete + introduction + "further reasoning")
                self.assertEqual(cutoff_guide(self.guide(notes), limit).notes, complete)

    def test_complete_bullets_without_periods(self):
        complete = "- First result\n- Second result"
        notes = complete + "\n- Further reasoning " + "continues " * 100
        limit = count_tokens(complete + "\n- Further reasoning continues")
        self.assertEqual(cutoff_guide(self.guide(notes), limit).notes, complete)

    def test_headings_and_introductions_are_not_left_dangling(self):
        complete = "Established result."
        for heading in ("## Models", "**Examples.**", "Further examples:", "3."):
            with self.subTest(heading=heading):
                notes = complete + "\n\n" + heading + "\n\n" + "more reasoning " * 100
                limit = count_tokens(complete + "\n\n" + heading + "\n\nmore reasoning")
                self.assertEqual(cutoff_guide(self.guide(notes), limit).notes, complete)

    def test_punctuation_and_blank_lines_in_math_or_code_are_protected(self):
        complete = "Established result."
        for opening, closing in ((r"\[", r"\]"), (r"\(", r"\)"), ("$$", "$$"),
                                 ("$", "$"), ("`", "`"), ("```text\n", "\n```"),
                                 ("~~~text\n", "\n~~~")):
            with self.subTest(opening=opening):
                first = complete + "\n\n" + opening + "Not a sentence.\n\n"
                notes = first + "inside the block " * 100 + closing
                limit = count_tokens(first + "inside the block")
                result = cutoff_guide(self.guide(notes), limit)
                self.assertEqual(result.notes, complete)
                self.assertEqual(result.source["cutoff"]["method"], "boundary")

    def test_closed_display_and_code_blocks_can_be_retained(self):
        for block in ("\\[\nx*y = y*x\n\\]", "$$\nx*y = y*x\n$$", "```\nx*y = y*x\n```"):
            with self.subTest(block=block):
                complete = "Established result.\n\n" + block
                notes = complete + "\n\nFurther reasoning " + "continues " * 100
                limit = count_tokens(complete + "\n\nFurther reasoning")
                self.assertEqual(cutoff_guide(self.guide(notes), limit).notes, complete)

    def test_unclosed_math_does_not_create_a_boundary(self):
        complete = "Established result."
        notes = complete + "\n\n\\[\nNot a sentence.\n\n" + "unfinished " * 100
        self.assertEqual(cutoff_guide(self.guide(notes), 25).notes, complete)

    def test_no_boundary_uses_flagged_unicode_safe_hard_cutoff(self):
        for notes in ("unpunctuated words " * 100, "🧮数学" * 100):
            with self.subTest(notes=notes[:20]):
                result = cutoff_guide(self.guide(notes), 37)
                self.assertTrue(result.notes)
                self.assertTrue(notes.startswith(result.notes))
                self.assertNotIn("\ufffd", result.notes)
                self.assertLessEqual(count_tokens(result.notes), 37)
                self.assertEqual(result.source["cutoff"]["method"], "hard")

    def test_invalid_limits_rejected(self):
        for limit in (0, -1, False, 1.5, None):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                cutoff_guide(self.guide("Notes."), limit)


if __name__ == "__main__":
    unittest.main()
