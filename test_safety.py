"""Tests for the identifier screen and the citation validator. No index or API key needed."""
import unittest
from pathlib import Path

from safety import find_identifiers, quote_ok, validate

SOURCE = "A 28-year-old woman had recurrent abdominal pain. Urinary porphobilinogen was markedly elevated."


def kinds(text):
    return {found["type"] for found in find_identifiers(text)}


class IdentifierScreen(unittest.TestCase):
    def test_finds_each_kind_of_identifier(self):
        examples = [
            ("email", "send results to jane.roe@example.org please"),
            ("phone number", "call (617) 555-0142 with results"),
            ("phone number", "cell 617-555-0142"),
            ("social security number", "SSN 078-05-1120 on file"),
            ("full date", "admitted 03/14/2024 with pain"),
            ("full date", "seen on March 14, 2024"),
            ("full date", "seen on 14 Mar 2024"),
            ("full date", "admitted 2024-03-14"),
            ("birth date", "DOB unknown"),
            ("birth date", "her date of birth is in the chart"),
            ("record number", "MRN: 00123456"),
            ("record number", "medical record number 4471-22"),
            ("name", "Mrs. Alvarez came back today"),
            ("name", "the patient name is Dana"),
            ("address", "lives at 42 Maple Street with her partner"),
        ]
        for kind, text in examples:
            self.assertIn(kind, kinds(text), text)

    def test_ordinary_clinical_text_is_not_blocked(self):
        for text in [
            "BP 170/105, HR in the 120s, sodium 124 then 127",
            "32 yo woman, third ER visit in four months",
            "CT abdomen x2 normal, lipase 40 U/L, WBC 14,200",
            "pain since March, worse through 2024",
            "loratadine 10 mg daily, last dose 2 days ago",
            "ST elevation in V2 to V4, troponin 0.04",
            "creatinine 1.2 mg/dL, eGFR 61, ratio 3-2-1",
            "born at 38 weeks by cesarean, now 6 years old",
            "family history unknown because she was adopted",
        ]:
            self.assertEqual(find_identifiers(text), [], text)

    def test_example_story_is_not_blocked(self):
        self.assertEqual(find_identifiers(Path("example_story.txt").read_text()), [])

    def test_returns_the_matched_text(self):
        self.assertEqual(find_identifiers("cell 617-555-0142"), [{"type": "phone number", "text": "617-555-0142"}])


class CitationValidator(unittest.TestCase):
    def candidate(self, **case):
        base = {"id": "1-1", "quote": "Urinary porphobilinogen was markedly elevated.", "confirming_test": "", "test_quote": ""}
        return [{"diagnosis": "acute intermittent porphyria", "cases": [{**base, **case}]}]

    def run_validator(self, **case):
        cleaned, checked, removed = validate(self.candidate(**case), {"1-1": SOURCE})
        return cleaned[0]["cases"], checked, removed

    def test_exact_quote_is_kept(self):
        cases, checked, removed = self.run_validator()
        self.assertEqual(len(cases), 1)
        self.assertEqual((checked, removed), (1, 0))

    def test_paraphrased_quote_is_removed(self):
        cases, checked, removed = self.run_validator(quote="Urine porphobilinogen was markedly elevated.")
        self.assertEqual(cases, [])
        self.assertEqual((checked, removed), (1, 1))

    def test_quote_with_changed_case_or_spacing_is_removed(self):
        for quote in ["urinary porphobilinogen was markedly elevated.", "Urinary  porphobilinogen was markedly elevated."]:
            self.assertEqual(self.run_validator(quote=quote)[0], [], quote)

    def test_case_that_was_not_retrieved_is_removed(self):
        cases, _, removed = self.run_validator(id="999-9")  # the quote is real, but the id is not in the sources
        self.assertEqual(cases, [])
        self.assertEqual(removed, 1)

    def test_quote_too_short_to_check_is_removed(self):
        self.assertEqual(self.run_validator(quote="abdominal pain")[0], [])

    def test_bad_test_quote_removes_the_test_but_keeps_the_case(self):
        cases, checked, removed = self.run_validator(confirming_test="urine PBG", test_quote="PBG was high in the urine sample")
        self.assertEqual(len(cases), 1)
        self.assertEqual((cases[0]["confirming_test"], cases[0]["test_quote"]), ("", ""))
        self.assertEqual((checked, removed), (2, 1))

    def test_good_test_quote_is_kept(self):
        cases, checked, removed = self.run_validator(
            quote="A 28-year-old woman had recurrent abdominal pain.",
            confirming_test="urinary porphobilinogen", test_quote="Urinary porphobilinogen was markedly elevated.")
        self.assertEqual(cases[0]["confirming_test"], "urinary porphobilinogen")
        self.assertEqual((checked, removed), (2, 0))

    def test_input_is_not_modified(self):
        candidates = self.candidate(quote="not in the source at all, anywhere")
        validate(candidates, {"1-1": SOURCE})
        self.assertEqual(len(candidates[0]["cases"]), 1)

    def test_quote_ok_needs_an_exact_substring(self):
        self.assertTrue(quote_ok("recurrent abdominal pain", SOURCE))
        self.assertFalse(quote_ok("recurrent belly pain, as above", SOURCE))
        self.assertFalse(quote_ok("", SOURCE))  # an empty string is a substring of anything; the length rule stops it
        self.assertTrue(quote_ok("pain", SOURCE, min_chars=3))  # short quotes are allowed for facts from the story


if __name__ == "__main__":
    unittest.main()
