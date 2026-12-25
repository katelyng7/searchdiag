"""Checks on the Part B data. They must pass before any training or evaluation.
Skipped when the data has not been built yet (`make ft-data`)."""
import json
import re
import unittest
from collections import defaultdict
from pathlib import Path

import ft_data as F

DATA = Path("data/ft")


def load(name):
    return [json.loads(line) for line in (DATA / f"{name}.jsonl").read_text().splitlines()]


@unittest.skipUnless((DATA / "leak.json").exists(), "run `make ft-data` first")
class PartBData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs, cls.test, cls.train = load("docs"), load("test"), load("train")
        cls.diseases = json.loads(Path("data/diseases.json").read_text())
        cls.leak = {dx: (re.compile(names), re.compile(abbreviations) if abbreviations else None)
                    for dx, (names, abbreviations) in json.loads((DATA / "leak.json").read_text()).items()}
        # every text a model will read, with the diagnosis it must not name
        cls.texts = ([(q["dx"], q[c], f"test {q['uid']} {c}") for q in cls.test for c in ("clean", "noisy")]
                     + [(r["dx"], r[c], f"train {r['uid']} {c}") for r in cls.train for c in ("clean", "noisy")]
                     + [(d["dx"], d["text"], f"doc {d['uid']}") for d in cls.docs])

    def names_its_diagnosis(self, dx, text):
        """A second leak check that shares no regex with the code that made the cut: the words of any
        name of the diagnosis, in order, among the words of the text."""
        haystack = " " + " ".join(F.words(text)) + " "
        for name in self.diseases[dx]["title_names"]:
            needle = " ".join(F.words(name))
            if len(needle) >= F.MIN_NAME_CHARS and f" {needle} " in haystack:
                return name
        return None

    # ----- leakage -----

    def test_no_text_names_its_own_diagnosis_by_pattern(self):
        leaks = [where for dx, text, where in self.texts if F.mentions(text, self.leak[dx])]
        self.assertEqual(leaks, [])

    def test_no_text_names_its_own_diagnosis_by_plain_words(self):
        leaks = [(where, name) for dx, text, where in self.texts for name in [self.names_its_diagnosis(dx, text)] if name]
        self.assertEqual(leaks, [])

    def test_both_leak_checks_catch_a_planted_name(self):
        q = self.test[0]
        planted = q["clean"] + " The final diagnosis was " + self.diseases[q["dx"]]["title_names"][0] + "."
        self.assertTrue(F.mentions(planted, self.leak[q["dx"]]))
        self.assertIsNotNone(self.names_its_diagnosis(q["dx"], planted))

    # ----- splits -----

    def test_split_is_by_article(self):
        test_articles = {q["pmid"] for q in self.test}
        self.assertFalse(test_articles & {d["pmid"] for d in self.docs})  # no test article is in the index
        self.assertFalse(test_articles & {r["pmid"] for r in self.train})
        diagnoses_of = defaultdict(set)
        for d in self.docs:
            diagnoses_of[d["pmid"]].add(d["dx"])
        self.assertTrue(all(len(v) == 1 for v in diagnoses_of.values()))  # an article has one label

    def test_unseen_diagnoses_never_reach_training(self):
        unseen = {q["dx"] for q in self.test if q["set"] == "unseen"}
        trainable = {d["uid"]: d for d in self.docs if d["part"] == "train"}
        self.assertFalse(unseen & {d["dx"] for d in trainable.values()})
        self.assertFalse(unseen & {r["dx"] for r in self.train})
        for r in self.train:
            self.assertIn(r["uid"], trainable)
            positive = trainable[r["positive"]]  # KeyError here would mean a positive from outside training
            self.assertEqual(positive["dx"], r["dx"])
            self.assertNotEqual(positive["pmid"], r["pmid"])  # same diagnosis, different article

    def test_test_sets_have_the_planned_shape(self):
        seen = [q for q in self.test if q["set"] == "seen"]
        unseen = [q for q in self.test if q["set"] == "unseen"]
        self.assertEqual((len(seen), len(unseen)), (F.N_SEEN, F.N_UNSEEN))
        self.assertEqual(len({q["dx"] for q in self.test}), len(self.test))  # one query per diagnosis
        trained_on = {d["dx"] for d in self.docs if d["part"] == "train"}
        self.assertTrue(all(q["dx"] in trained_on for q in seen))

    def test_every_test_query_has_a_same_diagnosis_case_from_another_article(self):
        in_index = defaultdict(set)
        for d in self.docs:
            in_index[d["dx"]].add(d["pmid"])
        for q in self.test:
            self.assertTrue(in_index[q["dx"]] - {q["pmid"]}, q["name"])

    def test_noise_changes_the_query_but_keeps_it_readable(self):
        # A short query that drew no distractor and lost no sentence can come out unchanged. That is rare.
        changed = sum(q["noisy"] != q["clean"] for q in self.test)
        self.assertGreaterEqual(changed, 0.9 * len(self.test))
        self.assertTrue(all(len(q["noisy"]) > 100 for q in self.test))


if __name__ == "__main__":
    unittest.main()
