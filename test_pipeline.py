"""Tests for retrieval and for the search pipeline with a fake LLM. Needs the index (`make setup`).

The LLM is always replaced by a fake here, so these tests cost nothing and never send text anywhere.
"""
import json
import unittest
from unittest import mock

import numpy as np

import app
import llm
import retrieval
from app import CASES, search
from build_index import patterns
from safety import find_identifiers

STORY = "Young woman with recurrent severe abdominal pain, vomiting, hyponatremia and dark urine."
CONTRACT = {"status", "message", "banners", "identifiers", "facts", "candidates", "similar_cases",
            "referral_summary", "model_version"}


def fake_extract(story):
    return {
        "facts": [
            {"type": "symptom", "value": "abdominal pain", "status": "present", "source_quote": "severe abdominal pain"},
            {"type": "lab", "value": "invented", "status": "present", "source_quote": "words that are not in the story"},
        ],
        "clinical_rewrite": story,
        "candidates": [
            {"diagnosis": "acute intermittent porphyria", "key_facts": ["abdominal pain", "hyponatremia", "dark urine"]},
            {"diagnosis": "lead poisoning", "key_facts": ["abdominal pain"]},
        ],
        "urgent_findings": True,
        "looks_routine": False,
    }


def fake_rerank(story, proposed, cases, case_chars):
    """Cites one real passage, one invented passage and one case that was never retrieved."""
    retrieved = {c["uid"] for c in cases}
    outsider = next(c for c in CASES if c["uid"] not in retrieved)
    real = lambda c: c["text"][:120]
    return [
        {"diagnosis": "acute intermittent porphyria", "proposed_id": "c1", "supporting": ["dark urine"],
         "against": ["no family history"], "next_questions": ["urine porphobilinogen"],
         "cases": [
             {"id": cases[0]["uid"], "quote": real(cases[0]), "confirming_test": "urine test", "test_quote": cases[0]["text"][200:260]},
             {"id": cases[1]["uid"], "quote": "This sentence was invented by the model and is in no case.", "confirming_test": "", "test_quote": ""},
             {"id": outsider["uid"], "quote": real(outsider), "confirming_test": "", "test_quote": ""},
         ]},
        {"diagnosis": "invented disease", "proposed_id": "", "supporting": [], "against": [], "next_questions": [],
         "cases": [{"id": cases[2]["uid"], "quote": "Another invented sentence that no case contains.", "confirming_test": "", "test_quote": ""}]},
        {"diagnosis": "disease read off a case", "proposed_id": "", "supporting": [], "against": [], "next_questions": [],
         "cases": [{"id": cases[3]["uid"], "quote": real(cases[3]), "confirming_test": "", "test_quote": ""}]},
        # "lead poisoning" (c2) is left out on purpose
    ]


def run(story=STORY, extract=fake_extract, rerank=fake_rerank, propose=True):
    trace = {}
    # The fakes stand in for live models, so LIVE is forced on. Without this the tests would behave
    # differently on a machine that has an API key and one that does not.
    with mock.patch.object(llm, "extract", side_effect=extract), mock.patch.object(llm, "rerank", side_effect=rerank), \
            mock.patch.object(llm, "LIVE", True), mock.patch.object(app, "PROPOSE_DIAGNOSES", propose):
        return search(story, trace), trace


class Index(unittest.TestCase):
    """The files that build_index.py wrote are what the rest of the code assumes."""

    def test_cases_and_embeddings_line_up(self):
        self.assertEqual(len(CASES), retrieval.EMB.shape[0])
        self.assertEqual(len({c["uid"] for c in CASES}), len(CASES))
        norms = np.linalg.norm(retrieval.EMB, axis=1)
        self.assertLess(abs(norms - 1).max(), 1e-3)  # unit length, so a dot product is a cosine

    def test_case_text_has_real_line_breaks(self):
        self.assertFalse([c["uid"] for c in CASES if "\\n" in c["text"] or "\\n" in c["title"]])

    def test_every_case_links_to_its_pmc_article(self):
        for c in CASES:
            self.assertRegex(c["url"], r"^https://pmc\.ncbi\.nlm\.nih\.gov/articles/PMC\d+/$")

    def test_eval_stories_are_held_out_and_do_not_name_their_diagnosis(self):
        queries = [json.loads(line) for line in open("eval/queries.jsonl")]
        index_articles = {c["pmcid"] for c in CASES}
        self.assertEqual(len(queries), 20)
        for q in queries:
            self.assertNotIn(q["pmcid"], index_articles)  # no patient from the same article is in the index
            self.assertIsNone(patterns(q)["leak"].search(q["query"]), q["diagnosis"])  # leak test
            self.assertEqual(find_identifiers(q["query"]), [])  # otherwise the screen would block the eval


class Retrieval(unittest.TestCase):
    def test_fusion_adds_reciprocal_ranks(self):
        # 1 is ranked 1st and 2nd, 3 is ranked 3rd and 1st, 2 is ranked 2nd once
        self.assertEqual(retrieval.fuse([[1, 2, 3], [3, 1]]), [1, 3, 2])

    def test_a_case_is_its_own_nearest_neighbour(self):
        for i in (0, 4321, 9999):
            self.assertEqual(retrieval.dense(retrieval.DOCS[i], 1), [i])

    def test_keyword_search_matches_the_word(self):
        hits = retrieval.keyword("porphyria", 5)
        self.assertTrue(hits)
        for i in hits:
            self.assertIn("porphyria", retrieval.DOCS[i].lower())

    def test_keyword_search_with_no_shared_word_returns_nothing(self):
        self.assertEqual(retrieval.keyword("zzqxv", 5), [])


class Pipeline(unittest.TestCase):
    def test_response_has_the_contract_fields(self):
        out, _ = run()
        self.assertEqual(set(out), CONTRACT)
        for cand in out["candidates"]:
            self.assertEqual(set(cand), {"diagnosis", "found_by", "evidence", "supporting", "against",
                                         "confirming_tests", "next_questions", "cases"})

    def test_only_checkable_citations_survive(self):
        out, trace = run()
        porphyria = out["candidates"][0]
        self.assertEqual(len(porphyria["cases"]), 1)  # the invented quote and the unretrieved case are gone
        self.assertEqual(porphyria["evidence"], "supported")
        self.assertIn(porphyria["cases"][0]["quote"], app.BY_UID[porphyria["cases"][0]["uid"]]["text"])
        self.assertEqual(len(porphyria["confirming_tests"]), 1)
        self.assertEqual((trace["quotes_checked"], trace["quotes_removed"]), (6, 3))

    def test_unproposed_diagnosis_without_a_valid_case_is_dropped(self):
        out, _ = run()
        self.assertNotIn("invented disease", [c["diagnosis"] for c in out["candidates"]])

    def test_diagnosis_read_off_a_case_is_marked_similar_patients(self):
        out, _ = run()
        found = next(c for c in out["candidates"] if c["diagnosis"] == "disease read off a case")
        self.assertEqual(found["found_by"], ["similar_patients"])

    def test_proposed_diagnosis_with_no_case_is_still_shown_and_marked(self):
        out, _ = run()
        lead = next(c for c in out["candidates"] if c["diagnosis"] == "lead poisoning")
        self.assertEqual((lead["evidence"], lead["found_by"], lead["cases"]), ("no_case_found", ["proposed"], []))
        self.assertIn("No supporting case found in this index.", out["referral_summary"])

    def test_fact_with_a_quote_that_is_not_in_the_story_is_dropped(self):
        out, trace = run()
        self.assertEqual([f["value"] for f in out["facts"]], ["abdominal pain"])
        self.assertEqual(trace["facts_dropped"], 1)

    def test_urgent_findings_is_a_banner_and_does_not_block(self):
        out, _ = run()
        self.assertEqual(out["banners"], ["urgent_findings"])
        self.assertEqual(out["status"], "ok")
        self.assertTrue(out["candidates"])

    def test_referral_summary_cites_only_surviving_cases(self):
        out, _ = run()
        kept = {case["pmcid"] for cand in out["candidates"] for case in cand["cases"]}
        cited = {word for word in out["referral_summary"].replace("\n", " ").split() if word.startswith("PMC")}
        self.assertTrue(kept)
        self.assertEqual(cited, kept)
        self.assertNotIn("invented", out["referral_summary"])

    def test_identifiers_block_before_any_llm_call(self):
        def must_not_run(*args):
            raise AssertionError("the LLM was called with text that contains identifiers")
        out, _ = run("Mrs. Alvarez, cell 617-555-0142, has belly pain.", extract=must_not_run, rerank=must_not_run)
        self.assertEqual(out["status"], "identifiers_found")
        self.assertEqual({f["type"] for f in out["identifiers"]}, {"name", "phone number"})
        self.assertEqual(out["candidates"], [])

    def test_no_supporting_case_gives_no_close_match_but_keeps_candidates(self):
        def nothing_fits(story, proposed, cases, case_chars):
            return [{"diagnosis": c["diagnosis"], "proposed_id": pid, "supporting": [], "against": [],
                     "next_questions": [], "cases": []} for pid, c in proposed.items()]
        out, _ = run(rerank=nothing_fits)
        self.assertEqual(out["status"], "no_close_match")
        self.assertEqual([c["evidence"] for c in out["candidates"]], ["no_case_found", "no_case_found"])

    def test_without_an_api_key_only_unchecked_retrieval_is_shown(self):
        def no_key(story):
            raise llm.NoKey
        out, _ = run(extract=no_key)
        self.assertEqual(out["banners"], ["llm_mocked"])
        self.assertEqual(out["candidates"], [])
        self.assertEqual(len(out["similar_cases"]), app.ROUTE_A_KEEP)

    def test_recorded_example_replays_without_a_key_and_says_so(self):
        for propose in (False, True):  # there is one recording for each setting
            with mock.patch.object(llm, "LIVE", False), mock.patch.object(app, "PROPOSE_DIAGNOSES", propose):
                out = search(llm.EXAMPLE)  # no key: the answers come from fixtures/
            self.assertIn("llm_mocked", out["banners"])
            self.assertIn("recordings", out["message"])
            for cand in out["candidates"]:  # replayed answers still go through the validator
                for case in cand["cases"]:
                    self.assertIn(case["quote"], app.BY_UID[case["uid"]]["text"])
        # With proposals on, the recording has a cited case. With them off (the default) it has none:
        # no porphyria case is among the example's 10 nearest cases in the 10,000-case index.
        self.assertTrue(any(c["cases"] for c in out["candidates"]))

    def test_without_a_key_a_story_with_no_recording_calls_nothing(self):
        with mock.patch.object(llm, "LIVE", False):
            out = search(STORY)
        self.assertEqual((out["banners"], out["candidates"]), (["llm_mocked"], []))

    def test_with_proposals_off_only_similar_patients_are_read_and_shown(self):
        seen = {}
        def spy(story, proposed, cases, case_chars):
            seen.update(proposed=proposed, n=len(cases))
            return fake_rerank(story, proposed, cases, case_chars)
        out, trace = run(rerank=spy, propose=False)
        self.assertEqual(seen["proposed"], {})  # nothing is proposed to the reranker
        self.assertLessEqual(seen["n"], app.ROUTE_A_KEEP)  # and no case was looked up for a proposal
        self.assertTrue(out["candidates"])
        for cand in out["candidates"]:  # every candidate shown rests on a retrieved case
            self.assertEqual((cand["found_by"], cand["evidence"]), (["similar_patients"], "supported"))
        self.assertTrue(trace["proposed"])  # still recorded: the eval's "LLM alone" baseline

    def test_proposals_are_off_unless_asked_for(self):
        self.assertFalse(app.PROPOSE_DIAGNOSES)

    def test_one_search_can_turn_proposals_on_for_itself(self):
        with mock.patch.object(llm, "extract", side_effect=fake_extract), mock.patch.object(llm, "rerank", side_effect=fake_rerank), \
                mock.patch.object(llm, "LIVE", True), mock.patch.object(app, "PROPOSE_DIAGNOSES", False):
            asked, default = search(STORY, propose=True), search(STORY)
        self.assertIn(["proposed"], [c["found_by"] for c in asked["candidates"]])
        self.assertNotIn(["proposed"], [c["found_by"] for c in default["candidates"]])
        self.assertTrue(asked["model_version"].endswith("on") and default["model_version"].endswith("off"))

    def test_no_match_with_proposals_off_says_how_to_widen_the_search(self):
        nothing = lambda story, proposed, cases, case_chars: []
        out, _ = run(rerank=nothing, propose=False)
        self.assertEqual((out["status"], out["candidates"]), ("no_close_match", []))
        self.assertIn("LLM-proposed diagnoses were off", out["message"])

    def test_reranker_only_sees_retrieved_cases_cut_to_the_limit(self):
        seen = {}
        def spy(story, proposed, cases, case_chars):
            seen.update(n=len(cases), ids=[c["uid"] for c in cases], limit=case_chars)
            return []
        run(rerank=spy)
        self.assertEqual(len(seen["ids"]), len(set(seen["ids"])))  # no case is sent twice
        self.assertLessEqual(seen["n"], app.ROUTE_A_KEEP + 2 * app.ROUTE_B_KEEP)
        self.assertEqual(seen["limit"], app.CASE_CHARS)


if __name__ == "__main__":
    unittest.main()
