"""SecondLook: a second-opinion search engine for hard medical cases.

POST /search takes a patient story and returns possible diagnoses to consider, each backed by
published cases. Start it with `make serve`. The numbered steps in search() match the README diagram.
"""
import os

import openai
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

import llm
import retrieval
import retrieval_demo
import safety
from retrieval import CASES

POOL = 50  # dense top 50 and BM25 top 50 go into each fusion
ROUTE_A_KEEP = 10  # fused "similar patient" cases the reranker reads
ROUTE_B_KEEP = 5  # cases the reranker reads for each proposed diagnosis
CASE_CHARS = 8000  # the reranker reads at most this much of a case (99% of cases are shorter)
# Route B: the LLM proposes diagnoses and each one is looked up in the index. Off by default, so that
# candidates come from retrieved patients only. Turn it on for every search with PROPOSE_DIAGNOSES=1,
# or for one search with "propose": true in the request (the checkbox on the page).
PROPOSE_DIAGNOSES = os.environ.get("PROPOSE_DIAGNOSES") == "1"


def model_version(propose):
    return (f"{len(CASES)} PMC-Patients cases | {retrieval.EMBEDDER} | {llm.EXTRACT_MODEL} + {llm.RERANK_MODEL}"
            f" | LLM-proposed diagnoses {'on' if propose else 'off'}")


MODEL_VERSION = model_version(PROPOSE_DIAGNOSES)
BY_UID = {c["uid"]: c for c in CASES}

app = FastAPI(title="SecondLook")
app.include_router(retrieval_demo.router)  # /retrieval: the Part B search check, no LLM


class Query(BaseModel):
    story: str = Field(min_length=1, max_length=8000)
    propose: bool | None = None  # route B for this search; None means "use PROPOSE_DIAGNOSES"


def case_ref(case, **extra):
    return {"uid": case["uid"], "pmcid": case["pmcid"], "title": case["title"], "url": case["url"], **extra}


def build_candidate(cand, is_proposed, route_a_uids):
    """Turn one validated reranker candidate into the shape the API returns."""
    cases, tests = [], []
    for cited in cand["cases"]:
        case = BY_UID[cited["id"]]
        cases.append(case_ref(case, quote=cited["quote"]))
        if cited["confirming_test"]:
            tests.append({"test": cited["confirming_test"], "source": case["pmcid"], "url": case["url"],
                          "quote": cited["test_quote"]})
    # "proposed": the LLM named it before any retrieval. "similar_patients": it was read off a retrieved
    # patient, either because nobody proposed it or because the similar-patient search found its case.
    from_patients = not is_proposed or any(cited["id"] in route_a_uids for cited in cand["cases"])
    return {
        "diagnosis": cand["diagnosis"],
        "found_by": ["similar_patients"] * from_patients + ["proposed"] * is_proposed,
        "evidence": "supported" if cases else "no_case_found",
        "supporting": cand["supporting"],
        "against": cand["against"],
        "confirming_tests": tests,
        "next_questions": cand["next_questions"],
        "cases": cases,
    }


def referral_summary(facts, candidates):
    """Plain text to copy into a referral. Built by code from validated pieces, so every cited case has a link."""
    lines = ["Referral summary. Output of a research tool, not a diagnosis.", ""]
    for status, label in [("present", "Reported findings"), ("absent", "Reported as absent")]:
        values = [f["value"] for f in facts if f["status"] == status]
        if values:
            lines.append(f"{label}: " + "; ".join(values))
    lines += ["", "Possible diagnoses to consider:"]
    for n, c in enumerate(candidates, start=1):
        lines.append(f"{n}. {c['diagnosis']}")
        if not c["cases"]:
            lines.append("   No supporting case found in this index.")
        for case in c["cases"]:
            lines.append(f"   Similar published patient: {case['pmcid']} {case['url']}")
        for t in c["confirming_tests"]:
            lines.append(f"   Confirmed in {t['source']} by: {t['test']} {t['url']}")
        for label, items in [("Fits", c["supporting"]), ("Does not fit", c["against"]), ("Check next", c["next_questions"])]:
            if items:
                lines.append(f"   {label}: " + "; ".join(items))
    return "\n".join(lines)


def search(story, trace=None, propose=None):
    """The whole pipeline for one story. `trace`, when given, is filled with counts the eval needs.
    `propose` turns route B on or off for this search; None means the PROPOSE_DIAGNOSES default."""
    trace = {} if trace is None else trace
    propose = PROPOSE_DIAGNOSES if propose is None else propose
    out = {"status": "ok", "message": "", "banners": [], "identifiers": [], "facts": [], "candidates": [],
           "similar_cases": [], "referral_summary": "", "model_version": model_version(propose)}

    # [1] Identifier check. It runs first, so a story that fails it is never sent to the LLM.
    out["identifiers"] = safety.find_identifiers(story)
    if out["identifiers"]:
        out["status"] = "identifiers_found"
        out["message"] = ("This text may contain patient identifiers. Remove them and search again. "
                          "Nothing was sent to the LLM and nothing was stored.")
        return out

    # [2] One LLM call: facts, clinical rewrite, proposed diagnoses (route B), flags.
    try:
        read = llm.extract(story)
    except llm.NoKey:
        read = None
    rewrite = read["clinical_rewrite"] if read else story

    # [3A] Route A, similar patients: dense on the raw story, BM25 on the clinical rewrite, fused.
    route_a = retrieval.fuse([retrieval.dense(story, POOL), retrieval.keyword(rewrite, POOL)])[:ROUTE_A_KEEP]

    if read is None:  # no API key: show what retrieval found and say that the LLM checked none of it
        out["banners"] = ["llm_mocked"]
        out["message"] = ("No OPENAI_API_KEY is set, so the LLM steps did not run. The cases below come from "
                          "retrieval alone. Nothing proposed diagnoses or checked the cases against the story.")
        out["similar_cases"] = [case_ref(CASES[i], snippet=CASES[i]["text"][:300]) for i in route_a]
        return out

    out["banners"] = [name for name in ("urgent_findings", "looks_routine") if read[name]]  # shown, never blocking
    out["facts"] = [f for f in read["facts"] if safety.quote_ok(f["source_quote"], story, min_chars=3)]

    # [3B] Route B, proposed diagnoses: dense + BM25 on "diagnosis + key facts", top few for each.
    # Skipped when route B is off: then nothing is proposed and only route A cases are read.
    proposed = {f"c{n}": c for n, c in enumerate(read["candidates"], start=1)} if propose else {}
    route_b = []
    for c in proposed.values():
        query = c["diagnosis"] + ". " + "; ".join(c["key_facts"])
        route_b += retrieval.fuse([retrieval.dense(query, POOL), retrieval.keyword(query, POOL)])[:ROUTE_B_KEEP]
    retrieved = list(dict.fromkeys(route_a + route_b))  # route A first, duplicates dropped

    # [4] Rerank and [5] group by diagnosis: one batched LLM call reads every retrieved case against the story.
    ranked = llm.rerank(story, proposed, [CASES[i] for i in retrieved], CASE_CHARS)

    # [6] Citation validator: only cases that were retrieved, only quotes that are exact substrings.
    sources = {CASES[i]["uid"]: CASES[i]["text"] for i in retrieved}
    ranked, checked, removed = safety.validate(ranked, sources)

    route_a_uids = {CASES[i]["uid"] for i in route_a}
    answered = set()
    for cand in ranked:
        is_proposed = cand["proposed_id"] in proposed
        answered.add(cand["proposed_id"])
        if cand["cases"] or is_proposed:  # an unproposed diagnosis with no surviving case has nothing to show
            out["candidates"].append(build_candidate(cand, is_proposed, route_a_uids))
    for pid, c in proposed.items():  # a proposed diagnosis the reranker skipped is still shown, marked as unsupported
        if pid not in answered:
            skipped = {"diagnosis": c["diagnosis"], "supporting": c["key_facts"], "against": [],
                       "next_questions": [], "cases": []}
            out["candidates"].append(build_candidate(skipped, True, route_a_uids))

    if not any(c["evidence"] == "supported" for c in out["candidates"]):
        out["status"] = "no_close_match"
        out["message"] = "No close match found in this index."
        if not propose:  # say why, and what would widen the search
            out["message"] += (f" The {len(retrieved)} most similar published cases were read against the story and none "
                               "was close enough to cite. LLM-proposed diagnoses were off for this search. Tick "
                               '"Also let the LLM propose diagnoses" to have specific diseases looked up as well.')
    if not llm.LIVE:  # the model answers came from fixtures/, so say so
        out["banners"].append("llm_mocked")
        out["message"] = (out["message"] + " No OPENAI_API_KEY is set. The model answers shown are recordings of a live "
                          "run on this example story, replayed through the citation validator.").strip()
    out["referral_summary"] = referral_summary(out["facts"], out["candidates"])
    # "proposed" is what the LLM named with no retrieval, whether or not route B used it: the eval's baseline.
    trace.update(proposed=[c["diagnosis"] for c in read["candidates"]], retrieved=len(retrieved),
                 quotes_checked=checked, quotes_removed=removed,
                 facts_dropped=len(read["facts"]) - len(out["facts"]))
    return out


@app.post("/search")
def search_endpoint(query: Query):  # the story is never logged or written to disk
    try:
        return search(query.story, propose=query.propose)
    except llm.LLMError as error:
        raise HTTPException(502, f"{error}. Nothing was stored. Try again.")
    except openai.RateLimitError:
        raise HTTPException(429, "The LLM provider's rate limit was reached. Wait a minute and search again.")
    except openai.OpenAIError as error:
        raise HTTPException(502, f"The LLM call failed ({type(error).__name__}). Nothing was stored. Try again.")


@app.get("/")
def page():
    return FileResponse("static/index.html")


@app.get("/example", response_class=PlainTextResponse)
def example():
    return llm.EXAMPLE


@app.get("/case/{uid}")
def case(uid: str):
    if uid not in BY_UID:
        raise HTTPException(404, "No such case in this index.")
    return {key: BY_UID[uid][key] for key in ("uid", "pmcid", "title", "url", "text")}
