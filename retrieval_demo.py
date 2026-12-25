"""Retrieval-only demo for Part B: one story, searched with the base embedder and the fine-tuned one.

No LLM is called and nothing leaves this machine. The index is the Part B index: published cases whose
text stops before the diagnosis is named. Each has a diagnosis label from its article title, so the
page can mark which results share the diagnosis of a held-out example.

The page is at /retrieval. It needs the Part B files (make mondo ft-data ft-baseline ft-train ft-eval).
Without them the app still starts and the page says what to run.
"""
import json
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

import ft_eval
import retrieval

CHECKPOINT = Path("models/ft-3000")
TOP = 10
NOT_BUILT = "The Part B files are missing. Run: make mondo ft-data ft-baseline ft-train ft-eval"
router = APIRouter()

READY = (ft_eval.DATA / "docs.jsonl").exists() and CHECKPOINT.exists()
if READY:
    DOCS, TEST = ft_eval.load("docs"), ft_eval.load("test")
    DOC_DX = np.array([d["dx"] for d in DOCS])
    _tuned = SentenceTransformer(str(CHECKPOINT))
    _tag = f"{CHECKPOINT.name}-{ft_eval.file_hash(next(CHECKPOINT.rglob('*.safetensors')))}"
    # the same embeddings of the index that the evaluation used, loaded from its cache
    SYSTEMS = {"base": (retrieval._model, ft_eval.doc_embeddings(retrieval._model, "base", DOCS)),
               "fine_tuned": (_tuned, ft_eval.doc_embeddings(_tuned, _tag, DOCS))}


class Story(BaseModel):
    story: str = Field(min_length=1, max_length=8000)
    dx: str = ""  # the true diagnosis id when the story is a held-out example; empty for free text


def search(story, dx=""):
    """Top results from each system. With a known diagnosis, also the rank of the first case that shares it."""
    out = {}
    for name, (model, doc_emb) in SYSTEMS.items():
        scores = doc_emb @ model.encode([story], normalize_embeddings=True)[0]
        order = np.argsort(-scores)
        same = DOC_DX[order] == dx
        out[name] = {
            "first_same_diagnosis_rank": int(np.argmax(same)) + 1 if same.any() else None,
            "results": [{"rank": rank, "title": DOCS[i]["title"], "diagnosis": DOCS[i]["name"],
                         "url": f"https://pmc.ncbi.nlm.nih.gov/articles/{DOCS[i]['pmcid']}/",
                         "same_diagnosis": bool(dx) and DOCS[i]["dx"] == dx, "text": DOCS[i]["text"][:260]}
                        for rank, i in enumerate(order[:TOP].tolist(), start=1)],
        }
    return out


@router.get("/retrieval")
def page():
    return FileResponse("static/retrieval.html")


@router.get("/retrieval/results")
def results():
    """The saved evaluation, read from eval/results/. The page shows these numbers and no others."""
    files = sorted(ft_eval.RESULTS.glob("*-retrieval-final.json"))
    if not files:
        raise HTTPException(404, "No saved retrieval evaluation. Run: make ft-eval")
    saved = json.loads(files[-1].read_text())
    return {"file": str(files[-1]), **{key: saved[key] for key in ("date", "data", "rows", "bootstrap", "trained")}}


@router.get("/retrieval/example/{number}")
def example(number: int):
    if not READY:
        raise HTTPException(503, NOT_BUILT)
    q = TEST[number % len(TEST)]
    return {"number": number % len(TEST), "count": len(TEST), "set": q["set"], "dx": q["dx"], "diagnosis": q["name"],
            "title": q["title"], "clean": q["clean"], "noisy": q["noisy"]}


@router.post("/retrieval/search")
def search_endpoint(query: Story):  # the story is never logged or written to disk
    if not READY:
        raise HTTPException(503, NOT_BUILT)
    return search(query.story, query.dx)
