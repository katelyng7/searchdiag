"""Search over the cached index: dense (embeddings), keyword (BM25), and rank fusion."""
import json

import bm25s
import numpy as np
from sentence_transformers import SentenceTransformer

from build_index import EMBEDDER  # the query must be embedded by the same model as the index

CASES = [json.loads(line) for line in open("data/cases.jsonl")]
EMB = np.load("data/emb.npy")  # one unit-length row per case, in the same order as CASES
DOCS = [c["title"] + "\n" + c["text"] for c in CASES]

_model = SentenceTransformer(EMBEDDER)
_bm25 = bm25s.BM25()
_bm25.index(bm25s.tokenize(DOCS, stopwords="en", show_progress=False), show_progress=False)


def dense(text, k):
    """The k cases whose embeddings are closest to the text. Returns positions in CASES."""
    query = _model.encode([text], normalize_embeddings=True)[0]
    return np.argsort(-(EMB @ query))[:k].tolist()  # unit vectors, so the dot product is cosine similarity


def keyword(text, k):
    """The k best BM25 matches. Cases that share no word with the text are left out."""
    tokens = bm25s.tokenize([text], stopwords="en", show_progress=False)
    ids, scores = _bm25.retrieve(tokens, k=k, show_progress=False)
    return [int(i) for i, s in zip(ids[0], scores[0]) if s > 0]


def fuse(rankings, k=60):
    """Reciprocal rank fusion: each list gives a case 1 / (k + its rank). Sum over lists, best first."""
    score = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, start=1):
            score[i] = score.get(i, 0) + 1 / (k + rank)
    return sorted(score, key=score.get, reverse=True)
