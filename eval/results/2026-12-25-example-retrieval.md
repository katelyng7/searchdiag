# Where the example story's answer sits in the main app's index

Measured on 25 Dec 2026, after the example returned no candidates with LLM-proposed diagnoses off. One story, so this is a diagnosis of one failure, not an evaluation.

The main app's index is a random 10,000 of the 167,034 PMC-Patients cases. Two of them have porphyria in the title, and 10 mention it anywhere in the text. With proposals off, the app reads only the 10 cases that rank highest after fusing the embedding search and the BM25 search.

Rank of each porphyria case for the example story (1 is best, out of 10,000):

| Case | Base embedder, raw story | BM25, clinical rewrite | Fine-tuned embedder (ft-3000), raw story |
|---|---|---|---|
| PMC7650118, acute intermittent porphyria in a patient with celiac disease | 2,187 | 678 | 1,066 |
| PMC3836393, variegate porphyria with AA amyloidosis | 5,291 | 1,076 | 2,005 |

Neither case is in the fused top 10. The 10 cases that were read are general abdominal-pain cases (for example "An Unusual Case of Abdominal Pain", superior mesenteric artery syndrome, abdominal epilepsy).

What this says:

- Similar-patient search alone does not find this answer in this index, with either embedder. The fine-tuned embedder roughly halves the rank, which is far from enough.
- The two published porphyria patients do not look like the example patient. The acute intermittent porphyria case presented with weakness of all four limbs in a patient with celiac disease.
- With proposals on, the LLM names acute intermittent porphyria, the app looks it up by name, and the reranker cites PMC7650118 with an exact quote.

The fine-tuned ranks come from embedding the same 10,000 title-plus-text documents with `models/ft-3000`. The main app does not use that model.
