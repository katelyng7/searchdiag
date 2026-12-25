# SecondLook

Similar-patient search for hard medical cases. A clinician pastes a messy patient story and gets published patients who looked like this one: what they had, how it was confirmed, and what in this patient does not fit.

**Research prototype. Not cleared for care decisions. Do not enter real patient data.**

## Run it

Python 3.11+, about 2 GB of disk.

```
make setup    # installs packages, downloads the corpus, builds the index
make serve    # open http://localhost:8000, click "Load example", tick the box under it, search
```

Put `OPENAI_API_KEY=...` in `.env` (see `.env.example`). Without a key, the example replays recorded model answers and is labeled as such.

The retrieval experiment has its own page at `/retrieval`. It uses no LLM and no key. Build commands and full results are in `REPORT.md`.

## Problem

Most illnesses are routine. The unusual case is where things get missed: the symptoms look unrelated, the doctor may never have seen the disease, and the story is long and full of details that may or may not matter. A published case often describes a near-identical patient, but keyword search only works if you already know what to search for.

**User:** a clinician stuck on a case (Track B). **Their question:** who else looked like this, what did they have, and can I check that myself?

## Solution

Every patient is unique, but someone similar has usually been seen before. SecondLook finds those patients in 167,000 published case reports and shows, for each possible diagnosis:

- the matched cases, with the exact sentence quoted and a link
- details in this patient that support it, next to details that argue against it
- the test that confirmed it in those cases, and what to ask next

It says "possible diagnoses to consider" and never says what the patient has.

## Technical approach

```
story -> identifier check -> LLM extracts facts (present / absent / unknown)
      -> retrieval: embedder + BM25, fused -> LLM checks each case against the facts
      -> citation validator (code) -> grouped, cited results
```

- **Retrieval is the core.** An embedding model and BM25 rank the cases. I fine-tuned the embedder so that "close" means "same disease" instead of "same topic," and measured it against the untrained model and BM25 with no LLM involved.
- **The LLM reads; it does not supply sources.** It extracts facts and checks retrieved cases. An optional route lets it propose diagnoses to look up. That route is off by default so it cannot mask retrieval quality.
- **The validator is code, not a prompt.** A citation survives only if the case was retrieved for this search and the quote is an exact substring of it.
- **Mocked or missing:** no-key mode replays recorded answers for the example. The fine-tuned embedder runs on the `/retrieval` page; the main app still uses the base one. Trials lookup is not built.

## How I built with AI

**Tools:** Claude (chat) to critique my plan, Claude Code to build. The app's own LLM calls go to OpenAI.

**Where it helped most:** build speed, and finding flaws in my first plan. Its safety screen would have blocked my own example patient, and it lacked the baselines needed to tell whether fine-tuning did anything.

**Where I overrode it:**
- The revised plan made the LLM propose diagnoses and used search to back them up. That buried the question I cared about, so I moved retrieval back to the center and required every score to be measured with no LLM.
- The plan was to label a few hundred cases with an LLM. I asked for labels by code (article titles matched to a disease ontology), which scaled to 32,000 cases.

**Where its output was wrong:**
- On the first live run the validator deleted every citation. The model had stitched sentences from different places into one "quote." The prompt was fixed. The validator was not loosened.
- The label matcher read "retinitis pigmentosa" as "retinitis." Found by reading 30 printed labels, fixed before training.
- The leak test passed while three documents still named their diagnosis. A second test, sharing no code with the first, caught them.

## Impact

**Does fine-tuning improve retrieval?** 31,830 cases, 2,228 diagnoses, no LLM. A hit means a same-disease patient from a different article is in the top 10.

| hit@10 | BM25 | Base embedder | Fine-tuned |
|---|---|---|---|
| Seen diseases, clean (100 queries) | 0.31 | 0.24 | 0.33 |
| Seen diseases, noisy | 0.31 | 0.24 | 0.26 |
| Unseen diseases, clean (50 queries) | 0.34 | 0.28 | 0.40 |
| Unseen diseases, noisy | 0.30 | 0.20 | 0.30 |

- **Fine-tuning beat the base embedder,** most clearly on diseases it never saw in training: hit@1 rose from 0.06 to 0.24 (95% interval on the gain: +0.08 to +0.30).
- **It did not clearly beat BM25.** Every interval against BM25 on clean queries includes 0.
- **Noise still hurts.** Distractors and shuffling cost the fine-tuned model most of its lead.

**Full app, 20-case smoke test:** the right diagnosis was in the top 5 for 17 of 20, the same as the LLM alone. For 13 of 20 it came with a published case and an exact quote. The validator removed 9 of 143 quotes. So on this test the search adds evidence, not recall.

**In deployment I would measure** time to correct diagnosis, how often clinicians open the cited cases, and what the diagnosis turned out to be.

## Limitations and risks

- **Retrieval is not good enough yet.** The right patient is in the top 10 for 30 to 40% of queries. For the example story, similar-patient search alone does not find the porphyria cases.
- **Small tests.** 50 to 100 queries give wide intervals; 20 cases cannot separate close systems.
- **Noisy labels.** A spot check of 30 found 25 right, 4 doubtful, 1 wrong.
- **The LLM has likely read these reports,** which inflates the LLM-alone number.
- **Data.** The patient input is fictional. The reference corpus is de-identified published literature (PMC-Patients, non-commercial license), which describes real patients. If that conflicts with the brief, the fallback is a synthetic corpus.
- **Safety.** A wrong match can anchor a clinician, so conflicting details are always shown. Urgent findings raise a banner and never block the search. Story text goes to a third-party LLM API, and the identifier screen will miss some identifiers.
- **Before clinical use:** clinical validation, privacy and security review, and a check against medical device rules.

## Next steps (two more weeks)

1. Fuse BM25 with the fine-tuned embedder and measure it. They fail on different queries.
2. Train at full size on a GPU. The laptop limited training to 3,000 of about 27,000 cases, short texts, and small batches.
3. Sharper tests: several hundred queries, lay-language stories, reports newer than the LLM's training data, stories with no answer in the index, and stories with one key fact flipped.
4. Have a clinician check the labels.
5. Move the fine-tuned embedder into the main app.

## Time spent

Build: about 1 hour 40 minutes (52 minutes for the app, 48 for the retrieval experiment), with Claude Code doing the typing.
Planning and review (40 min), README (15 min), and recording (15 min).