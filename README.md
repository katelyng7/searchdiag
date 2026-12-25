# SecondLook

A second-opinion search engine for hard medical cases. A clinician pastes a messy patient story. SecondLook proposes diagnoses to consider and backs each one with published patients who had it: what they had, how it was confirmed, and what in this patient does not fit.

**This is a research prototype. It is not cleared for care decisions.**

## Run it

Needs Python 3.11 or newer and about 2 GB of disk.

```
make setup    # installs packages, downloads PMC-Patients (545 MB), builds the index
make serve    # then open http://localhost:8000, click "Load example", tick the box under it, and search
```

The box is "Also let the LLM propose diagnoses and look each one up". That route is off by default (`PROPOSE_DIAGNOSES=1 make serve` turns it on for every search). With it off, candidates come only from the 10 most similar published patients, and the example story then returns "No close match". The reason is measured in `eval/results/2026-12-25-example-retrieval.md`: the index holds two porphyria cases, and for this story they rank 2,187 and 5,291 by the base embedder and 678 and 1,076 by BM25. Similar-patient search alone does not find them. Looking the disease up by name does.

`make setup` took 2 minutes on an M4 Pro laptop with the dataset already downloaded. The first run also downloads 545 MB.

Put `OPENAI_API_KEY=...` in a file named `.env` first (see `.env.example`). Without a key the example story still works, replayed from recorded model answers and labeled as such, and any other story shows unchecked retrieval results with a banner saying so.

```
make test     # 47 unit tests (8 are skipped until the Part B data is built). The LLM is faked, so they are free and send nothing anywhere.
make eval     # 20-case smoke test with the real models
```

**The retrieval experiment (Part B)** has its own page at http://localhost:8000/retrieval. It needs no API key and calls no LLM. Build it once:

```
make mondo ft-data ft-baseline    # disease dictionary, labels, leakage tests, baseline scores
make ft-train N_CASES=300         # smoke test
make ft-train                     # 3,000 training cases
make ft-eval                      # all systems, same queries, same index
```

## Problem

Doctors already know what to do for most common illnesses. The gap is the unusual case:

- The symptoms look unrelated, and some of them are.
- One doctor may never have seen the disease.
- The story is long, messy, and full of details that may or may not matter.
- A published case may describe a near-identical patient, but keyword search needs you to already know what to search for.

The user is a clinician stuck on a case (Fabric's Track B, provider-facing), not a patient. Their question is: "Given everything I know about this patient, who else looked like this, what did they have, and can I check that myself?"

A general LLM can already suggest diagnoses. It cannot show its evidence. So the product is the evidence trail, and the list of diagnoses is its index.

## Solution

**Input:** free text, typed or dictated. No form.

**Output:**

1. Possible diagnoses to consider.
2. For each one: matched published cases, the patient details that support it, and the details that argue against it, shown side by side.
3. The test that confirmed the diagnosis in those cases, with the sentence that says so.
4. What to ask or check next.
5. A referral summary to copy, with a link for every cited case.

A diagnosis with no published match is still shown, marked "No supporting case found in this index." Hiding it would drop correct answers. Showing it unmarked would hide the missing evidence.

The wording is always "possible diagnoses to consider". The tool never says what the patient has.

## Technical approach

```
patient story
   |
   v
[1] Identifier check -- likely name / birth date / phone / record number --> block with a message
   |
   v
[2] One LLM call --> facts (present / absent / unknown, each with a quote from the story)
   |                 the story rewritten in clinical vocabulary
   |                 proposed diagnoses (route B)
   |                 flags: urgent findings, looks routine   (banners, never blocking)
   |
   +--> [3A] Dense: raw story --> embedder --> top 50  }
   +--> [3A] BM25: clinical rewrite --> top 50         }  fused with reciprocal rank fusion, keep 10
   +--> [3B] Per proposed diagnosis: dense + BM25 on "diagnosis + key facts", keep 5 each
   |
   v
[4] Rerank: one batched LLM call reads every retrieved case against the story
[5] and groups them by diagnosis, with supporting and conflicting details, the confirming test, next questions
   |
   v
[6] Citation validator --> referral summary --> UI
```

Two routes produce candidates. Route A finds similar patients and reads off their diagnoses, so it can surface a disease nobody thought to name. Route B asks the LLM for candidates and then looks for published cases of each. Every candidate from either route passes the same check: the reranker must point to a retrieved case and quote it.

**The citation validator is code, not a prompt.** A cited case survives only if its id was retrieved for this search and its quote is an exact substring of that case's text. The same rule applies to the sentence backing each confirming test, and to each fact's quote from the story. Anything else is deleted before the response is built.

### What is real, mocked, or missing

| Part | Status |
|---|---|
| Identifier screen | Real. Regular expressions. It will miss some identifiers, so the notice stays on the page. |
| LLM call for facts, rewrite, proposed diagnoses, flags | Real, `gpt-6-luna`. |
| Dense retrieval | Real. `BAAI/bge-small-en-v1.5`, not fine-tuned, NumPy dot product over 10,000 cases. |
| Keyword retrieval and fusion | Real. `bm25s` and reciprocal rank fusion. |
| Rerank and grouping | Real, one batched call to `gpt-5.4-mini`. See the note below. |
| Citation validator | Real. |
| Referral summary | Real, and built by a code template from validated pieces. No LLM writes it. |
| Running without an API key | Mocked. The example story replays recorded answers from a live run (`fixtures/`). They still pass through the validator. Any other story gets retrieval results only, with a banner. |
| "No close match" | Partly real. It is shown when the reranker finds no supporting case. No score threshold was tuned and it has not been tested on stories whose answer is absent from the index. |
| Fine-tuned embedder | Trained and measured (see "Part B" below). Shown on the `/retrieval` page. The main app still searches with the base embedder. |
| LLM-proposed diagnoses (route B) | Real. Off by default. A checkbox turns it on for one search, and `PROPOSE_DIAGNOSES=1` for all. |
| Trials lookup, specialist type | Not built. |

**Two changes from the plan, both forced by what was available.** The plan is the written spec this build started from. It is not included in this repository.

- The plan named the Claude API. The key available was an OpenAI key, so the LLM calls go to OpenAI. Model names and prices were read from the live model list and pricing page, not from memory.
- The rerank was meant to use the stronger `gpt-6.2-sol`. This account limits that model to 10,000 tokens per minute, and one rerank request is about 25,000, so the first live run failed. The rerank uses `gpt-5.4-mini`, the strongest model the account allows at that size. Changing it back is one constant in `llm.py`.

### Files

| File | What it does |
|---|---|
| `app.py` | The pipeline (`search`) and the four HTTP routes. |
| `llm.py` | The two prompts, their JSON schemas, and the one function that calls the model. |
| `retrieval.py` | Dense search, BM25 search, rank fusion. |
| `safety.py` | Identifier screen and citation validator. |
| `build_index.py` | Downloads the data, samples the index, embeds it, holds out the eval cases. |
| `eval.py` | The mini-eval. |
| `static/index.html` | The whole UI. Plain HTML and JavaScript, no dependencies. |
| `test_safety.py`, `test_pipeline.py` | Unit tests. |
| `mondo.py` | Part B. Turns the MONDO ontology file into a dictionary of disease names, synonyms and parents. |
| `ft_data.py` | Part B. Labels cases from titles, removes the answer, splits by article, adds noise. No LLM. |
| `test_ft.py` | Part B. Leakage and split tests. They run before any training or scoring. |
| `ft_eval.py` | Part B. Retrieval-only scores for BM25, the base embedder and fine-tuned checkpoints, with bootstrap intervals. |
| `ft_train.py` | Part B. The fine-tuning loop. |
| `retrieval_demo.py`, `static/retrieval.html` | Part B. The retrieval-only page. |

### API

`POST /search` with `{"story": "free text, up to 8000 characters"}` returns:

```json
{
  "status": "ok | identifiers_found | no_close_match",
  "message": "a note for the user, often empty",
  "banners": ["urgent_findings", "looks_routine", "llm_mocked"],
  "identifiers": [{"type": "phone number", "text": "617-555-0142"}],
  "facts": [{"type": "symptom", "value": "abdominal pain", "status": "present", "source_quote": "really bad belly pain"}],
  "candidates": [{
    "diagnosis": "string",
    "found_by": ["similar_patients", "proposed"],
    "evidence": "supported | no_case_found",
    "supporting": ["string"],
    "against": ["string"],
    "confirming_tests": [{"test": "string", "source": "PMCID", "url": "string", "quote": "string"}],
    "next_questions": ["string"],
    "cases": [{"uid": "string", "pmcid": "string", "title": "string", "url": "string", "quote": "string"}]
  }],
  "similar_cases": [],
  "referral_summary": "string",
  "model_version": "string"
}
```

This is the plan's schema plus `message`, `identifiers`, `similar_cases` (filled only when the LLM did not run), and a `uid` on each case so the page can fetch its text from `GET /case/{uid}` and highlight the quote.

### Data

- **Reference corpus:** [PMC-Patients](https://www.nature.com/articles/s41597-023-02814-8), about 167,000 patient summaries from published open-access case reports. The main app (Part A) indexes a seeded random sample of 10,000.
- **Licence: CC BY-NC-SA 4.0, non-commercial.** A commercial version needs different data.
- **Patient input:** the example story is a fictional composite written for this demo. It is not a paraphrase of any report.
- **Open question for Fabric.** The brief says to use only synthetic or fictional data. The patient input here is fictional. The reference corpus is de-identified public literature, but it describes real patients. If that is not acceptable, the fallback is a corpus of LLM-written fictional case reports. Retrieval works the same way, and the citations become mock links.

## How I built with AI

Built with Claude Code: one main session, plus one subagent that wrote the UI in parallel from a written contract. `NOTES.md` is the full log of where AI output was wrong and how it was corrected. The main ones:

- **The plan's model names were written from memory.** They were checked against the live account before any code used them, and the provider changed anyway. The first live run then failed on an account rate limit that no document mentioned. Each model's limit was read from response headers before choosing a replacement.
- **The reranker's quotes failed the validator, and the prompt was at fault.** On the first live run the validator deleted every cited case. The prompt had asked for "one or two sentences", and the model joined sentences from different places into one quote. This was debugged on separate validation stories, not on the demo story, and fixed by asking for a single sentence. The validator was never loosened.
- **Three of the eval cases were bad, found by reading them.** A first pass through the 20 held-out cases showed a mislabeled case and a story that gave its answer away. A later pass found "Celiac Artery Compression Syndrome" labeled as celiac disease, because a loose synonym matched. The selection rules were fixed and the set frozen before any model ran on it.
- **The corpus had escaped line breaks, found by looking at the page.** The first check in a real browser showed `\n` printed inside case text. Three quarters of the indexed cases had them, and keyword search was reading "findings.\nConsidering" as the word "nconsidering". Fixed at index build time, with a unit test so it cannot return.
- **A test that could not fail.** One generated assertion passed whatever the code did. It was replaced. A mutation check then broke the validator, the identifier screen and the evidence label on purpose, and the tests failed each time.
- **Part B: a disease name was read as the shorter name inside it.** Reading 30 printed labels showed "retinitis pigmentosa" labeled as *retinitis* and "non-Hodgkin lymphoma" as *Hodgkin lymphoma*. The matching rule was fixed before anything was trained.
- **Part B: the answer was still in three index documents.** The leak test that reused the cut's own patterns passed. A second test, written to share no code with the cut, found three documents that named their diagnosis. Some case texts break lines in the middle of a sentence, and the cut had split a name across two "sentences". Fixed before any scoring.
- **Part B: the 300-case smoke run failed three times before the long run could.** A library method had changed, then the GPU ran out of memory, then the machine went into swap. Each was fixed at small scale.
- **The UI subagent corrected five of its own mistakes**, including a guard it dropped while trimming the file and a test of its own that passed on a deliberately broken page.

## Impact

A 20-case smoke test, run once on 25 Dec 2026. Every number below is copied from `eval/results/2026-12-25.md`, and the per-case rows are in `eval/results/2026-12-25.json`. Each case is a held-out published patient whose diagnosis was cut from the text by code.

| Metric | Result |
|---|---|
| Diagnosis recall@5, LLM alone (no retrieval) | 17/20 |
| Diagnosis recall@5, full system | 17/20 |
| Right diagnosis shown with a supporting published case | 13/20 |
| Evidence rate (candidates shown that have a supporting case) | 47% |
| Citation validity before the validator (quotes that were exact) | 94% (134/143) |
| Citation validity after the validator | 100% by construction |
| Right diagnosis found by: similar patients only / proposed only / both | 1 / 10 / 6 |
| Retrieval alone, case-level hit@10: dense / BM25 / fused, raw story | 9/20 / 10/20 / 9/20 |

What this shows:

- **Retrieval did not find diagnoses the LLM missed.** The full system and the LLM alone both got 17 of 20, and they missed the same three cases. On this test the search adds evidence, not recall.
- **What the system adds is a checkable source.** For 13 of 20 cases the right diagnosis came with a published patient and an exact quote. About half of all candidates shown had no supporting case and were labeled that way.
- **The validator earned its place.** 9 of 143 quotes from the model were not exact copies or cited a case that was never retrieved, and code removed them.
- **Retrieval alone is weak.** The right diagnosis was among the 10 nearest cases about half the time, and the embedder did no better than keyword search. That gap is what Part B measures.

Twenty cases cannot separate close systems. A difference of one or two cases here is noise.

### Retrieval experiment (Part B)

**Question:** does a fine-tuned embedder find published patients with the same disease better than BM25 and the base embedder? Everything here is retrieval only. No LLM labels, rewrites, or scores anything.

**Setup.** All numbers are from `eval/results/2026-12-25-retrieval-final.json`, which also holds the data counts, the training configuration and every query's rank.

- **Labels:** article titles matched against the MONDO disease ontology (2026-12-01 release). A case is kept when its title names exactly one disease and at least 3 different articles share that disease: 32,005 of 167,034 cases, 2,228 diagnoses. A hand check of 30 random labels found 25 right, 4 doubtful and 1 wrong (`eval/results/2026-12-25-label-check.md`).
- **Answer removed:** each case text is cut at the first sentence that names its diagnosis, a synonym, an abbreviation, or a rare word from its name. This is done on both the query side and the index side. Two independent leak tests pass over every query and document.
- **Split by article.** 334 diagnoses (15%) are held out of training completely. Test queries: 100 from diagnoses seen in training and 50 from unseen diagnoses, one per diagnosis. Each has at least one same-diagnosis case from a different article in the index.
- **Index:** 31,830 cases. Every system ranks all of them.
- **Noisy queries:** by code. 0 to 6 distractor sentences inserted (old injuries, common comorbidities, incidental lab values, unrelated drugs), sentence order shuffled, 15% of sentences dropped.
- **Fine-tuning:** `bge-small-en-v1.5`, MultipleNegativesRankingLoss, 3,000 training cases covering 1,829 diagnoses, 2 epochs, learning rate 2e-5, 10% warmup, batch 16 with no diagnosis repeated in a batch. Positive: same diagnosis, different article. Hard negative: from the base embedder's top 50, a different diagnosis that is not above or below the true one in MONDO. 370 seconds on a laptop GPU.

A hit at k means a same-diagnosis case from a different article is in the top k. `ft-300` is the smoke-test checkpoint and `ft-3000` is the full run.

| Test set | Queries | Condition | System | hit@1 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|---|---|
| seen diagnoses | 100 | clean | bm25 | 0.120 | 0.230 | 0.310 | 0.181 |
| seen diagnoses | 100 | clean | base | 0.070 | 0.210 | 0.240 | 0.138 |
| seen diagnoses | 100 | clean | ft-300 | 0.090 | 0.220 | 0.310 | 0.157 |
| seen diagnoses | 100 | clean | ft-3000 | 0.100 | 0.260 | 0.330 | 0.175 |
| seen diagnoses | 100 | noisy | bm25 | 0.140 | 0.240 | 0.310 | 0.204 |
| seen diagnoses | 100 | noisy | base | 0.060 | 0.150 | 0.240 | 0.114 |
| seen diagnoses | 100 | noisy | ft-300 | 0.060 | 0.190 | 0.270 | 0.123 |
| seen diagnoses | 100 | noisy | ft-3000 | 0.060 | 0.200 | 0.260 | 0.130 |
| unseen diagnoses | 50 | clean | bm25 | 0.140 | 0.240 | 0.340 | 0.195 |
| unseen diagnoses | 50 | clean | base | 0.060 | 0.240 | 0.280 | 0.147 |
| unseen diagnoses | 50 | clean | ft-300 | 0.140 | 0.280 | 0.300 | 0.201 |
| unseen diagnoses | 50 | clean | ft-3000 | 0.240 | 0.340 | 0.400 | 0.299 |
| unseen diagnoses | 50 | noisy | bm25 | 0.120 | 0.240 | 0.300 | 0.188 |
| unseen diagnoses | 50 | noisy | base | 0.080 | 0.140 | 0.200 | 0.118 |
| unseen diagnoses | 50 | noisy | ft-300 | 0.140 | 0.200 | 0.240 | 0.188 |
| unseen diagnoses | 50 | noisy | ft-3000 | 0.120 | 0.280 | 0.300 | 0.201 |

Fine-tuned (3,000 cases) minus the base embedder and minus BM25, with paired bootstrap 95% intervals (10,000 resamples). An interval that includes 0 is not a clear difference.

| Test set | Condition | Comparison | hit@1 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|---|
| seen diagnoses | clean | ft-3000 minus base | +0.030 (-0.030 to +0.090) | +0.050 (-0.030 to +0.130) | +0.090 (+0.020 to +0.170) | +0.037 (-0.009 to +0.084) |
| seen diagnoses | clean | ft-3000 minus bm25 | -0.020 (-0.080 to +0.040) | +0.030 (-0.070 to +0.120) | +0.020 (-0.080 to +0.120) | -0.006 (-0.062 to +0.050) |
| seen diagnoses | noisy | ft-3000 minus base | +0.000 (-0.050 to +0.050) | +0.050 (-0.030 to +0.140) | +0.020 (-0.060 to +0.100) | +0.016 (-0.030 to +0.063) |
| seen diagnoses | noisy | ft-3000 minus bm25 | -0.080 (-0.150 to -0.010) | -0.040 (-0.130 to +0.050) | -0.050 (-0.150 to +0.050) | -0.074 (-0.141 to -0.009) |
| unseen diagnoses | clean | ft-3000 minus base | +0.180 (+0.080 to +0.300) | +0.100 (+0.000 to +0.200) | +0.120 (+0.020 to +0.220) | +0.152 (+0.077 to +0.236) |
| unseen diagnoses | clean | ft-3000 minus bm25 | +0.100 (-0.020 to +0.220) | +0.100 (-0.040 to +0.240) | +0.060 (-0.100 to +0.220) | +0.104 (-0.003 to +0.213) |
| unseen diagnoses | noisy | ft-3000 minus base | +0.040 (+0.000 to +0.100) | +0.140 (+0.060 to +0.240) | +0.100 (+0.000 to +0.200) | +0.083 (+0.036 to +0.140) |
| unseen diagnoses | noisy | ft-3000 minus bm25 | +0.000 (-0.100 to +0.100) | +0.040 (-0.120 to +0.200) | +0.000 (-0.140 to +0.140) | +0.012 (-0.090 to +0.109) |

**What this shows**

- **Fine-tuning beat the base embedder, most clearly on diagnoses it never saw in training.** On clean queries for unseen diagnoses, hit@1 went from 0.06 to 0.24 and MRR from 0.147 to 0.299, and both intervals exclude 0. Across all 150 clean queries the right diagnosis was in the top 10 for 38 with the base embedder and 53 with the fine-tuned one. Fine-tuning gained 19 queries and lost 4.
- **On diagnoses seen in training the gain is smaller.** Only hit@10 on clean queries has an interval that excludes 0.
- **Fine-tuning did not clearly beat BM25.** Every interval against BM25 on clean queries includes 0. On noisy queries for seen diagnoses BM25 is still better at hit@1 and MRR.
- **Noise hurts the embedders more than BM25.** Shuffling and distractors cost the fine-tuned model most of its lead.
- **More data helped.** 300 training cases gave part of the gain and 3,000 gave more. Nothing was tuned on the test queries.

**Read with care**

- 100 and 50 queries give wide intervals. 32 intervals were computed against the base embedder with no correction for multiple comparisons, so one or two could exclude 0 by chance.
- The larger gain on unseen diagnoses than on seen ones was not expected and is not explained. The two sets of intervals overlap.
- Training read the first 256 tokens of each text and used batches of 16, because larger settings ran out of memory on the laptop. Evaluation read 512 tokens for every model.
- The fine-tuned model is shown on the `/retrieval` page only. The main app still searches its 10,000-case index with the base embedder.
- **It does not rescue the main app's example.** For the example story the fine-tuned embedder moves the acute intermittent porphyria case from rank 2,187 to 1,066 of 10,000 (`eval/results/2026-12-25-example-retrieval.md`). That is one story, and it is still nowhere near the 10 cases the app reads.

In deployment the measures that matter are time to the correct diagnosis and how often clinicians open the cited cases. Neither can be measured here. The only real test of whether the tool helps is outcome follow-up: what the diagnosis turned out to be.

## Limitations and risks

- **Not validated for care.** Before clinical use it needs clinical validation, privacy and security review, and a check against medical device rules.
- **The eval is a 20-case smoke test.** It cannot separate close systems. Labels come from article titles and are imperfect. The diagnosis is cut from each story by code, but the confirming test result is often still in the text, which makes these stories easier than real ones.
- **The LLM has probably read these cases.** Every PMC-Patients report predates the models' training cutoffs, so the "LLM alone" number is inflated by memory. Reports published after the cutoff were not added. The Part B experiment avoids the problem by using no LLM.
- **Small index.** 10,000 of 167,000 cases. Many correct diagnoses have no case in it, which is why "no supporting case found" appears often.
- **The rerank model is weaker than intended**, because of the account rate limit described above.
- **Long cases are cut.** The embedder reads the first 512 tokens of a case and the reranker the first 8,000 characters.
- **Anchoring.** The tool can pull a clinician toward its first suggestion. Conflicting details are always shown next to supporting ones.
- **Published-case bias.** Published cases lean toward rare and dramatic presentations, and toward patients and hospitals that publish. The number of matched cases is not a probability and the UI does not show one.
- **Privacy.** The app stores and logs no patient text, and asks OpenAI not to store requests (`store=False`). OpenAI's own retention policy still applies. The identifier screen is a set of patterns and will miss things. Do not enter real patient data.
- **Part B labels are noisy.** They come from string matches on article titles. In a hand check of 30, 1 was wrong and 4 were doubtful. The noise is the same for every system compared.
- **Part B leak removal is by dictionary.** A disease named by a variant that MONDO does not list (an adjective form, a British spelling the title did not use) can survive the cut. This would help all three systems, BM25 most.
- **Part B queries are cut case reports, not real clinician notes.** There is no lay-language condition: it was cut for time.
- **Prompt injection.** Patient text and case text are passed as data with an instruction to ignore instructions inside them. This was not adversarially tested.
- **Non-commercial data.**

## Next steps

1. **Fuse the fine-tuned embedder with BM25 and measure it.** Neither clearly beats the other, and they fail on different queries, which is the case where fusion usually helps. The main app already fuses dense and BM25 results, so this is a small change plus one more row in the same table.
2. **Train at full size on a GPU cluster.** The laptop forced 256 tokens and batches of 16, and used 3,000 of about 27,381 available training cases. Re-run the same evaluation on the result.
3. **Make the test sharper.** Several hundred queries per set to narrow the intervals, plus the conditions that were cut or never built: lay-language rewrites, human-written stories, reports published after the LLM's training cutoff, and stories whose answer is not in the index.
4. **Have a clinician check the labels**, and extend the leak removal to adjective forms and spelling variants.
5. **Move the fine-tuned embedder into the main app**, re-embed its index, and re-run the 20-case evaluation with the LLM steps.
6. Trials lookup, specialist type, timeouts, a spend cap, and CI.

## Time spent

About 1 hour 40 minutes of wall-clock time on 25 Dec 2026, read from command timestamps in the build session. Claude Code did the typing.

| Part | Start | End | Time |
|---|---|---|---|
| Part A: the app, tests, live checks, 20-case evaluation | 18:56 | 19:50 | 52 minutes, after a 2-minute pause waiting for an API key |
| Part B: labels, answer removal, splits, baseline, fine-tuning, final evaluation, retrieval page | 19:50 | 20:38 | 48 minutes |

This does not include writing the plan, or reading and reviewing the result. The log of what went wrong and how it was fixed is in `NOTES.md`.
