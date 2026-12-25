# Build notes

A running log of where generated code, generated output, or the plan itself was wrong, and how each was corrected. The README's "How I built with AI" section is drawn from this file. The plan is the written spec the build started from. It is not included in this repository.

Built with Claude Code (one main session plus one subagent for the UI). The app's own LLM calls go to OpenAI.

## Time log (25 Dec 2026, GMT)

| Start | End | What |
|---|---|---|
| 18:56 | 19:08 | Read plan, verify live sources, environment, index script, safety module |
| 19:08 | 19:10 | Paused, waiting for an API key |
| 19:10 | 19:50 | Provider switch, pipeline, tests, live checks, mini-eval, README |
| 19:50 | 20:38 | Part B (new instructions): labels, answer removal, splits, baseline, fine-tune, final eval, retrieval page |

## Corrections

### 1. The plan's stack was written from memory and did not survive contact with the account
- The plan named the Claude API. Both model IDs it listed were checked and are real, but no Anthropic key was available, so the build switched to OpenAI.
- OpenAI model names were not guessed. They were read from the account's live model list, and prices from the live pricing page: `gpt-6-luna` for the bulk call, `gpt-6.2-sol` for the rerank.
- **Then the first live run failed** with `429 Request too large`: this account limits `gpt-6.2-sol` to 10,000 tokens per minute and one rerank request is about 25,000. Every model's limit was read from response headers. All of the stronger models are capped at 10,000. The rerank was moved to `gpt-5.4-mini` (100,000 per minute), the strongest model the account allows at that request size. This is one constant in `llm.py`.

### 2. Dataset fields differed from the plan's description
- Checked against the live Hugging Face dataset before coding. There is no PMCID column. It is derived from `file_path` (`.../PMC497050.xml`).
- The licence was confirmed as CC BY-NC-SA 4.0.

### 3. Two of the first 20 eval hold-outs were bad, found by reading them
- Labels come from article titles. Reading all 20 by hand showed one title about "antiphospholipid serology" in a patient whose diagnosis was acquired haemophilia, and one story 6,360 characters long that ran through the whole treatment course before the diagnosis was first named.
- Fixed before any system was run on them: a tighter synonym for that diagnosis and a 3,000 character cap on the story. The rebuilt set was read again.
- **A second labeling error turned up after the index was rebuilt**, again by reading the list: "Celiac Artery Compression Syndrome" was labeled as celiac disease, because the loose synonym "celiac" matched. An audit of all 50 synonym lists found the same hazard elsewhere ("devic" matched "device", "lupus" matched "lupus vulgaris", "amyloid" matched "amyloid angiopathy").
- Fix: three patterns instead of one. Strict phrases label an article by its title. Loose synonyms score a list of diagnosis names. Synonyms plus abbreviations cut the story. Abbreviations no longer count when scoring, because "GBS" is also a bacterium and "PE" is also an effusion.
- All of this was done before any model ran on the eval stories. The set was then frozen.
- Known weakness that remains: a title can name a disease the patient already had rather than the new diagnosis. This is a smoke test and the README says so.

### 4. The reranker's quotes failed the validator, and the cause was my prompt
- On the first live run the validator deleted every cited case (2 of 2 quotes).
- This was debugged on validation stories (random patients outside the index and outside the eval set), not on the demo story.
- Cause: the prompt asked for "one or two sentences", and the model joined two sentences from different places into one quote. The validator was right to reject them.
- Fix 1, "one continuous passage": 10 of 12 quotes exact. The two failures were long multi-sentence quotes with a sentence dropped from the middle.
- Fix 2, "the single sentence": see the result in section 6 below.
- The validator was not loosened at any point.

### 5. A test I wrote could not fail
- `test_safety.py` contained `assertFalse(x and False)`, which passes whatever the code does. Replaced with two real assertions.
- Added a mutation check: break the validator, the identifier screen and the evidence label on purpose and confirm the tests fail each time. They do.

### 5b. The tests passed only on a machine that had an API key
- `make setup && make test` was run in a clean copy of the project with no `.env`. One test failed there and passed here.
- Cause: the pipeline adds a "mocked" banner when no key is set, and the tests with a faked LLM did not pin that setting. A reviewer without a key would have seen a red test.
- Fixed by pinning it in the test helper. The suite now passes with a key, without one, and in the clean copy.
- The same clean-copy run confirmed that `make setup` reproduces the index and the eval hold-outs byte for byte.

### 6. Quote check after the final prompt
- Eight validation stories, single-sentence prompt: all 30 quotes taken from retrieved cases were exact.
- One cited case carried an id that was not in the retrieved set. The validator removed it, which is the rule working as designed on real model output.

### 6b. The corpus text had escaped line breaks, found by looking at the page
- The first check in a real browser showed `\n` printed inside case text. The CSV stores a line break as the two characters `\` and `n`. 7,501 of the 10,000 indexed cases had them, and none had a real line break.
- Effect beyond looks: BM25 read "findings.\nConsidering" as the word "nconsidering", so the first word of every paragraph was lost to keyword search.
- Fixed in `build_index.py` (real line breaks in text, a space in titles), index rebuilt, and a unit test added so it cannot come back.
- For the record: before this fix, retrieval alone on the 20 hold-outs scored dense 11/20, BM25 8/20, fused 11/20 (case-level hit@10). The fix was made because of the display defect, not because of those numbers. The eval results file has the numbers after the fix.
- Same browser run: the model wrote a whole sentence into the "confirming test" field. The prompt now asks for the test's name in a few words.

### 7. Corrections inside the UI subagent's work (from its own report)
- First draft was 403 lines, over the 400 line ceiling. Rewritten to 358.
- That trim dropped the `if (k.quote)` guard, so an empty quote would have drawn an empty quote bar. Restored.
- Page overflowed sideways at 320px wide because grid columns would not shrink below a long word. Fixed with `overflow-wrap: anywhere`.
- "Load example" cleared the "Searching..." message during a search. Fixed.
- Its own test passed on a deliberately broken copy that dropped all "against" items. It added checks that the items render.
- The notice named the wrong provider after the switch. Corrected to OpenAI.

### 8. Smaller ones
- `bm25s` returns documents with a score of zero when fewer than k documents share a word with the query. `retrieval.keyword` drops them.
- I nearly reported the index build as finished from a shell exit code that belonged to `tail`, not to Python. The log was read instead.

## Part B corrections (retrieval experiment)

The instructions for Part B arrived at 19:50 and replaced the plan's own Part B. At 20:00 the scope was cut to fit about an hour: no lay-language rewrites (so no LLM call anywhere in Part B) and no side-by-side toggle inside the main app. A separate retrieval-only page replaced the toggle.

### B1. A longer disease name was being read as the shorter name inside it
- Found by reading the 30 printed labels. "Coats'-type retinitis pigmentosa" was labeled *retinitis*, and "Diffuse large B-cell non Hodgkin's lymphoma" was labeled *Hodgkin lymphoma*.
- Cause: umbrella terms (more than 20 sub-diseases in MONDO, such as "retinitis pigmentosa" and "non-Hodgkin lymphoma") had been removed from the dictionary, so the shorter name inside them was the only match left.
- Fix: umbrella names stay in the dictionary and still win over the names inside them, but a title that names only an umbrella gets no label.
- Same reading: "Mesenteric Ischemia in a Patient With Cirrhosis" was labeled *cirrhosis*. A title is now read only up to "patient with" or "history of".
- Before that, reading the 150 most common labels showed MONDO lists "pituitary" as an exact synonym of hypophysitis, and that one-word names such as "abscess" and "thrombosis" say nothing about where. 14 such words are on a stop list in `ft_data.py`.
- Second sample of 30 after the fixes: 26 right by my reading, 4 doubtful. Label noise remains and is the same for every system.

### B2. The answer was still in three index documents, and the first leak check could not see it
- The leak check that reuses the cut's own patterns passed. A second check, written to share no regex with the cut (plain word sequences), found three documents that named their diagnosis: "atrial tachycardia", "hepatitis B", "systemic sclerosis".
- Cause: some PMC-Patients texts have hard line breaks in the middle of a sentence. The cut split sentences at line breaks, so "atrial\ntachycardia" fell into two "sentences" and neither contained the name. After the pieces were joined, the name was whole again.
- Fix: the cut searches the whole text for the first mention and then cuts at the start of that sentence. Sentences are no longer split at bare line breaks.
- Both leak checks now pass over every test query (clean and noisy), every training query, and all index documents. A third test plants the diagnosis name in a query and confirms both checks catch it.
- This was found and fixed before any embedding, training or scoring.

### B3. A test of mine was too strict
- "Every noisy query differs from its clean version" failed for 1 of 150. A two-sentence query that draws no distractor and loses no sentence can come out unchanged, which the spec allows (0 to 6 distractors). The test now requires 90% to differ.

### B4. Turning off LLM-proposed diagnoses empties the example
- With `PROPOSE_DIAGNOSES` off (the new default), the example story returns no candidates. None of its 10 nearest cases in the 10,000-case index is a porphyria case, so the reranker has nothing to cite. With the flag on it returns the cited porphyria case as before.
- Both behaviours were recorded live and are replayed by the unit tests. The default was left off, as instructed.

### B5. The 300-case smoke run found three bugs before the long run
- **A library call had changed.** The training step moved each tokenized field to the GPU. In the installed sentence-transformers (6.3.0), the tokenizer output also holds a text field, and the method I used is deprecated. Fixed by reading the installed source and using its own `preprocess` and `batch_to_device`.
- **Out of memory.** A batch of 32 rows of 3 texts at 512 tokens asked the laptop GPU for 30 GB. My estimate had ignored the attention maps, which grow with the square of the length.
- **Then swap.** At 256 tokens the run started, and then stalled as the machine swapped. The GPU cache kept growing because batches differ in length. The run was stopped. The loop now frees the cache each step and prints GPU memory.
- Final setting: batch 16, first 256 tokens in training, 512 in evaluation for every model. GPU memory then stayed flat at 4.1 GB. Batch size was not in the instructions. The 256-token limit is a deviation, recorded in `run.json` next to each checkpoint.
- A GPU cluster would remove both limits. It was not used, because setting it up would have cost more time than the run.

### B6. The main page's example showed nothing, twice
- Found by the author from a screenshot of the page, not by a test: "Load example" then "Search" gave "No close match found in this index." in two boxes and no candidates.
- **The empty result is real, not a bug.** With LLM-proposed diagnoses off, the app reads the 10 most similar cases. For this story the two porphyria cases in the index rank 2,187 and 5,291 by embedding and 678 and 1,076 by BM25. I had reported "none of the 10 nearest is a porphyria case" without measuring how far away they were.
- **The fine-tuned embedder does not fix it.** Measured, not assumed: it moves the acute intermittent porphyria case to rank 1,066. Saved in `eval/results/2026-12-25-example-retrieval.md`.
- **The double message was a bug** in the page: the status and the backend's note said the same sentence. Now one box, and it says why and what to do.
- **Change:** a checkbox turns LLM proposals on for one search. The default stays off, as instructed. Checked in Chrome against a live server: unticked gives one clear notice, ticked gives acute intermittent porphyria citing PMC7650118.
- Nothing was tuned on the example. No retrieval setting was changed.
