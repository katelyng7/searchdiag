# Two commands on a fresh machine:  make setup && make serve
# Needs Python 3.11 or newer. Put OPENAI_API_KEY=... in a file named .env (see .env.example).
-include .env
export

PY = .venv/bin/python

setup:  ## create the environment, download PMC-Patients, build the index (about 5 minutes)
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt
	$(PY) build_index.py

serve:  ## start the app at http://localhost:8000
	.venv/bin/uvicorn app:app --port 8000

test:  ## unit tests; the LLM is faked, so this is free and sends nothing anywhere
	$(PY) -m unittest -v

eval:  ## 20-case smoke test with the real models; saves eval/results/<date>.json. Run with route B on, as on 25 Dec.
	PROPOSE_DIAGNOSES=1 $(PY) eval.py

record:  ## save the live answers for the example story, with route B off and on, so the demo also runs without a key
	RECORD=1 $(PY) -c "import app, llm; read = llm.extract(llm.EXAMPLE); llm.extract = lambda story: read; print(app.search(llm.EXAMPLE)['status']); app.PROPOSE_DIAGNOSES = True; print(app.search(llm.EXAMPLE)['status'])"

# ----- Part B: does a fine-tuned embedder retrieve same-disease patients better? No LLM in any of these. -----

mondo:  ## download the MONDO disease ontology (53 MB, CC BY 4.0) and turn it into data/diseases.json
	mkdir -p data/mondo
	curl -sL -o data/mondo/mondo.obo http://purl.obolibrary.org/obo/mondo.obo
	$(PY) -I mondo.py data/mondo/mondo.obo data/diseases.json

ft-data:  ## label cases by title, remove the answer, split by article, add noise; then run the leakage tests
	$(PY) ft_data.py
	$(PY) -m unittest test_ft -v

ft-baseline:  ## BM25 and the base embedder on every test set; saves eval/results/<date>-retrieval-baseline.json
	$(PY) ft_eval.py

N_CASES ?= 3000
ft-train:  ## fine-tune on N_CASES training cases (make ft-train N_CASES=300 is the smoke test)
	$(PY) ft_train.py $(N_CASES)

ft-eval:  ## all systems on the same queries and index; saves eval/results/<date>-retrieval-final.json
	$(PY) ft_eval.py models/ft-300 models/ft-3000

.PHONY: setup serve test eval record mondo ft-data ft-baseline ft-train ft-eval
