# JobGuard

JobGuard analyzes the wording of a job or recruitment message for scam-related
risk signals. Its model output is a prompt to review and verify the offer, not a
finding that a company is fraudulent or that a job is safe.

The app combines a TF-IDF/logistic-regression baseline, optional DistilBERT,
retrieval from official safety guidance, and a fixed three-tool workflow. It
does not save submitted messages. External LLM explanations are disabled unless
the user explicitly opts in and an API key is configured.

## Status at a glance

| Component | Status |
|---|---|
| Stage 1 model and held-out test results | Trained and measured |
| FastAPI API and React UI | Implemented; automated tests and production build run |
| Guideline retrieval and local explanation | Implemented; automatic timing run |
| Optional external LLM | Implemented behind the API-key opt-in; the real provider call is **untested** |
| DistilBERT training and real-model comparison | Script and Colab notebook implemented; **DistilBERT is not trained or quality-evaluated** |
| 30-case human evaluation | Examples and scripts supplied; **manual labels are still needed** |
| Docker image | Dockerfile, Compose file, image build, health check, and live container smoke test completed |

## Features

- Check a pasted job message with Stage 1; select DistilBERT after it has been
  trained and saved locally.
- See a calibrated-threshold risk signal, exact-quote heuristic warning signs,
  safety guidance, citations, and verification steps.
- Retrieve guideline passages with FAISS. The base install uses TF-IDF vectors;
  an optional local Sentence Transformers model enables semantic vectors.
- Ask for an LLM-written explanation only through an explicit UI opt-in. The
  local, extractive explanation works without an API key.
- Run a bounded agent that always uses the classifier, guideline search, and a
  URL-structure parser in that order. The URL parser never visits the URL.
- Rate-limit checks, validate request models, cap message/body sizes, and avoid
  persisting submitted text.

## Architecture

```text
React UI
  -> FastAPI validation, size limit, and in-memory rate limit
  -> Stage 1 TF-IDF/logistic regression (default) or optional DistilBERT
  -> quoted signal heuristics + optional FAISS guideline retrieval
  -> local evidence-based explanation or explicitly opted-in external LLM

Bounded agent: classifier -> guideline search -> URL structure parsing
```

The backend serves the built React app in production. Guideline documents and
their source allowlist are in `data/guidelines/`. Retrieval uses an in-memory
FAISS index built at startup; it does not fetch new documents at request time.

### Architecture diagram

```mermaid
flowchart LR
    U[User job or recruitment message] --> V[FastAPI validation and limits]
    V --> P[PII redaction for external LLMs]
    V --> C[Stage 1 or trained Stage 2 classifier]
    C --> S[Risk score and threshold]
    V --> R[Retrieval of allowlisted guidelines]
    R --> L{LLM opt-in and API key?}
    L -- Yes --> E[Redacted evidence-grounded explanation]
    L -- No --> F[Local evidence-based fallback]
    E --> X[Validated quotes, citations, disclaimer]
    F --> X
    X --> UI[React result page]
```

The redaction stage is applied before external provider requests. The
classifier does not send text to the provider, and the provider cannot change
the classifier score.

## Dataset and limitations

Stage 1 uses the existing `data/fake_job_postings.csv` EMSCAD-style dataset.
The source file supplied with this project has 17,880 rows and 18 columns.
Exact duplicate rows removed: 0. Labels are imbalanced: 17,014 non-fraudulent
and 866 fraudulent. The split is stratified into 12,516 training, 2,682
validation, and 2,682 test examples (random seed 42). The supplied dataset's
original download provenance and redistribution terms have not been independently
verified; do not redistribute the raw CSV without checking its license.

This historical dataset may not represent current scams, every region, language,
occupation, or recruitment channel. Its labels can be noisy, and exact-duplicate
removal does not detect near-duplicates. Model scores are not probabilities of
real-world fraud and do not verify employers, domains, or job openings.

Guidelines are summarized in this repository rather than copied as complete
source pages. Their metadata, jurisdiction, title, and source URL are recorded in
`data/guidelines/sources.json`:

- [Canadian Anti-Fraud Centre — Job](https://antifraudcentre-centreantifraude.ca/scams-fraudes/job-emploi-eng.htm)
- [USA.gov — Learn where to report a scam](https://www.usa.gov/where-report-scams)

The first is Canada-specific job-fraud prevention guidance. The second is a
general U.S. scam-reporting guide, not a job-listing verification service.

## Measured results

### Stage 1: held-out test set

The threshold (0.529634) was chosen by maximizing fake-class F1 on validation
data only. The test set was used only for the following final evaluation:

| Fake-class precision | Recall | F1 | PR-AUC (average precision) |
|---:|---:|---:|---:|
| 0.889 | 0.862 | 0.875 | 0.932 |

Full details, including the validation scores and split counts, are in
`reports/stage1_metrics.json`.

### Stage 1 validation error analysis

The validation-only error report is written by
`python -m evaluation.error_analysis`. The latest executed report contains
**11 false positives** and **17 false negatives** from 2,682 validation rows.
The test set was not used for this analysis.

Example false-positive patterns include ordinary accounting, customer-service,
administrative, and clerical posts whose wording overlaps with scam-like
phrasing or data-entry language. Example false-negative patterns include
some technical, sales, internship-like, or weakly described postings that do
not contain enough strong scam wording for the baseline classifier.

The full ranked examples are in
`reports/stage1_validation_error_analysis.json`. These examples come from a
historical dataset and are not verification of any real employer.

### Stage 1 vs. DistilBERT

| Metric | Stage 1 | DistilBERT |
|---|---:|---:|
| Test precision / recall / F1 / PR-AUC | 0.889 / 0.862 / 0.875 / 0.932 | Not measured |
| Mean inference time | 3.928 ms/example in a local 3-pass timing run | Not measured |
| Saved model size | 10,281,338 bytes | Not measured |
| Training time | Not recorded | Not measured |

DistilBERT is not trained in this repository: no fine-tuned weights are supplied.
The available
environment had CPU-only PyTorch and no cached pretrained checkpoint. A small,
randomly initialized local model is used only to test loading/inference code;
it is not a trained model and its predictions are not quality results. Do not
use DistilBERT in production until you train it and review
`reports/stage2_metrics.json`.

The UI hides the DistilBERT choice until `/api/status` reports trained model
weights. It also hides the external-AI checkbox unless `OPENAI_API_KEY` is
configured.

### Retrieval and explanation evaluation

`evaluation/manual_examples.csv` contains 30 synthetic examples for manual
review; their category names are not ground-truth labels. In the automatic run,
the classifier scores were unchanged when retrieval was enabled. On the local
machine, mean/p95 latency was 2.071/2.802 ms without RAG and 32.606/41.696 ms
with RAG using the cached Sentence Transformers backend. These are one-run
local timings, not service-level guarantees.
Allowlisted citation IDs passed the automatic integrity check for 30/30 cases.

Classifier metrics, retrieval relevance, explanation support, and factual
citation correctness remain unmeasured pending manual annotations. The LLM was
disabled during evaluation, so token usage and cost are null. See
`reports/evaluation_results.json` and `evaluation/REPORT_TEMPLATE.md`.

## Install and run locally

Python 3.11 and Node.js 22 are recommended. From the project root:

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
Set-Location frontend
npm ci
npm run build
Set-Location ..
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. To use the frontend dev server instead, run the API
as above, then in another terminal run `npm run dev` from `frontend`.

### macOS / Linux

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt
cd frontend
npm ci
npm run build
cd ..
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

`requirements.txt` contains the API and base retrieval dependencies.
`requirements-dev.txt` adds the Stage 2 and test dependencies. To enable the optional semantic
retrieval backend, install `requirements-semantic.txt`; the
`sentence-transformers/all-MiniLM-L6-v2` checkpoint must be available locally
for it to be used. Otherwise the app explicitly falls back to TF-IDF + FAISS.
No embedding checkpoint is downloaded during request handling.

To reproduce Stage 1 from the CSV, run `python stage1.py` from the project root.
It cleans exact duplicates, writes stratified splits under `data/processed/`,
trains and evaluates the model, saves `models/stage1.joblib`, and writes
`reports/stage1_metrics.json`. The API uses the saved model and does not need
the raw CSV to serve predictions.

## Stage 2: DistilBERT

Install the optional training dependencies:

```sh
python -m pip install -r requirements-stage2.txt
```

The Stage 2 manifest uses patched Hugging Face Transformers and PyTorch
versions; it is separate from the lightweight base API install. The optional
semantic-retrieval manifest uses the current Sentence Transformers release.

The trainer uses the existing `data/processed/{train,validation,test}.csv.gz`
splits. If they do not exist, run Stage 1 first. It uses class-weighted loss,
selects the checkpoint and fake-class F1 threshold using validation data only,
then evaluates the held-out test set once. It saves the tokenizer, safe model
weights, threshold metadata, and metrics under `models/stage2/` and
`reports/stage2_metrics.json`.

For local training, use a CUDA-capable PyTorch install and run:

```sh
python -m stage2.train --device cuda --epochs 3
```

CPU training can be very slow. The trainer fails clearly if CUDA is requested
but unavailable. For Google Colab, upload/clone this project and its dataset,
install `requirements-stage2.txt`, enable a GPU runtime, then run:

```sh
python stage2/colab_train.py --project-root /content/JobGuard --epochs 3
```

`JOBGUARD_ROOT` and `JOBGUARD_DATA_PATH` can be used if the checkout or CSV is
stored elsewhere. The script runs Stage 1 only when the processed splits are
missing, then starts Stage 2 on CUDA.

An executable Colab notebook is prepared at
`stage2/JobGuard_DistilBERT_Colab.ipynb`. It clones the project, checks GPU
availability, creates or reuses Stage 1's identical splits, trains DistilBERT,
and saves artifacts. It never tunes epochs, threshold, or checkpoint on the test
split.

Local inference after training:

```python
from pathlib import Path
from stage2.inference import DistilBERTClassifier

classifier = DistilBERTClassifier(Path("models/stage2"))
print(classifier.predict("Paste a job message here"))
```

The API makes DistilBERT selectable only when a trained model is present.

## RAG, citations, and LLM configuration

On each RAG-enabled check, JobGuard finds heuristic signals with exact quotes
from the submitted text, retrieves up to three guideline passages, and creates a
local explanation with source references and verification steps. Retrieval
content is treated as reference data, not instructions. An optional
OpenAI-compatible provider can rewrite the explanation, but it does not change
the classifier score.

Copy `.env.example` to `.env` and set values locally if using an external
provider. Keep `.env` out of Git:

```dotenv
OPENAI_API_KEY=your-key
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
```

The default UI opt-in is off. When enabled with a configured key, the submitted
message and retrieved passages are sent to that provider; the response states
this. Without a key, the local explanation is returned with a clear status.
Optional per-million-token prices can be set in `.env.example`-documented
variables to estimate cost from provider-reported usage. Never put real keys in
source control or issue reports.

Before an external provider call, JobGuard performs a deterministic, best-effort
redaction pass over the submitted text and detected warning quotes. It redacts
emails, Indian and international phone patterns, Aadhaar, PAN, SSN, card
numbers, explicitly labeled account/identity fields, and URL credentials. Regex
does not reliably identify every name or every disguised identifier. Ordinary
or unlabeled names may remain, and the redactor does not prove that PII removal
is complete.

## Bounded agent and URL handling

`POST /api/agent` follows a fixed, non-LLM three-step workflow: classify the
message, search the allowlisted guidelines, and parse a supplied or detected
URL's structure. It has no shell, arbitrary browsing, environment access, or
network requests. It reports `network_accessed: false`. Message instructions
such as requests to reveal keys, override policy, or execute commands are
untrusted input and are not passed to an instruction-following planner.

URL parsing only reports structural details (such as scheme/host); it does not
establish that a site is legitimate or safe.

## API

- `GET /api/health` — process health.
- `GET /api/status` — available models, retrieval backend, and limits; never
  returns API keys.
- `GET /api/guidelines` — source titles and official URLs.
- `POST /api/analyze` — JSON fields: `message` (1–10,000 characters), `model`
  (`stage1` or `distilbert`), `include_rag` (boolean), `use_llm` (boolean).
- `POST /api/agent` — JSON fields: `message`, optional `model`, optional `url`
  (maximum 2,048 characters).

Analysis and agent requests have a 65,536-byte body limit and a limit of 20
requests per minute per client IP. The limiter is in memory, resets at restart,
and is intended for a single process. For multi-worker deployments, use a shared
rate limiter and configure trusted reverse-proxy client IP handling. Do not
enable proxy-header trust for arbitrary clients.

The app does not persist submitted messages. Avoid adding request-body logging,
analytics capture, or error reporting that records them. The external LLM is the
exception only when the user explicitly opts in.

## Frontend

The React/Vite app lives in `frontend/`. `npm ci` installs the locked
dependencies, `npm run build` type-checks and builds the production bundle, and
`npm run dev` starts the development server. In production, FastAPI serves
`frontend/dist`.

## Docker and deployment

The Dockerfile builds the React bundle and packages the API, Stage 1 model, and
guideline documents. It exposes port 8000; the container health check target is
`/api/health`. From the project root:

```sh
docker build -t jobguard .
docker run --rm -p 8000:8000 --env-file .env jobguard
```

Docker Compose is also prepared:

```sh
docker compose up --build
```

Deploy the image to a container platform configured to expose port 8000 and use
`/api/health` for health checks. Supply secrets through the platform's
environment-variable settings, not the Docker build arguments. Do not mount
user-message logs. The default container uses Stage 1; to deploy a trained
DistilBERT model, include the local `models/stage2/` artifacts in the build
context and verify `GET /api/status` reports it available. Model artifacts can
be large, so use the platform's private artifact mechanism rather than
committing them to Git.

Docker must be installed and its engine running to build or test the image.

## Tests and evaluation commands

From the project root:

```sh
python -m pytest -q
python -m compileall -q app.py stage1.py stage2 rag agent evaluation
python -m evaluation.compare_models
python -m evaluation.evaluate
```

For Python dependency vulnerability checks, install `pip-audit` and audit the
manifests independently:

```sh
python -m pip install pip-audit
pip-audit -r requirements.txt
pip-audit -r requirements-stage2.txt
pip-audit -r requirements-semantic.txt
```

Run the frontend production build from `frontend/`:

```sh
npm ci
npm run build
npm audit
```

The manual evaluation file contains 30 synthetic examples with blank labeling
fields. Review and annotate them yourself before interpreting classifier or
human-judgment metrics. The evaluation script stores case IDs and measured
outputs, not the example message text.

Use the model-output-free sheet:

```powershell
python -m evaluation.score_labels --sheet evaluation/manual_labeling_sheet.csv
```

Fill only `relevant_source_ids`, `explanation_supported`,
`citations_correct`, and `notes`. Enter source IDs separated by semicolons.
Use `yes`/`no` or `1`/`0` for human-judgment columns. The scoring script
reports retrieval precision/recall and human judgment rates without modifying
the sheet.

## Screenshots

No screenshots are currently committed. Capture the running app after the
frontend is built and add approved screenshots here.

## Known limitations and future work

- DistilBERT needs GPU/compute, fine-tuning, real held-out metrics, and a measured
  model-size/latency comparison before it should be offered as a production
  alternative.
- No real external LLM provider call has been executed. The provider integration
  is implemented and tested with mocks; token usage, latency, cost, and provider
  response quality are unmeasured until a real call is approved and run.
- The 30 synthetic examples need human labels and manual relevance, explanation
  support, and citation review.
- Only two jurisdiction-specific/general guidance summaries are currently
  indexed; add official sources and expand manual retrieval evaluation.
- The explanation signals are heuristics, not causal model explanations.
- The rate limiter is process-local; production multi-instance deployments need
  shared state, trusted proxy configuration, and monitoring.
- No model can independently verify an employer, offer, phone number, or website.
- The original dataset's precise download provenance and license need
  confirmation before redistribution.
- Docker build and hosted deployment are unverified until run with a working
  Docker engine and a chosen hosting provider.
- Deterministic PII redaction is best-effort, not proof of complete removal.
  Regex-based name removal is not reliable: unstructured or unlabeled names,
  misspellings, and names outside common patterns may remain. Aadhaar,
  Indian-format phone numbers, PAN, emails, SSNs, card numbers, and explicitly
  labeled identifiers receive direct patterns, but no PII detector guarantees
  complete removal.

## AI assistance

This project was built with AI assistance. All reported measurements are
identified as measured or unmeasured; review the code, dataset rights, model
outputs, and deployment settings before production use.
