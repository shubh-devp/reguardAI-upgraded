# Reguard AI

A compliance checker for digital lending policy clauses. It red-teams a clause the
way a borrower or a regulator might, retrieves the RBI passage that matters,
checks that the finding is actually backed by that passage, and drafts a rewrite
when the finding holds up.

Final-year BTech project. This is a working prototype, not a product.

## 1. Project overview

Digital lending policies usually look reasonable. A clause can read fine from a
business angle and still breach the Reserve Bank of India (RBI) digital lending
directions. Some examples: a penal charge that compounds, an APR that is only
disclosed "on request", a disbursal that skips the cooling-off window.

Checking clauses by hand against long PDFs is slow and easy to get wrong. Asking
an LLM "is this compliant?" is fast but grounded in nothing, so it invents
citations and misses the passage that actually governs the clause.

Reguard AI treats the problem as red-teaming plus evidence grounding. Four
adversarial agents each attack the clause through one compliance lens. One
representative attack is carried forward. The auditor retrieves RBI evidence and
judges the clause against it. A verifier then checks whether the citation really
supports the claim, and the pipeline fails closed when it does not.

## 2. Main features

- Hybrid retrieval. BM25 keyword search and dense vector search over a curated
  RBI corpus, fused with weighted reciprocal rank fusion.
- Four red-team surfaces: disclosure (APR/Key Fact Statement), penal charges and
  fees, cooling-off and exit rights, and data sharing / consent.
- Regulatory auditor. Retrieves the top candidates for the clause plus the attack
  scenario and returns a verdict, severity and a cited passage.
- Fail-closed verifier. A separate agent re-reads the claim against the cited
  passage only, and the pipeline only acts on a supported finding.
- Remediation and re-test. A patched clause is drafted and re-run against the same
  attacks, with the attack success rate measured before and after.
- Advisory risk triage. A TF-IDF + logistic regression classifier scores the
  clause for the dashboard. It is advisory only and never skips a clause.
- Per-session audit history. Finished audits are stored in SQLite and are only
  ever returned to the browser session that created them.
- Live metrics page. The dashboard reads the evaluation result files, so it can't
  show a number that wasn't measured.

## 3. Architecture and request flow

```
Browser (React + Vite)
        |  POST /api/audit  (X-Session-Id)
        v
Flask API  (src/api/app.py)
   validate -> rate limit -> daily cap
        v
Orchestrator  (src/agents/orchestrator.py)
   1. risk triage        sklearn TF-IDF + logistic regression   (advisory)
   2. red team           4 agents in parallel                    (4 LLM calls)
   3. select primary     highest severity, ties by surface order
   4. auditor            retrieve top-4 fused candidates, judge  (1 LLM call)
   5. verifier           re-check the citation                   (1 LLM call)
   6. remediator         draft a patch                           (1 LLM call)
   7. re-test            re-run the attacks on the patch         (LLM calls)
        v
SQLite (policies, clauses, findings, remediation, audit_runs)
```

An audit makes at most six logical LLM calls before remediation (four red-team
surfaces + one audit + one verifier). Anything that can't be grounded abstains
rather than guessing.

The end states the API returns are:

| status | meaning |
|---|---|
| `no_vulnerability_detected` | no surface found an exploit, nothing to audit |
| `no_evidence` | no RBI passage could be retrieved, nothing was sent to the model |
| `flagged_unverified` | the citation couldn't be verified, so remediation was skipped |
| `low_confidence` | the citation was supported but the verifier wasn't confident enough |
| `remediated` | a violation was confirmed, patched, and the patch passed the re-test |
| `remediation_flagged` | a violation was confirmed and patched, but the patch still fails an attack |

## 4. Technology stack

- Backend: Python 3.12, Flask 3, flask-cors, gunicorn (production)
- LLM: Gemini through the `google-genai` SDK (JSON-mode responses, retried with backoff)
- Retrieval: ChromaDB + LangChain `EnsembleRetriever` (BM25 + dense), ONNX Runtime
  running an `all-MiniLM-L6-v2` encoder shipped in the repo
- Storage: SQLite (WAL mode)
- ML triage: scikit-learn (TF-IDF + logistic regression)
- Frontend: React 19, Vite, Tailwind CSS v4
- Testing: pytest (backend), ESLint + Vite build (frontend)

## 5. Repository structure

```text
reguard_clean/
├── data/
│   ├── corpus/          # curated RBI passages + parsed retrieval chunks
│   ├── chroma_db/       # prebuilt vector index (+ corpus fingerprint)
│   ├── models/          # ONNX MiniLM encoder
│   ├── regulatory/      # source RBI PDFs
│   ├── policies/        # fictional lender policies the benchmark was built from
│   ├── benchmarks/      # labelled benchmark + written evaluation results
│   ├── processed/       # pickled risk classifier (gitignored)
│   └── database/        # SQLite audit trail (gitignored)
├── src/
│   ├── agents/          # challenger, auditor, verifier, remediator, retest, orchestrator, llm
│   ├── api/app.py       # Flask app and routes
│   ├── database/        # SQLite schema and queries
│   ├── evaluation/      # retrieval, ML and pipeline evaluations
│   ├── ingestion/       # PDF/DOCX -> chunked corpus
│   ├── models/          # risk classifier
│   ├── retrieval/       # hybrid retriever, index build, health, provenance
│   └── cli.py           # batch file auditing from the terminal
├── frontend/            # React + Vite UI
├── tests/               # backend test suite
├── Procfile, .github/workflows/ci.yml
└── requirements.txt
```

## 6. Installation and environment setup

Python 3.12 is required.

```powershell
python -m venv .venv312
.venv312\Scripts\python.exe -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill it in. `.env` is gitignored and must never
be committed.

| variable | required | default | purpose |
|---|---|---|---|
| `GEMINI_API_KEY` | yes | none | Gemini access for every agent |
| `GEMINI_MODEL` | no | `gemini-3.5-flash-lite` | override the model |
| `ALLOWED_ORIGINS` | no | `http://localhost:5173` | comma-separated CORS origins |
| `FLASK_DEBUG` | no | `0` | dev only; never enable on a deployment |
| `PORT` | no | `5000` | server port |
| `WARMUP` | no | `0` | preload the retrieval stack at startup |
| `RATE_LIMIT_PER_MINUTE` | no | `6` | per-caller audits per minute |
| `DAILY_AUDIT_LIMIT` | no | `200` | audits per UTC day |

## 7. Building and loading the regulatory index

The index is already built and committed, so a normal run needs no index work. It
has to be rebuilt only after the corpus changes.

```powershell
# 1. re-chunk the source PDFs/DOCX into the retrieval corpus
.venv312\Scripts\python.exe -m src.ingestion.parser

# 2. embed the corpus and persist the ChromaDB index
.venv312\Scripts\python.exe -m src.retrieval.build_index
```

Step 2 writes a fingerprint file next to the index. At startup the app checks the
fingerprint against the corpus, and if they disagree it reports `degraded` on
`/api/ready` instead of quietly serving answers with no evidence. The app never
rebuilds the index inside a request.

## 8. Running the backend and frontend

Backend (development):

```powershell
.venv312\Scripts\python.exe -m src.api.app
```

Backend (production, one worker because the rate limiter is in-process):

```powershell
.venv312\Scripts\gunicorn.exe src.api.app:app --workers 1 --threads 4 --timeout 180 --bind 0.0.0.0:5000
```

Frontend:

```powershell
cd frontend
npm install
npm run dev      # http://localhost:5173, talks to http://localhost:5000
npm run build    # production bundle in frontend/dist
```

The frontend reads `VITE_API_URL` (default `http://localhost:5000/api/audit`).

Command-line batch audit:

```powershell
.venv312\Scripts\python.exe src\cli.py path\to\policy.txt
```

## 9. Running the tests

```powershell
.venv312\Scripts\python.exe -m pytest -q
```

The backend suite is offline: the LLM is stubbed, so no API key is needed and no
cache file is written. There are no frontend unit tests; the frontend check is the
build, which also runs ESLint.

## 10. Running the evaluations

All result files are written under `data/benchmarks/`. The dashboard reads those
files directly, so it can only show a number that was actually measured.

```powershell
# retrieval quality (offline, no API key)
.venv312\Scripts\python.exe -m src.evaluation.evaluate_retrieval

# retrieval error analysis vs the two single-strategy baselines (offline)
.venv312\Scripts\python.exe -m src.evaluation.retrieval_analysis

# risk classifier, grouped cross-validation and permutation test (offline)
.venv312\Scripts\python.exe -m src.evaluation.evaluate_ml

# end-to-end pipeline detection (needs GEMINI_API_KEY and costs money)
.venv312\Scripts\python.exe -m src.evaluation.evaluate_pipeline --fresh
```

`evaluate_pipeline` caches each clause as it finishes, so a stopped run resumes
where it left off. `--fresh` ignores the cache and re-runs every clause; use it
after the candidate window or a prompt changes, because cached rows keep the
settings they were measured under.

The pipeline evaluation separates three outcomes, and abstentions are never
folded into precision or recall:

- `positive`: the pipeline reported a violation
- `negative`: the pipeline reported the clause clean
- `abstain`: the pipeline couldn't ground a decision

`strict_accuracy` counts an abstention as not-correct; `precision`, `recall` and
`accuracy` are computed over answered clauses only. Failure attribution names the
pipeline stage that stopped a missed clause (red team, auditor, evidence, citation,
verifier, low confidence), and retrieval quality is reported separately so a
verifier rejection is never reported as a retrieval miss.

## 11. Deployment (Render)

The backend is deployed to Render and started from the `Procfile`:

```text
web: gunicorn src.api.app:app --workers 1 --threads 4 --timeout 180 --bind 0.0.0.0:$PORT
```

One worker is required because the rate limiter and the daily cap are in-process.
The prebuilt index and the ONNX encoder are committed under `data/`, so startup
doesn't rebuild anything.

Environment variables are set in the Render dashboard (there is no `.env` there):

- `GEMINI_API_KEY`: required.
- `ALLOWED_ORIGINS`: the deployed frontend's origin, or the browser blocks every call.

The frontend is deployed separately; it points at the backend through
`VITE_API_URL` (see `frontend/.env.production`).

## 12. API endpoints

| method | path | notes |
|---|---|---|
| GET | `/` | service banner and endpoint list |
| GET | `/api/health` | liveness; touches nothing expensive |
| GET | `/api/ready` | readiness; checks corpus, encoder and index match |
| GET | `/api/metrics` | measured evaluation results |
| POST | `/api/audit` | run one audit; optional `X-Session-Id` saves history |
| GET | `/api/audits` | this session's history (requires `X-Session-Id`) |
| GET | `/api/audits/<id>` | one stored result (requires `X-Session-Id`) |
| DELETE | `/api/audits/<id>` | delete a stored result (requires `X-Session-Id`) |

Example:

```bash
curl -X POST http://localhost:5000/api/audit \
  -H "Content-Type: application/json" \
  -H "X-Session-Id: 3f2a1c0b-9d4e-4a77-8b21-5c6d7e8f9a0b" \
  -d '{"clause_text": "A penal charge of 3% per month is applied to any amount overdue by more than one day."}'
```

Errors are always JSON with an `error` message, a machine-readable `code`, and the
`X-Request-Id` that ties the response to the server log.

## 13. Security considerations

- `GEMINI_API_KEY` lives only in the environment; `.env` is gitignored. No secret
  is written to the repo.
- The trust-boundary proxy header (`X-Forwarded-For`) is read through Flask's
  `ProxyFix` with exactly one hop, so a caller can't spoof their way past the rate
  limiter.
- Rate limits (per caller per minute) and a daily cap bound the cost of abuse.
  Both are in memory, which is why the deployment runs a single worker.
- Request bodies are capped at 64 KB; clause text is validated for type and length
  before the pipeline is touched.
- Session ids must match `^[A-Za-z0-9-]{16,64}$`. Audit history queries are scoped
  by session id, so one session can't read or delete another's runs.
- Untrusted clause and attack text is wrapped in tags before it reaches a prompt,
  and every prompt states that tagged content is data, not instructions. This
  reduces prompt-injection risk; it doesn't remove it.
- Findings fail closed: if the citation isn't verified, or the verifier isn't
  confident enough, the clause is reported rather than rewritten.
- Tracebacks are logged, not returned. The caller gets a generic 500 with a request
  id.

## 14. Limitations and project status

**Implemented and tested (offline tests + build):** hybrid retrieval and the
candidate window, the four red-team surfaces and their failure handling, the
auditor's citation handling, the fail-closed verifier, remediation and re-test
accounting, the risk classifier plumbing, SQLite history and session isolation,
rate limiting and the daily cap, and every API error path.

**Measured end-to-end in one run:** the full pipeline has been run against Gemini
over all 24 benchmark clauses. The per-clause outcomes, confusion matrix and
interval estimates are in `data/benchmarks/pipeline_results.json`; nothing here
repeats those numbers by hand. This is a single run on a small benchmark, so treat
the figures as indicative rather than a stable estimate. Re-run with
`evaluate_pipeline --fresh` to refresh them.

**Experimental / advisory:** the risk classifier. It's scored with grouped
cross-validation and a permutation test, but the benchmark is small, so its
confidence interval is wide. It never gates the pipeline.

**Known gaps and caveats:**

- The labelled benchmark is small and its relevance labels come from a topic rule
  and an LLM-assisted passage mapping, not an SME review. Treat the retrieval
  ground truth as `review_required`.
- The retrieval benchmark runs inside the pipeline, so a retrieval miss and a
  reasoning miss can look the same from the outside. The per-row diagnostics are
  there to tell them apart.
- The retrieval window widened from three to four candidates. The current
  `pipeline_cache.json` and `pipeline_results.json` carry the four-candidate window
  (`eval_schema` 2), and reporting still keeps any older three-window row in a
  separate `retrieval_gold_in_top3` bucket so the two are never averaged together.
  A cached row keeps the settings it was measured under, so use
  `evaluate_pipeline --fresh` after changing the window or a prompt.
- On the current corpus the hybrid retriever did not beat dense-only at page level,
  and lexical reranking did not help either; `retrieval_results.json` records both
  outcomes. BM25 added no unique page hits here, so the fusion only diluted. Hybrid
  is kept for robustness to vocabulary mismatch on other corpora, not because it
  wins on this one.
- Each Gemini call gets a 45-second ceiling (`REQUEST_TIMEOUT_MS` in
  `src/agents/llm.py`), so a stalled call fails that clause instead of holding a
  gunicorn thread. Three attempts plus backoff still finish inside the worker
  timeout.
- CORS defaults to the Vite dev origin. A deployed frontend must be listed in
  `ALLOWED_ORIGINS`, or the browser will block every call.
- Audit history lives on one SQLite file on one instance; it isn't shared across
  replicas.
- The retrieval corpus covers only the two sources it was built from. It isn't a
  general RBI knowledge base.
- Nothing here is legal advice.
