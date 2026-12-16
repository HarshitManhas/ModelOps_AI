# ModelOps AI

**LLMOps for an employee policy assistant**

[Open the live demo](https://modelops-ai.vercel.app) · [Run locally](#run-locally) · [Try a release](#try-a-release) · [Architecture](#architecture) · [Verified results](#verified-results) · [Monitoring](#monitoring)

“Do contractors get paid leave?” The assistant finds a real handbook passage and quotes it exactly. There's one problem. The passage only covers full-time employees.

ModelOps AI turns that mistake into a regression test. Compare four versions of the assistant, inspect the evidence behind each answer and block a release when it fails a check. Roll back to the previous version from the same dashboard.

![Release comparison showing v3 blocked on the contractor question and v4 passing all 13 checks](docs/releases.png)

## Try a release

Open the [live demo](https://modelops-ai.vercel.app) or [start the app locally](#run-locally). The default setup uses a fictional employee handbook and needs no API key.

1. In **Assistant**, select **Contractor leave**. Open **Retrieval details** to see how the words “paid” and “leave” led to the annual leave policy.
2. Under **Was this helpful?**, select **No**. Choose **No answer expected** and select **Add test**.
3. In **Releases**, select **Compare all**. Open **v3 · Concise** to inspect the failed answer. The activation button stays disabled.
4. Select **v4 · Eligibility**, then **Activate v4**. Ask the contractor question again. The assistant now declines to infer eligibility.
5. Compare both responses in **Request log**. In **Releases**, select **Roll back to v1** to restore the previous configuration.

![The assistant declining the contractor question and showing the three policy matches and their scores](docs/retrieval.png)

## Features

- Inspect the source passage, matching terms, retrieval score and policy revision behind a response.
- Rate an answer and turn it into a check for a required phrase, a current source or an expected refusal.
- Compare all four releases on the same questions. Adding or removing a test clears previous scores.
- Track request latency, unanswered questions, feedback and Ollama token counts in Prometheus and Grafana.
- Run the offline evaluation in GitHub Actions before building and smoke-testing the Docker image.

## Architecture

~~~mermaid
flowchart LR
  UI[Browser] --> API[FastAPI]
  API --> Engine[Policy assistant]
  API --> Checks[Release checks]
  Checks --> Engine
  Engine --> Search[Embedded Qdrant]
  Handbook[Handbook passages] --> Search
  Engine -->|Vercel| CPU[SmolLM2 via llama.cpp]
  Engine -. Optional .-> Ollama[Local Ollama]
  API -->|Local| DB[(SQLite)]
  API -->|Hosted| Tab[Signed tab state]
  Prom[Prometheus] -->|GET /metrics| API
  Grafana[Grafana] --> Prom
~~~

**Retrieval.** Qdrant indexes eight policy titles and their keywords as sparse vectors. Each matching word contributes the reciprocal of the number of policies containing it. The assistant needs a unique top match with a score of at least 0.65.

**Answers.** The offline engine returns the first sentence or the full passage. In Ollama mode, the server accepts only those two exact quotes. A valid quote can still be irrelevant, which is why the suite also checks the expected policy and when to decline.

**Release decisions.** The API requires a passing run before activation. A new test invalidates stored scores but leaves the active version running. Rollback restores the preceding version without a fresh check.

## Verified results

The offline suite starts with ten answerable questions and two expected refusals. The walkthrough adds the contractor question as a third refusal.

| Release | Change | Original suite | With contractor case |
| --- | --- | ---: | ---: |
| v1 · Handbook | Quote the current policy | 12/12 | 12/13 |
| v2 · Legacy index | Prefer three archived passages | 7/12 | 7/13 |
| v3 · Concise | Shorten answers when possible | 12/12 | 12/13 |
| v4 · Eligibility | Decline questions about uncovered employment groups | 12/12 | **13/13** |

The archived index gives outdated answers about paid leave, remote work and travel expenses. The contractor case exposes a different problem. Both v1 and v3 find the correct policy but apply it too broadly. The v4 rule recognizes a short list of employment terms and can miss paraphrases. These scores cover the included examples only.

## Hosted model

The Vercel app runs [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) on CPU inside FastAPI using llama.cpp. On the first inference in a cold worker, [embedded.py](embedded.py) downloads [Bartowski’s Q4_K_M quantization](https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF) and verifies its SHA-256 digest before loading it from temporary storage. The [Apache 2.0 license](https://www.apache.org/licenses/LICENSE-2.0) applies to the model. No external inference endpoint or API key is required.

Qdrant retrieves a passage. The model decodes under a grammar that permits a verbatim quotation or a refusal. The eligibility rule and low-confidence retrieval can decline a question before generation. During deployment, [prepare.py](prepare.py) runs the model on the 12 public questions for each version. **Compare all** scores those saved answers and runs any added questions live. **Recheck** runs every question live for the selected release. No visitor data enters the build.

Each tab holds a signed snapshot of its requests, votes, tests and release decisions in session storage. Refreshing restores that tab. Use sample questions only. The hosted metrics endpoint exposes public catalog sizes, while request-level Prometheus and Grafana monitoring is available with the local Docker setup.

To reproduce the hosted model on Linux x86-64, install the dependencies below, run `python embedded.py` and launch Uvicorn with `MODEL_BACKEND=embedded`. For a Vercel deployment, choose the FastAPI framework and set `LAB_SIGNING_KEY` to a private random value of at least 32 bytes in the project settings.

## Run locally

Use Python 3.12 and Git.

~~~bash
git clone https://github.com/HarshitManhas/ModelOps_AI.git
cd ModelOps_AI
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 3000
~~~

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` for the activation step. Open the [dashboard](http://127.0.0.1:3000) or the [interactive API docs](http://127.0.0.1:3000/docs).

### Optional local model

With [Ollama](https://ollama.com/) running, stop the offline server and launch the app with a model selected.

~~~bash
ollama pull qwen2.5:3b
OLLAMA_MODEL=qwen2.5:3b python -m uvicorn app:app --host 127.0.0.1 --port 3000
~~~

The default endpoint is `http://127.0.0.1:11434`. The configured service receives the question and retrieved passage. Use a trusted endpoint and fictional data. Model responses can vary, so rerun the checks after changing models.

## Monitoring

To run the app with Prometheus and Grafana, stop the native server first. Create an untracked `.env` file with `GRAFANA_PASSWORD` set to a password of your choice.

~~~bash
docker compose up --build
~~~

| Service | Local address | What to inspect |
| --- | --- | --- |
| ModelOps AI | [Dashboard](http://127.0.0.1:3000) | Ask questions and run a comparison to generate data |
| FastAPI | [Metrics](http://127.0.0.1:3000/metrics) | Request counters and release scores |
| Prometheus | [Query console](http://127.0.0.1:9090) | Metrics scraped every five seconds |
| Grafana | [ModelOps dashboard](http://127.0.0.1:3001) | Sign in as `admin` with the password from `.env` |

P95 latency covers retrieval and answer generation for the last 50 requests. Evaluation traffic is excluded. Offline answers consume no model tokens. Run `docker compose down` to stop the services.

This is a single-user local app without authentication on the assistant API. SQLite keeps the last 50 requests, 15 release events and up to 20 extra checks per configuration. The database persists in `data/` or a Docker volume.

## Tests

~~~bash
python -m pytest -q
python check.py v4
~~~

The Python tests cover retrieval, rejection of unsupported model output, the release cycle, the contractor regression and isolation of hosted sessions. Run `python check.py v2` to reproduce a failed release with exit code 1.

The CLI reads the 12 checked-in cases. Browser-added cases stay in SQLite. To make a case permanent, add it to [the evaluation suite](fixtures/suite.json) and update the expected counts in [the tests](test_app.py).

## Code guide

| File | Purpose |
| --- | --- |
| [engine.py](engine.py) | Retrieval, answer selection, evaluation and release rules |
| [app.py](app.py) | FastAPI routes, SQLite state, revision checks and metrics |
| [index.html](index.html) | Assistant, release comparison, request log and policy library |
| [fixtures/](fixtures/) | Handbook, release configurations and evaluation questions |
| [monitoring/](monitoring/) | Prometheus configuration and provisioned Grafana dashboard |
| [quality.yml](.github/workflows/quality.yml) | GitHub Actions tests, release check and container smoke test |
