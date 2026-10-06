# IDTS — YOLO study trainer

Give it a dataset link and a list of YOLO model configs. It downloads and
validates the dataset, queues one training run per model on the GPU, and
streams logs, loss/mAP curves and a leaderboard to a web UI.

## Quick start

```bash
# Control plane (Python 3.12, managed by uv — system Python is untouched)
uv sync

# Dev loop: no GPU, no torch, stub trainer. Exercises the whole control plane.
scripts/dev.sh start local

# Real training on the DGX GPU pod
scripts/dev.sh start dgx
curl -X POST localhost:8000/admin/setup          # once: installs deps in-pod
```

From your own machine: `ssh -L 8000:localhost:8000 dgx`, then open
<http://localhost:8000>.

## Studies and experiments

A **study** is one dataset. An **experiment** is one training run against it.
Experiments are added over time, so several models and hyperparameter settings
share a single download. (`Run` is the name in the code and database;
"experiment" is the UI label for the same object.)

```bash
# 1. create the study - dataset only, no models
curl -X POST localhost:8000/studies -H 'content-type: application/json' -d '{
  "name": "african-wildlife",
  "dataset": {"url": "https://github.com/ultralytics/assets/releases/download/v0.0.0/African-wildlife.zip"}}'

# 2. add experiments to it, whenever
curl -X POST localhost:8000/studies/1/experiments -H 'content-type: application/json' -d '{
  "models": [{"model": "yolo11n.pt", "epochs": 50, "imgsz": 640},
             {"model": "yolov8n.pt", "epochs": 50, "imgsz": 640}]}'

# 3. same model, different hyperparameters - this is the point of a study
curl -X POST localhost:8000/studies/1/experiments -H 'content-type: application/json' -d '{
  "models": [{"model": "yolo11n.pt", "epochs": 50, "args": {"optimizer": "AdamW", "lr0": 0.002}}]}'
```

Or use the UI, which follows the same three steps: `/` lists studies with each
one's best mAP so far, `/studies/new` creates one from a dataset link, and the
study page is where you queue experiments. Bad checkpoint names are rejected at submission with a suggestion,
before anything claims the GPU.

Each run page shows the loss and mAP curves, per-class AP with instance counts,
the plots Ultralytics wrote (confusion matrix, PR/F1 curves, prediction grids),
a `best.pt` download, and a provenance panel with the dataset hash, seed, image
digest and every resolved training argument.

## How it fits together

```
Browser ──SSE──> FastAPI (login host) ──> SQLite (source of truth)
                      │
                      ├─> dataset fetch + validate (host: reliable egress)
                      └─> Scheduler ──> Backend
                                         ├─ K8sBackend : one GPU pod, exec per run
                                         └─ LocalBackend: subprocess (dev loop)
```

**One long-lived GPU pod.** `K8sBackend` creates `idts-trainer` once and
`exec`s each run into it. With a single GPU, per-run Jobs would only add an
image pull and a cold dependency install each time.

**Logs come from files, not `kubectl logs`.** The trainer writes `train.log`,
`events.jsonl` and `status.json` into the run directory on the shared volume,
so polling needs no `exec` and output survives the pod being deleted.

**Everything cluster-specific is a profile.** `profiles/{dgx,inhouse,local}.yaml`
hold the namespace, GPU resource name, concurrency, labels, image, storage
(hostPath vs PVC), `runAsUser` and auth mode. Moving to the in-house cluster is
a new profile, not a code change — see `profiles/inhouse.yaml`.

## Layout

| Path | What |
| --- | --- |
| `idts/core/` | config, `ClusterProfile`, SQLModel tables, request schemas |
| `idts/backends/` | `base.py` (the `Backend` protocol), `k8s.py`, `local.py` |
| `idts/datasets/` | fetchers, YOLO layout validator, weight prefetch |
| `idts/scheduler.py` | queue, run state machine, failure capture |
| `idts/api/` | routes, SSE streams, service layer |
| `idts/core/failures.py` | maps tracebacks to actionable messages (OOM, bad weights, …) |
| `idts/analysis/` | `tools.py` exact answers, `report.py` findings, `assistant.py` chat, `corpus.py` background |
| `idts/web/templates/` | Jinja2 + HTMX + Chart.js (no build step) |
| `trainer/train.py` | runs in the pod: Ultralytics wrapper |
| `trainer/stub_train.py` | torch-free fake trainer for the dev loop |
| `k8s/` | pod manifest template, one-time in-pod `setup.sh` |

## Run-directory contract

The trainer and the control plane share only a directory. Same contract for the
pod and the local subprocess:

| File | Direction | Purpose |
| --- | --- | --- |
| `config.yaml` | in | model, data path, train kwargs |
| `train.log` | out | stdout/stderr, tailed over SSE |
| `events.jsonl` | out | one JSON record per epoch, tailed over SSE |
| `summary.json` | out | final metrics, params, GFLOPs, best epoch |
| `status.json` | out | terminal marker — distinguishes a crash from a kill |

## Notes and limits

- **One GPU, so runs are serial.** A study's wall-clock time is the sum of its
  runs. `concurrency` in the profile raises this where there's more than one GPU.
- **The pod holds the MIG slice while it exists.** On the shared DGX that blocks
  other users. Set `idle_shutdown: true` in `profiles/dgx.yaml` to release it
  when the queue drains.
- **Pod Python is 3.10, the control plane is 3.12.** They never share a
  site-packages. `trainer/requirements-pod.txt` is installed by the pod's own
  interpreter into `<mount>/.local`; torch is **not** in it — the NGC image
  supplies torch and CUDA.
- **Datasets are cached by URL hash**, so several studies over one link cost
  one download.
- **Dataset sources.** HTTP(S) zip/tar, Roboflow Universe and HuggingFace are
  verified end to end. Google Drive is written but untested. The non-HTTP ones
  need `uv sync --extra fetchers`, and Roboflow needs `IDTS_ROBOFLOW_API_KEY`
  in `IDTS/.env`. Local filesystem paths are **not** supported yet.
- **Exports disagree on layout**, so `validate.py` normalises every `data.yaml`
  to `path: .` with split paths relative to the dataset root. Roboflow writes
  `val: ../valid/images`, which resolves outside the dataset and would fail in
  the pod; `valid/` and `validation/` are accepted as names for the val split.
- **MLflow is not wired up.** SQLite is the source of truth; MLflow is a v2 concern.

## v2: study analysis and assistant

Two layers, deliberately separated.

**Layer A — deterministic, no LLM.** `idts/analysis/tools.py` answers exact
questions from the database and run files: leaderboard, per-epoch curves,
per-class AP, run comparison (metric deltas plus which training arguments
differ), dataset profile, and a convergence read of each curve
(`still_improving` / `plateaued` / `overfitting`). `report.py` turns those into
a study report: headline result, findings, cautions and concrete next
experiments. Open it from a study page, or `GET /studies/{id}/report`.

The report is built to refuse overclaiming. It says when a gap between two runs
is within noise for the epoch budget, and when no run converged — in which case
the ranking reflects learning speed rather than model quality, and it names the
run most likely to overtake the leader given more epochs.

**Layer B — the assistant.** `POST /studies/{id}/chat` answers in natural
language but may only produce figures that a Layer A tool returned; each reply
lists the tool calls it made, so an answer can be audited. Architectural
background comes from a small curated corpus (`corpus.py`, ~3KB, inlined in the
prompt — small enough that a vector store would add a dependency and a failure
mode for no benefit), and the prompt requires it be labelled as background
rather than measurement.

Configure the provider with one env var in `IDTS/.env`:

```bash
IDTS_LLM_MODEL=groq/openai/gpt-oss-120b   # or openai/gpt-4o, anthropic/..., xai/...
IDTS_LLM_API_KEY=...
```

Needs `uv sync --extra llm`. Without a key the chat panel explains what is
missing and everything in Layer A keeps working. `GET /assistant/models` asks
the provider which models the key can actually use — litellm's static registry
lags behind what Groq serves. Tool calling is required, which rules out several
models.

**Known limitation.** Grounding stops invented *figures*, not invented
*relationships*: in testing the model quoted the right GFLOPs for two runs and
then described the larger one as smaller. The prompt therefore tells it to take
comparative conclusions from `study_report` rather than deriving its own, which
also cut a typical answer from six tool-calling rounds to two. Treat the report
as authoritative and the chat as a convenient way to interrogate it.

**Token budget.** The whole conversation is resent on every tool-calling round,
so fixed overhead is paid `MAX_STEPS` times. Groq's free tier is 8000
tokens/minute; the YOLO corpus is served as a tool rather than pinned into the
prompt for exactly this reason (it was costing ~800 tokens per round), long
metric curves are downsampled, and a rate limit is retried using the delay the
provider reports.

## Tests

```bash
uv run pytest -q        # 104 tests, no GPU, cluster or LLM key needed
```
