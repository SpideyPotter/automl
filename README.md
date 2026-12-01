# AutoMl

Describe what you want to detect, and AutoMl finds a dataset, plans the
experiments, trains the models on your Kubernetes GPU and tells you which one
to use.

![Studies list](docs/screenshots/studies.png)

## How the training is automated

You write one sentence, such as "potholes on roads, seen from a dashcam". After
that, the only steps that need a person are picking a dataset and approving the
plan.

```mermaid
flowchart LR
    A[Goal in plain words] --> B[Dataset search]
    B --> C[Download and check]
    C --> D[Experiment plan]
    D --> E[GPU queue]
    E --> F[Training in the pod]
    F --> G[Report and best model]
    F -- failed run --> H[Diagnosis and retry]
    H --> E
```

1. **Find a dataset.** The agent turns your goal into searches on Hugging Face
   and Roboflow Universe. It checks that each result is in a format AutoMl can
   read, then ranks the results by class match, size, license and popularity.
   Each result shows sample images with their labelled boxes drawn on, so you
   can see what you would be training on.
2. **Download and check it.** AutoMl downloads the dataset you pick and converts
   it to YOLO layout (from COCO, VOC, Parquet and others). It then counts
   images, boxes, classes, small objects and class imbalance. If there is no
   validation split, it says so and offers to make one. Nothing is changed
   until you choose.
3. **Plan the experiments.** An LLM reads the dataset statistics and the model
   catalog, then proposes up to four runs: model, epochs, image size and batch
   size. Batch sizes are capped at what each model fits in GPU memory, so a
   plan can't crash the GPU. You review the plan and queue it.
4. **Queue and train.** The scheduler sends runs to one long-lived GPU pod as
   slots free up. The trainer writes logs, per-epoch metrics and a status file
   to shared storage, and the web UI streams these live.
5. **Handle failures.** When a run fails, AutoMl reads the traceback and names
   the cause: out of GPU memory, quota, a diverged loss, a full disk or bad
   weights. It says what to change and offers one-click retries, grouped by
   cause.
6. **Report.** When the runs finish, the study shows the most accurate model
   and the best value for the compute it uses, on a chart of accuracy against
   compute. The report also flags runs that hadn't finished learning, gaps too
   small to trust, and what to try next. Every figure comes from the database
   and run files, not from the LLM.

You can also skip the agent. Paste a dataset link, pick models yourself, and
use AutoMl as a training queue with a leaderboard.

## Screenshots

**Start from a goal.** The agent searches, shows sample images and drafts a plan.

![Agent](docs/screenshots/agent.png)

**Study results.** The accuracy-versus-compute chart and the leaderboard for
32 experiments on one dataset.

![Study](docs/screenshots/study.png)

**Run detail.** Metrics, the model's boxes next to the ground-truth labels,
loss and mAP curves, and a download of `best.pt`.

![Run](docs/screenshots/run.png)

**Report.** The winner, the margin it won by, and what the numbers do and
don't support.

![Report](docs/screenshots/report.png)

<table><tr>
<td width="62%"><b>New study from a link</b>, or reuse a dataset already downloaded.<br><br><img src="docs/screenshots/new-study.png" alt="New study"></td>
<td width="38%"><b>On a phone.</b> The web UI is responsive, and there is an Android app.<br><br><img src="docs/screenshots/phone-study.png" alt="Study on a phone"></td>
</tr></table>

## Quick start

AutoMl needs Python 3.12 and [uv](https://docs.astral.sh/uv/). The control
plane never installs torch; training runs inside the GPU pod.

```bash
uv sync --extra fetchers --extra llm --extra dev
ln -sfn "$PWD/.venv/bin/automl" ~/.local/bin/automl   # puts `automl` on PATH
```

Try it without a GPU. A stub trainer produces fake curves, which is enough to
use every screen:

```bash
automl start local
```

Then train for real on a Kubernetes GPU:

```bash
automl start dgx        # or your own profile, see Configuration
automl setup            # once per fresh pod: installs training packages
```

Open <http://127.0.0.1:8000>. On a remote machine, forward the port first:

```bash
ssh -L 8000:localhost:8000 <user>@<host>
```

## Commands

| Command | What it does |
|---|---|
| `automl start [profile] [--port N] [--host H] [--auth] [-f]` | Start the server in the background (`-f` keeps it in this terminal) |
| `automl stop` | Stop it |
| `automl status` | Running or not, and its health |
| `automl logs [-f] [-n N]` | Show or follow the server log |
| `automl setup [--force]` | Install training packages in the GPU pod |
| `automl user add NAME [--role admin]` | Add an account for sign-in |
| `automl url` / `automl version` | Web address, version and workspace |

## Configuration

**Cluster profiles.** Everything specific to a cluster lives in
`profiles/*.yaml`: namespace, GPU resource name (`nvidia.com/gpu` or a MIG
slice), GPU count, image, storage (hostPath or PVC), CPU and memory, and batch
sizes. `dgx.yaml` is the shared DGX with one MIG slice. `inhouse.yaml` is a
cluster with full GPUs and a PVC. `local.yaml` is the no-GPU dev loop. To use
another cluster, copy a profile and edit it.

**Keys in `.env`.** All of these are optional:

```bash
AUTOML_LLM_MODEL=groq/openai/gpt-oss-120b   # any litellm model with tool calling
AUTOML_LLM_API_KEY=...                       # dataset ranking, plans, chat
AUTOML_ROBOFLOW_API_KEY=...                  # Roboflow search and downloads
AUTOML_AUTH=true                             # require sign-in
```

Without an LLM key, the deterministic parts still work: search, training, the
leaderboard and the report. Only the plain-language planning and chat are
turned off.

**Sign-in.** Sign-in is off by default, because the server only listens on
127.0.0.1. Turn it on before exposing the server anywhere else; `--host 0.0.0.0`
refuses to start without it. Sign-in does not add HTTPS, so put a TLS proxy in
front of it.

## What it trains

- **Ultralytics:** YOLOv8, YOLOv10, YOLO11 and YOLO12 at every size, and
  RT-DETR.
- **Torchvision:** Faster R-CNN, RetinaNet and FCOS.
- **Models not in the catalog:** a coding agent writes the model and runs a
  one-epoch smoke test. An admin then approves it before it can be used.

All models share one leaderboard and are scored by the same mAP50-95, so the
results compare fairly.

## How it fits together

```
Browser / Android ──> FastAPI + HTMX UI ──> SQLite (source of truth)
                          │
                          ├─ agents: dataset search, experiment planner, coder
                          ├─ datasets: fetch, convert, validate, repair
                          └─ scheduler ──> backend
                                            ├─ Kubernetes: one GPU pod, a process per run
                                            └─ local: subprocess with the stub trainer
```

The trainer and the server share only a run directory: `config.yaml` in, and
`train.log`, `events.jsonl`, `summary.json` and `status.json` out. Output
survives a pod restart, and a server restart picks up runs that are still
training.

| Path | What |
|---|---|
| `automl/agents/` | Goal-to-study flow, experiment planner, coding agent |
| `automl/datasets/` | Search, fetchers, format conversion, validation, repair |
| `automl/scheduler.py` | Queue and run state machine |
| `automl/backends/` | Kubernetes and local backends |
| `automl/analysis/` | Leaderboard, report findings, grounded chat |
| `automl/core/failures.py` | Turns tracebacks into a cause and a fix |
| `automl/web/` | Jinja templates, HTMX, no build step |
| `trainer/` | Runs inside the pod |
| `profiles/` | One file per cluster |
| `android-handoff/` | Spec and API for the Android app |

## More

- [Reference](docs/reference.md): sign-in, the API with curl examples, dataset
  repair, crash recovery, the assistant's guardrails, the planner, and the goal
  API.
- [Android app spec](docs/android/app-spec.html) and its [OpenAPI](docs/android/openapi.json).

## Tests

```bash
uv run pytest -q        # no GPU, cluster or LLM key needed
```
