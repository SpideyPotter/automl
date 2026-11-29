# AutoMl — YOLO study trainer

Give it a dataset link and a list of YOLO model configs. It downloads and
validates the dataset, queues one training run per model on the GPU, and
streams logs, loss/mAP curves and a leaderboard to a web UI.

## Quick start

```bash
# Control plane (Python 3.12, managed by uv — system Python is untouched).
# Not --all-extras: that would pull torch onto the host; training runs in the pod.
uv sync --extra fetchers --extra llm --extra dev
ln -sfn "$PWD/.venv/bin/automl" ~/.local/bin/automl   # once: puts `automl` on PATH

# Dev loop: no GPU, no torch, stub trainer. Exercises the whole control plane.
automl start local

# Real training on the DGX GPU pod
automl start dgx
automl setup                                          # once: installs deps in-pod
```

The `automl` command works from any directory:

| command | what it does |
|---|---|
| `automl start [profile] [--port N] [--host H] [-f]` | start the server in the background (`-f`: in this terminal) |
| `automl stop` | stop it |
| `automl status` | running or not, plus its health (exit 0 running, 3 stopped) |
| `automl logs [-f] [-n N]` | show or follow `automl-api.log` |
| `automl setup [--force]` | one-time dependency install in the trainer pod |
| `automl url` / `automl version` | the web UI address / version and workspace |

The link points at the project's own `.venv`, so `uv sync` keeps the command's
dependencies current. `scripts/dev.sh` still works and forwards to it.

## Sign-in (for the Android app or any non-tunnel access)

Sign-in is off by default: while the API listens on 127.0.0.1, only people with
an SSH tunnel can reach it. Turn it on before exposing it anywhere else.

```bash
automl user add ada --role admin        # asks for a password (10+ characters)
automl user add bob                      # a member
automl start dgx --auth                  # or put AUTOML_AUTH=true in .env
```

- Apps send `POST /auth/token {"username", "password", "label"}` and then
  `Authorization: Bearer <token>` on every request. Tokens last 90 days
  (`AUTOML_TOKEN_DAYS`). `GET /auth/me` returns who you are, and
  `POST /auth/logout` revokes the token.
- The web UI shows a sign-in page and keeps the same kind of token in an
  HttpOnly, SameSite=Strict cookie.
- Members can do everything except approve or reject generated models and run
  `/admin/setup`. Those need an admin.
- Only `/healthz`, `/metrics` and the sign-in routes stay open.
- `automl start --host 0.0.0.0` refuses to start with sign-in off.
- Other account commands: `automl user list | passwd NAME | role NAME admin|member | signout NAME | remove NAME`.

Sign-in does not add TLS. Put an HTTPS reverse proxy in front of the API before
phones connect over a network you don't control.

## Access from your Mac when AutoMl runs inside a pod

Forward port 8000 in two steps:

```text
Mac localhost:8000 → SSH tunnel → main node localhost:8000 → kubectl port-forward → AutoMl pod:8000
```

**1. On the main node**, find the pod running the AutoMl API and forward its
port to the main node’s loopback interface:

```bash
kubectl -n dgx-s-bmu-cse-230480-restricted get pods
kubectl -n dgx-s-bmu-cse-230480-restricted port-forward --address 127.0.0.1 pod/<automl-api-pod> 8000:8000
```

Replace `<automl-api-pod>` with the pod running the web/API process. The
`automl-trainer` pod is the training executor; select it only if you also started
the AutoMl API inside that pod. Use your deployment’s namespace if different.
Keep this command running.

**2. In a terminal on your Mac**, forward your local port to the main node:

```bash
ssh -N -o ExitOnForwardFailure=yes -L 8000:127.0.0.1:8000 <username>@<main-node-host>
```

Replace `<username>` and `<main-node-host>` with your SSH login details, or use
an SSH config alias such as `dgx` in place of `<username>@<main-node-host>`.
Keep this terminal open too.

**3. On your Mac**, open <http://localhost:8000>. To check connectivity:

```bash
curl http://localhost:8000/healthz
```

If port 8000 is already occupied on your Mac, use
`-L 18000:127.0.0.1:8000` and open <http://localhost:18000>.
Restart the Kubernetes port forward if the API pod is replaced.

When the API runs directly on the main node, only the SSH tunnel in step 2 is
needed.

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

**One long-lived GPU pod.** `K8sBackend` creates `automl-trainer` once and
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
| `automl/core/` | config, `ClusterProfile`, SQLModel tables, request schemas |
| `automl/backends/` | `base.py` (the `Backend` protocol), `k8s.py`, `local.py` |
| `automl/datasets/` | fetchers, YOLO layout validator, weight prefetch |
| `automl/scheduler.py` | queue, run state machine, failure capture |
| `automl/api/` | routes, SSE streams, service layer |
| `automl/core/failures.py` | maps tracebacks to actionable messages (OOM, bad weights, …) |
| `automl/analysis/` | `tools.py` exact answers, `report.py` findings, `assistant.py` chat, `corpus.py` background |
| `automl/web/templates/` | Jinja2 + HTMX + Chart.js (no build step) |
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
  For Kubernetes, set `gpu_count` to at least `concurrency`; concurrent runs
  receive distinct GPU indices in the shared pod (one GPU per run).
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
  need `uv sync --extra fetchers`, and Roboflow needs `AUTOML_ROBOFLOW_API_KEY`
  in the project’s `.env`. Local filesystem paths are **not** supported yet.
- **Exports disagree on layout**, so `validate.py` normalises every `data.yaml`
  to `path: .` with split paths relative to the dataset root. Roboflow writes
  `val: ../valid/images`, which resolves outside the dataset and would fail in
  the pod; `valid/` and `validation/` are accepted as names for the val split.
- **MLflow is not wired up.** SQLite is the source of truth; MLflow is a v2 concern.

## Missing validation images

If a downloaded dataset has training images but no usable validation split, the
study page explains the issue and offers two explicit actions:

- **Create 80/20 split:** hold out 20% of training images with a fixed seed (42),
  preserving any existing test split. Related images may need a custom split.
- **Use test images for validation:** keep all training images and repurpose the
  test split. The results no longer have an independent test set.

Both actions create a dataset copy for the selected study, preserve the source
and other studies, and record the choice in dataset metadata. Dataset changes are
blocked once an experiment has started. No repair runs until the user chooses.
The JSON API accepts `POST /studies/{id}/repair-dataset` with
`{"strategy": "split_train"}` or `{"strategy": "use_test"}`.

## Recovery and scheduler ownership

Run one API worker per workspace. The scheduler takes an exclusive filesystem
lock at startup and rejects a second owner. This protects this single-control-plane
deployment; it is not distributed leader election. Replicated deployments need a
database lease or Kubernetes Lease and storage with appropriate locking semantics.

On restart, interrupted dataset preparation resumes. Queued runs with an existing
live trainer or terminal result are reconciled before capacity is checked, avoiding
duplicate launches after a crash between process launch and database commit.
Kubernetes process checks verify the run directory in the command line and reject
zombies and reused PIDs. Probe/connection errors remain scheduler errors rather
than being treated as free capacity. Dead training processes fail their runs even
when the sleeping GPU pod remains healthy.

With `idle_shutdown: true`, the scheduler deletes the pod after
`idle_shutdown_seconds` without queued or active work and without live trainers.
A queued run waiting for dataset preparation keeps the pod from shutting down.
Live but hung training processes still require operator cancellation; there is
currently no training heartbeat or automatic checkpoint resume.

## v2: study analysis and assistant

Two layers, deliberately separated.

**Layer A — deterministic, no LLM.** `automl/analysis/tools.py` answers exact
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
background comes from a small curated corpus (`corpus.py`) retrieved through
`yolo_background`, and the prompt requires it be labelled as background
rather than measurement.

Chat guardrails are enforced in the server: every request receives a fresh
`study_report` tool result, and run-based tools verify study membership before
reading artifacts. Tool names, argument types, and metric names are allow-listed.
Questions and history are bounded, tool execution and result sizes are capped,
and provider errors are replaced with generic messages. The browser prevents
concurrent submissions and sends only the most recent 20 history turns.
The prompt treats retrieved text and client history as untrusted, distinguishes
validation scores from held-out test results, and avoids equating GFLOPs with
measured latency. These controls supply evidence and restrict access; they do
not mechanically verify the factual accuracy of generated prose. Chat history
is supplied by the client and is not an authoritative source of measurements.

A separate topic gate checks each question before any study data is retrieved.
It allows model training, datasets, evaluation, performance analysis, and related
troubleshooting; unrelated or mixed-topic requests receive a fixed refusal.
Only prior user questions can supply context for brief follow-ups. A second gate
reviews the generated answer before it is returned. Both checks accept only an
exact `ALLOW` response; anything else is refused. These checks use the configured
language provider and add two calls for accepted questions, one for rejected
questions. Provider failures return an unavailable error rather than bypassing
the gate. Topic classification is probabilistic and should be evaluated against
adversarial prompts when changing providers or models.

Configure the provider with one env var in the project’s `.env`:

```bash
AUTOML_LLM_MODEL=groq/openai/gpt-oss-120b   # or openai/gpt-4o, anthropic/..., xai/...
AUTOML_LLM_API_KEY=...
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

## Experiment planning agent

Create a study from a dataset link as usual. When the dataset is ready, open
**Prepare experiments with AI** on the study page and describe the training
goal. Review the proposed models, epochs, image sizes, and batch sizes, then
choose **Queue proposed experiments** to submit them to the scheduler.

The agent runs inside the FastAPI control plane and uses the study assistant's
LLM configuration. Install the optional dependencies with `uv sync --extra llm`
and configure `AUTOML_LLM_MODEL` and `AUTOML_LLM_API_KEY` if needed.
The provider receives the goal, aggregate dataset statistics, and the model
catalog. Plans are limited to four runs using registered detection models.

API clients can POST `{"goal":"Compare YOLO11n and Faster R-CNN for 20 epochs"}`
to `/studies/{id}/experiment-plan`, then submit the returned `models` to
`/studies/{id}/experiments`.

## Start from a goal

Open **Agent** in the top bar (or `/agent`) and finish the sentence "Find a
dataset for …", e.g. "potholes on roads from a dashcam". The agent:

1. turns it into short searches and the object names it implies (LLM; without
   one, the goal's own words are used),
2. searches Hugging Face Hub (no key) and Roboflow Universe
   (`AUTOML_ROBOFLOW_API_KEY`) for object detection datasets,
3. checks each Hugging Face hit's files to see whether AutoMl can read it
   (YOLO folders, COCO, VOC, Parquet, zipped splits; gated repos and loading
   scripts are shown greyed out),
4. ranks them on class match, size, license and popularity, and lets the LLM
   reorder the top few with one line on why each fits.

Results are a sheet of sample images from each dataset with its own boxes
drawn on them: Roboflow's thumbnail plus its annotation overlay, or the first
row from Hugging Face's dataset viewer with its boxes drawn by the page.
Preview images are only taken from Roboflow and Hugging Face hosts. Goals you
started are listed under **Your goals** with where each one stands.

Nothing downloads until you press **Use this dataset**. That creates the study,
and once the dataset is ready an experiment plan is drafted from the same goal
and shown on the study page. It queues only when you press **Queue these
experiments** (API clients can opt in to `auto_queue`). Always check the
license before commercial use.

| Step | API |
|---|---|
| Search | `POST /datasets/search {"goal": "..."}` → ranked `candidates` |
| Create | `POST /studies/from-goal {"goal": "...", "candidate": {<one candidate>}, "auto_queue": false}` |
| Watch | `GET /studies/{id}/goal` → `waiting_for_dataset` → `planning` → `ready` (or `failed`) |
| Queue | `POST /studies/{id}/goal/queue` (409 if already queued) |
| Retry | `POST /studies/{id}/goal/plan` after a failure, or for a different plan |

Hugging Face datasets stored as Parquet (`image` + `objects` with `bbox` and
`category`) are converted to YOLO. The box format (`xywh`, `xyxy` or
normalised) is decided once per dataset from the data and recorded as
`hf_box_format` in the converted `data.yaml`.

## Tests

```bash
uv run pytest -q        # no GPU, cluster or LLM key needed
```

## Project naming

The product is **AutoMl**, the Python package is `automl`, and configuration
variables use the `AUTOML_` prefix. Start the API with
`automl start local` (or `uv run uvicorn automl.api.app:app` directly).
Run `uv sync` after upgrading from the former package name.

Existing `idts.db` databases and legacy dataset/setup cache markers remain
readable. The DGX profile retains the existing physical checkout path; update
`host_path` if you move the checkout. Kubernetes pod names now use `automl-trainer`.

### Dataset format adapters

Dataset registration automatically detects **YOLO detection**, **COCO detection JSON**,
_and **Pascal VOC XML**_ after download. Download providers (HTTP, Drive, Roboflow,
Hugging Face) are independent of annotation formats.

- YOLO keeps the existing validation and layout repair behavior.
- COCO accepts split folders such as `train/_annotations.coco.json` and
  `valid/_annotations.coco.json`, or standard `annotations/instances_train2017.json`
  and `instances_val2017.json` with `train2017/` and `val2017/` images.
  Sparse category IDs are mapped to contiguous training IDs. Crowd annotations
  are rejected because the current trainer cannot preserve crowd semantics.
- VOC accepts `train/Annotations/` and `val/Annotations/` with sibling
  `JPEGImages/` folders, or `ImageSets/Main/train.txt` and `val.txt` manifests.
  VOC boxes are interpreted as one-based inclusive coordinates.

COCO and VOC produce a sibling `<download-directory>.yolo/` dataset; source files
are retained. Conversion requires explicit train and validation splits, preserves
background images, and rejects invalid boxes. No validation split is invented.
Only object detection is supported by these adapters.

To add a format, implement the `DatasetAdapter` protocol in
`automl/datasets/adapters/` and register an instance using `register(adapter)`.
`prepare(root, format="auto")` detects, converts, and validates the dataset and
returns the existing `ValidationResult`. Python callers can select a format
explicitly. The API currently detects formats automatically. Adapter provenance
is stored in dataset statistics.

### Training engine adapters

Object detection experiments can now mix these model families in one study:

| Engine | Model references |
| --- | --- |
| Ultralytics | YOLO `.pt` weights and detection YAMLs; RT-DETR `rtdetr-l.pt`, `rtdetr-x.pt`, and `rtdetr-*.yaml` architectures |
| Torchvision | `fasterrcnn_resnet50_fpn`, `retinanet_resnet50_fpn`, `fcos_resnet50_fpn` |

The engine is inferred from the model reference. JSON clients may also specify
`engine: "ultralytics"` or `engine: "torchvision"`; incompatible combinations
are rejected. The task currently supported is `object_detection`.
`GET /training/models` lists the available engines and model choices.

Example experiment request to `POST /studies/<id>/experiments`:

```json
{
  "models": [
    {"model": "yolo11n.pt", "epochs": 50},
    {"model": "rtdetr-l.pt", "epochs": 50, "batch": 2},
    {"model": "fasterrcnn_resnet50_fpn", "epochs": 50, "batch": 2},
    {"model": "retinanet_resnet50_fpn", "epochs": 50, "batch": 2},
    {"model": "fcos_resnet50_fpn", "epochs": 50, "batch": 2}
  ]
}
```

Torchvision defaults to batch 2, SGD at learning rate 0.005, momentum 0.9,
weight decay 0.0005, and zero data-loader workers. Adam and AdamW default to
learning rate 0.001. Supported extra options are `optimizer`, `lr0`, `momentum`
(SGD only), `weight_decay`, `workers`, `seed`, `patience`, `cos_lr`, and `lrf`
(with cosine scheduling). Patience defaults to zero, disabling early stopping.
YOLO augmentation options are rejected for Torchvision. `imgsz` caps the longest
side while preserving aspect ratio; backbone batch-normalization running
statistics are frozen, supporting batches of one. No augmentations are applied
by this initial Torchvision adapter.

Official Torchvision COCO checkpoints are fetched and checksum-verified by the
control plane before queueing. Class-dependent heads are initialized for the
study's classes. `pretrained: false` disables both detector and backbone weights;
it makes no checkpoint download. Dataset class IDs are shifted by one internally
to reserve background ID zero, and restored in per-class reports.

Both engines write the same epoch events, summary, and terminal status. Torchvision
also saves `torchvision/args.yaml` and `torchvision/weights/{best,last}.pt`.
The existing best-weights download endpoint serves its best checkpoint.
Torchvision checkpoints contain model and optimizer state dictionaries, architecture,
class names, label offset, epoch, metrics, and resolved training options.

Torchvision AP uses TorchMetrics with the pycocotools backend, COCO IoU thresholds
0.50–0.95 and at most 100 detections per image. Precision, recall, and GFLOPs remain
unreported for this engine. Evaluation implementations differ between engines;
use a common evaluator for tightly controlled benchmark comparisons.

The `TrainingAdapter` protocol and dispatcher live in `automl/training/`.
Adapters implement `train(config, run_directory, events)` and return a summary.
Keep engine dependencies lazy so the control plane does not import torch.
Add model capabilities and option validation in `catalog.py` when adding an engine.

### GPU pod verification

Run real training checks inside the GPU pod described by `profiles/dgx.yaml` and
`k8s/trainer_pod.yaml.j2`. The NGC image supplies matched torch, torchvision, and
CUDA builds. `k8s/setup.sh` preserves those builds with dependency constraints and
installs the extra evaluation libraries. A dependency fingerprint invalidates
older setup markers when the requirements or setup script change.

With official Torchvision and RT-DETR checkpoints already prefetched into `weights/`:

```bash
kubectl -n dgx-s-bmu-cse-230480-restricted exec automl-trainer -- \
  env AUTOML_GPU_TESTS=1 python -m pytest -q tests/test_training.py
```

These checks perform one real GPU epoch for YOLO, RT-DETR, and all three Torchvision
models, verify RT-DETR L/X pretrained inference, custom Torchvision heads and backpropagation, test AP against
perfect predictions, and check progress events, statuses, and saved checkpoints.
The training image needs pytest in addition to the runtime requirements.

## Prometheus and Grafana monitoring

The API exposes `GET /metrics` in Prometheus format. It reports current experiment,
dataset and study counts by state, scheduler availability/errors, and the last
observed free/total training slots. Counts come from SQLite on each scrape and
survive API restarts. Capacity is omitted until the scheduler has observed it;
`automl_capacity_known` distinguishes unknown capacity from zero free slots.
No run IDs, dataset URLs, or error messages are exported as labels. These are
control-plane metrics; GPU utilization and memory need a separate GPU exporter.

Start the API as usual, then on the same **Linux host** with Docker Compose:

```bash
export GRAFANA_ADMIN_PASSWORD='choose-a-strong-password'
docker compose -f monitoring/compose.yaml up -d
curl http://127.0.0.1:8000/metrics
```

Open Grafana at <http://localhost:3000> and sign in as `admin` using that password.
The **AutoMl / AutoMl Overview** dashboard and Prometheus data source are provisioned
at startup. Prometheus is at <http://localhost:9090>; check its Targets page for an
`UP` AutoMl target. Data persists in Docker volumes; retention is 15 days.

The stack uses host networking and loopback bindings. If the API runs in a pod,
first forward its port to this host as described above. If monitoring runs on
another host, edit the target in `monitoring/prometheus.yml` to the reachable API
address. Keep `/metrics` on a trusted network; the API does not authenticate it.
For remote access, add SSH forwards for ports 3000 and 9090 using the same pattern
as port 8000. Stop monitoring with `docker compose -f monitoring/compose.yaml down`.
Run one API worker per workspace, as required by the scheduler.


### RT-DETR model family

RT-DETR uses the Ultralytics training engine and its `RTDETR` loader, selected
from the `rtdetr-` model-name prefix. Supported pretrained references are
`rtdetr-l.pt` and `rtdetr-x.pt`. Architecture YAMLs such as `rtdetr-l.yaml`
can train from scratch with `pretrained: false`; custom RT-DETR YAML names
must also begin with `rtdetr-` so the correct loader is selected.

RT-DETR defaults to batch 2. Image size must be at least 128 to supply enough
feature locations for the default 300 detection queries. Scratch training with
a `.pt` checkpoint is rejected before queueing; supply an architecture YAML.
Model family is included in run configuration, summaries, and provenance.
The model catalog and experiment form now list the RT-DETR choices.

Example: `{"model": "rtdetr-l.yaml", "pretrained": false, "epochs": 50,
"imgsz": 640, "batch": 2}` uses the same prepared detection datasets, leaderboard,
progress events, and best-checkpoint download as other detection models.
See the [Ultralytics RT-DETR documentation](https://docs.ultralytics.com/models/rtdetr/)
for architecture details.
