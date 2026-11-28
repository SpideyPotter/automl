# Section briefs: what each section must say

These are notes, not prose. Write every sentence yourself; check every number against `results/`.
Word budget: about 5,000 in total. All numbers are mean ± sample std over seeds {0,1,2}, best-epoch validation metrics.

## Key numbers (from results/summary.csv, overhead.txt)
| Model | Params | GFLOPs | mAP50 | mAP50:95 | Train min |
|---|---|---|---|---|---|
| YOLO11n | 2.6M | 6.5 | 0.953±0.003 | 0.795±0.005 | 1.9±0.0 |
| YOLOv8n | 3.0M | 8.2 | 0.949±0.005 | 0.782±0.003 | 1.7±0.1 |
| RT-DETR-L | 32.8M | 109.9 | 0.961±0.003 | 0.842±0.005 | 12.7±0.2 |
| Faster R-CNN R50-FPN | 41.3M | n/r | 0.928±0.001 | 0.734±0.004 | 15.2±0.1 |
| YOLO11n scratch | 2.6M | 6.5 | 0.746±0.028 | 0.510±0.025 | 2.0±0.0 |

- Ablation Δ (scratch − pretrained): mAP50 −0.207, mAP50:95 −0.285. The seed std is about 6× larger when training from scratch.
- Overhead from submission to running: 5.32±0.26 s, n=15, range 5.15–5.83 s. It is bounded by the scheduler poll interval.
- Precision/recall (Ultralytics models only):
  - YOLO11n: P 0.950, R 0.893
  - RT-DETR: P 0.950, R 0.918
  - scratch: P 0.772, R 0.647

## Abstract (200–250 words, one paragraph)
- Problem: detector comparisons on shared, quota-limited university GPUs are manual and hard to repeat.
- Gap: AutoML/HPO tools assume they own the compute; MLOps stacks need cluster-admin rights.
- Method: the AutoMl control plane, one long-lived pod on a MIG slice, a file contract, and format adapters.
- Evaluation: African Wildlife, 4 detector families, 3 seeds, a pretrained-vs-scratch ablation.
- Headline numbers:
  - RT-DETR-L reaches 0.842 mAP50:95
  - YOLO11n gives 0.795 in about 1/7 of the time
  - pretraining adds 0.285
  - control-plane overhead is about 5 s per run
- Significance: the comparison is reproducible on one 2g.35gb slice without admin rights.

## Keywords
AutoML; Kubernetes; MLOps; Multi-Instance GPU; Object detection; Reproducibility

## I. Introduction (600–800 words)
- **P1 Context**
  - ML systems carry hidden technical debt [sculley2015hidden].
  - MLOps [kreuzberger2023mlops], SE for ML [amershi2019se4ml].
  - AutoML [he2021automl].
  - Universities partition GPUs (H200 → MIG slices) [nvidia2024mig].
- **P2 Problem:** the per-experiment loop
  - get the dataset → check and convert the labels → write the config → launch under the quota → watch it → collect the metrics → repeat over seeds → compare.
  - It is error-prone: a mistyped seed, wrong label format or lost logs break the run.
- **P3 Gap**
  - auto-sklearn [feurer2015autosklearn], Optuna [akiba2019optuna], Vizier [golovin2017vizier] and Tune [liaw2018tune] search hyperparameters but assume they control the compute.
  - MLflow [chen2020mlflow] and ModelDB [vartak2016modeldb] track experiments but do not schedule them.
  - **Fix needed:** the skeleton cites `zaharia2018mlflow`, which does not exist in the bib. Use `chen2020mlflow`.
  - No tool goes from a dataset link to a seed-replicated, multi-family comparison inside a non-admin, single-slice namespace.
- **P4 RQs**
  - RQ1: end-to-end multi-family comparison on one slice, and how the families compare.
  - RQ2: how much pretraining contributes, and the control-plane overhead.
- **P5 Contributions**
  - (1) the architecture: control plane + one long-lived GPU pod + run-directory contract
  - (2) format adapters (YOLO/COCO/VOC) with validation before queueing
  - (3) a 15-run benchmark plus an ablation on an H200 2g.35gb slice
  - (4) a diagnosis of a Faster R-CNN divergence that came from backbone setup, and its fix
- **P6** Roadmap sentence: sections II–VII.
- **Caution:** do not call AutoMl a hyperparameter *search*. It runs a fixed plan of configurations and seeds.

## II. Related Work (700–900 words + Table I)
Group the papers by theme and end each group with what it lacks. Fill Table I from `literature-matrix.md`.
- **A. AutoML/HPO:** feurer2015autosklearn, jin2019autokeras, akiba2019optuna, golovin2017vizier, li2018hyperband, liaw2018tune, hutter2019automl, he2021automl.
  - Lacks: they optimise one model or search space; they do not run cross-family benchmarks; they assume control of the cluster.
- **B. MLOps/experiment tracking:** kreuzberger2023mlops, amershi2019se4ml, vartak2016modeldb, chen2020mlflow, sculley2015hidden.
  - Lacks: tracking without execution, or heavy platforms.
- **C. GPU cluster scheduling:** verma2015borg, burns2016borg, gu2019tiresias, jeon2019philly, li2022miso (MIG-aware).
  - Lacks: these are operator-side; ours is tenant-side, inside a fixed quota.
- **D. Detectors:**
  - YOLO line: redmon2016yolo, jocher2023ultralytics
  - two-stage: ren2015fasterrcnn, lin2017fpn
  - transformers: carion2020detr, zhao2024rtdetr
  - COCO metric: lin2014coco
- **E. Reproducibility:** pineau2021reproducibility, bouthillier2021variance. This is the justification for 3 seeds and mean±std.
- **F. LLM agents for ML:** huang2024mlagentbench, zhang2023automlgpt, yao2023react. Include only if you describe the experiment agent; otherwise cut this group.
- Table I columns: what each system does (scheduling? multi-family? seeds? non-admin? MIG?). Mark AutoMl's row with ✓ where it is supported.

## III. Background and Problem Formulation (300–500 words)
- MIG basics: an H200 is split into isolated slices; `2g.35gb` = 2 compute slices and 35 GB.
- Namespace quota:
  - 1 slice, 16 CPU, 32 Gi
  - Kyverno requires every pod to request a GPU
  - pods run as a fixed non-root uid
- Formulation:
  - Given a dataset D, a set of configurations C, and seeds S
  - produce for each c ∈ C the mean±std of metric m over S
  - under the constraint that at most 1 GPU pod exists at a time
  - minimise operator effort and overhead Δctl
- Notation table: D, C, S, m, Δctl, IoU, AP, mAP.

## IV. Proposed Methodology (900–1,200 words)
- **A. Architecture (Fig. 1)**
  - FastAPI control plane on the head node with SQLite as the single source of truth.
  - `K8sBackend` keeps one long-lived trainer pod; each run is a process started with `exec`.
  - Pod and head node share the `/workspace` volume.
  - Why: a Job per run would pull the image and install dependencies cold every time, and the quota allows only one GPU anyway. One SQLite database is enough for a single control plane; MLflow is not needed.
- **B. Ingestion and validation**
  - The dataset link is downloaded, and its format (YOLO/COCO/VOC) detected.
  - Labels are normalised to the YOLO layout and validated *before* queueing.
  - Why: one canonical layout instead of a loader per engine.
- **C. Scheduling and execution (Algorithm 1)**
  - Each tick: poll the running runs' `status.json`; if the slot is free, pop the next queued run, write its `config.yaml` and start it by `exec`.
  - Each run writes `train.log`, `events.jsonl`, `summary.json` and `status.json` into its run directory.
  - Why files and not `kubectl logs`: they survive pod deletion, and polling them needs no exec.
- **D. Engine adapters**
  - Ultralytics covers YOLO and RT-DETR; Torchvision covers Faster R-CNN, RetinaNet and FCOS.
  - Both emit the same events and summary schema.
  - Cluster profiles (`profiles/dgx.yaml`) hold the cluster settings instead of hard-coding them.
- **E. Equations:** (1) IoU, (2) mAP50:95 averaged over IoU 0.50:0.05:0.95, (3) mean and sample std, (4) Δctl = t_running − t_submit. Define every symbol.
- **Faster R-CNN stability finding** (good engineering content):
  - The detector was built with `weights=None` and the pretrained weights loaded afterwards. That left BatchNorm trainable with eps=0 and all 5 backbone stages trainable.
  - The loss went non-finite in epoch 1; the gradient norm reached about 5×10⁴ by iteration 3.
  - Fix: FrozenBatchNorm2d, with only layer2–4 trainable (torchvision's own pretrained default).
  - After the fix, the maximum gradient norm in epoch 1 was about 18.
  - A regression test now covers this setup.

## V. Experimental Setup (400–600 words + Table III)
- **Dataset:** Ultralytics African Wildlife [ultralytics2024wildlife].
  - 4 classes (buffalo, elephant, rhino, zebra)
  - 1,052 train / 225 val / 227 test images
- **Platform:** H200, MIG 2g.35gb, NGC PyTorch 24.10 (Python 3.10, torch 2.5.0a0), Ultralytics 8.4.173.
- **Training settings:**
  - Shared: 30 epochs, image size 640.
  - Batch: 16 for YOLO, 8 for RT-DETR, 4 for Faster R-CNN, chosen to fit 35 GB.
  - Faster R-CNN: SGD, lr 0.005, momentum 0.9, wd 5e-4.
  - Ultralytics: optimiser defaults. Copy the exact optimiser and lr from `studies/10/runs/<id>/ultralytics/*/args.yaml` into Table III.
- **Baselines and ablation:**
  - YOLOv8n (previous generation), Faster R-CNN (two-stage).
  - Ablation: YOLO11n from scratch (`yolo11n.yaml`).
- **Metrics:**
  - mAP50: lenient localisation; mAP50:95: strict, COCO standard
  - training time: cost
  - Δctl: system cost
- **Runs:** 15 (5 configurations × 3 seeds).

## VI. Results and Analysis (800–1,000 words, in RQ order)
For every table and figure: what it shows → the key number → why.
- **RQ1 (Table II)**
  - RT-DETR-L is best on both metrics (0.961 / 0.842), with 12.7× the parameters of YOLO11n and about 6.6× its training time.
  - YOLO11n vs YOLOv8n: +0.012 mAP50:95, which is about 2 combined std (√(0.005²+0.003²) ≈ 0.006); on mAP50 the difference (+0.004) is within noise. Make the claim only for mAP50:95.
  - Faster R-CNN is the weakest and slowest after 30 epochs. It likely needs a longer schedule; say "under a 30-epoch budget".
  - The trade-off between accuracy and cost is your main framing.
- **Fig. 3 curves**
  - YOLO converges within about 10 epochs; RT-DETR keeps improving.
  - The scratch curve rises slowly and has a wide band across seeds.
  - Check `curves.csv` for the epoch numbers you quote.
- **RQ2 ablation (Table IV)**
  - −0.285 mAP50:95 without pretraining.
  - Variance across seeds is about 5–8× higher, so pretraining is the dominant factor on a dataset of about 1k images.
- **RQ2 overhead**
  - 5.3±0.3 s per run, against 1.7–15 min of training: about 5% for the fastest model (YOLOv8n, ~103 s), under 1% for RT-DETR and Faster R-CNN.
  - The figure is dominated by the poll interval.
- **Reliability**
  - All 15 runs completed to 30 epochs once the issues were fixed.
  - Mention the honest operational issues:
    - the shared disk filled up (ENOSPC) because of other tenants
    - a foreign pod took the slice, and submit failures marked queued runs failed (a design bug: runs should wait)
    - the Faster R-CNN divergence

## VII. Discussion (300–500 words)
- **Interpretation:**
  - Pick YOLO11n when compute is limited; pick RT-DETR when accuracy matters.
  - Seed replication changes conclusions: the mAP50 gap between YOLO11n and YOLOv8n is within noise.
- **Threats to validity**
  - one dataset
  - validation-split best epoch, the same split used to choose the epoch; test-split evaluation is future work
  - different evaluators: TorchMetrics vs the Ultralytics evaluator
  - no GFLOPs reported for Faster R-CNN
  - only 3 seeds
  - a single slice type
- **Limitations of the system:**
  - quota exhaustion fails runs instead of waiting
  - one GPU pod means runs execute serially

## VIII. Conclusion (200–300 words)
- One sentence per RQ, with the number.
- Future work:
  - wait-on-quota scheduling
  - test-split and multi-dataset evaluation
  - HPO integration (Optuna)
  - multi-slice parallelism

## Back matter
- Code availability: `https://github.com/SpideyPotter/automl`. It must be pushed before you submit.
- AI-use declaration: state truthfully what AI tools were used for. Based on this session: coding and debugging, running the experiments, figure and table generation scripts, reference verification, the LaTeX skeleton and these notes.
- Author contributions: one line per member.
