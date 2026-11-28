# AutoMl — presentation and speaker notes

Suggested length: 12–15 minutes. Slides 16 and 20 can be used as backup. Prepared from the current project repository on 26 October 2026.

## Central argument

Researchers repeat data preparation, script configuration, run supervision, and comparison for each experiment. AutoMl automates that operational loop. The implemented scope is image object detection across several model families; audio, text, automatic search, and production serving are future work.

## Opening script

“Suppose I want to compare two models on the same dataset. Before I can compare them, I need to check the dataset, configure the training code, find GPU capacity, launch the runs, monitor failures, and collect results. When I repeat this across models and settings, I repeat much of that operational work. Our project turns those steps into one managed workflow, so researchers can spend more of their attention on the experiment itself.”

## Accuracy of claims

- Do not claim training epochs become faster or that single-GPU runs execute in parallel.
- RT-DETR is implemented transformer-based detection; general text/audio Transformers training is future scope.
- No measured time savings, model-quality improvement, or novel learning algorithm is claimed.
- Implemented support, passing control-plane tests, and successful real GPU training are separate evidence.
- URL-based dataset caching is implemented; immutable content versioning is future scope.
- Use a common evaluator for controlled cross-engine benchmark comparisons.

## Verification

On 26 October 2026, the focused dataset-adapter and model-catalog checks passed (6 tests). The full suite and a broader follow-up stalled and were interrupted; no complete-suite pass is claimed. No real GPU training or external deployment was run for the presentation. The generated PowerPoint was reopened and checked for 20 slides, speaker notes on every slide, valid archive structure, and shapes within slide bounds. The slide overview was visually inspected. The PDF is a rendered copy; the PowerPoint contains editable text and shapes.

## Slide-by-slide speaker notes

### 01. AutoMl

Opening: Researchers want to test ideas, but repeatedly spend attention preparing data, changing scripts, waiting for a GPU, checking runs, and collecting results. AutoMl automates that operational loop. The implemented foundation is image object detection. The longer-term vision is to extend the same workflow to additional tasks and modalities. Suggested presentation time: 12–15 minutes, with references and evaluation as backup.

### 02. Every new experiment repeats the same work

Walk through a typical experiment. A researcher starts with a question, such as whether another detector improves results on a dataset. Much of the repeated work is around the training call. These are qualitative pain points motivating the project; we have not measured a percentage of researcher time wasted. Training itself is productive computation, while repeated setup and intervention are the opportunities for automation.

Background: Sculley et al., Hidden Technical Debt in Machine Learning Systems, NeurIPS 2015.

### 03. Waiting has more than one cause

Automation does not guarantee faster epochs or eliminate waiting on a shared GPU. It can let experiments run without repeated manual launches, catch selected errors earlier, and make queue state visible. On the current one-GPU configuration, experiments run sequentially, so total training time still accumulates across runs. Avoid claiming a measured speedup until we run a controlled comparison.

### 04. From manual scripts to an MLOps workflow

Use MLOps as the umbrella term for the development-operations direction. The project automates parts of the experimental training lifecycle: validation, scheduling, execution, artifact collection, and analysis. Full production MLOps also includes model serving, deployment controls, and monitoring of deployed model quality. Those are future work here. The name AutoMl is the project name; the current system runs user-selected experiments rather than performing automatic architecture or hyperparameter search.

Background: Google Cloud, MLOps: Continuous delivery and automation pipelines in machine learning.

### 05. Dataset source, format, and modality are different

This distinction explains why generalizing the project is difficult. A source is where data comes from. A format is how samples and labels are represented. A modality is the kind of signal; a task describes the prediction problem. YOLO, COCO detection, and VOC detection are implemented format adapters, all within image object detection. Adding a Hugging Face download connector does not by itself add text or audio training.

### 06. One workflow, different data requirements

Explain the extension requirements without implying these modalities are already implemented. Text classification, language generation, audio classification, and speech recognition have different inputs and metrics. WER applies to speech recognition, while audio classification could use accuracy or F1. A future task contract must select preprocessing, model compatibility, and metrics together. The Hugging Face audio guide demonstrates matching audio sampling rate to the model.

Source: Hugging Face Transformers documentation, Audio classification.

### 07. Different model families need different training adapters

All five listed detection families have code support. RT-DETR is already a transformer-based image detector; this is distinct from claiming general Hugging Face Transformers or language-model training. The catalog checks model-engine compatibility and supported options before queueing. Torchvision uses a separate adapter with class-head initialization and background-label handling. Evaluation implementations differ across engines; close benchmark comparisons need a common evaluator.

Model background: Ultralytics RT-DETR documentation. Project evidence: automl/training/catalog.py and adapters.

### 08. Dataset link in. Tracked experiments out.

A study is the workspace for one dataset. An experiment is one model configuration trained against that dataset. Multiple experiments reuse the prepared data and appear in one leaderboard. The system already exposes this flow through a browser and an API. Users still choose the dataset, models, and experiment settings.

### 09. Separate orchestration from GPU execution

Trace one request. FastAPI stores the study and experiment in SQLite. Dataset preparation runs on the host. The scheduler selects eligible queued runs and calls a backend. Local development uses a subprocess, while the DGX profile uses a long-lived GPU pod. A shared run directory is the interface between orchestration and training. The API reads persisted output and streams updates to the browser through server-sent events. This diagram is simplified; it groups the dataset and training adapters into their corresponding layers.

### 10. Validate first, then queue and execute

Explain the lifecycle rather than API endpoints. Registration downloads and prepares data, including COCO or VOC conversion when supported. Experiments are checked for engine compatibility and supported configuration; weights are prepared on the control plane. A queued experiment can launch when its dataset is ready and execution capacity exists. Runtime failures can still occur, including memory exhaustion. Missing validation images require an explicit user-selected repair action; the system does not silently invent an evaluation split.

### 11. Design decisions follow the shared-GPU constraint

The DGX setup uses a long-lived pod instead of a fresh Kubernetes Job for every experiment. That reduces repeated setup, but the pod holds its GPU slice while it exists; optional idle shutdown releases it after the queue drains and the idle interval passes. Run artifacts live on shared storage rather than only in pod logs. Profiles carry cluster-specific settings. The local stub follows the same artifact contract so control-plane development does not need a GPU. These are design reasons, not measured overhead reductions.

### 12. Make waiting and failure understandable

The scheduler tracks queued, submitted, running, and terminal states, and reconciles interrupted work after restart. Known failures include out-of-memory conditions and invalid model weights. A filesystem lock prevents duplicate scheduler ownership in the current single-control-plane design; it is not distributed leader election. Monitoring exposes database state, scheduler errors, and capacity. GPU utilization needs a separate exporter. Hung live trainers still require cancellation; automatic training heartbeat and checkpoint resume are future work.

### 13. Turn experiment output into usable evidence

The study report computes findings from recorded metrics, including convergence cautions and suggested experiments. An optional language-model assistant can call allow-listed tools to discuss the results, but its prose is not mechanically verified. Treat recorded metrics and the deterministic report as the evidence. Cost metrics such as GFLOPs are available only where reported and are not measured deployment latency. The dataset hash currently used is a URL cache key, not a content fingerprint, so do not claim immutable dataset versioning.

### 14. The core training workflow is implemented

This is an implementation-status slide, not a claim that every path has been benchmarked on the cluster. README documentation reports HTTP, Roboflow, and Hugging Face end-to-end checks, while Google Drive is implemented but untested. Training tests include opt-in real GPU checks. The current environment test outcome is recorded in the companion guide once the test run finishes. No new live GPU training or deployment is performed for this presentation.

### 15. Show one complete research workflow

This slide is a demo plan, not a fabricated result. Preload a small valid dataset and keep at least one finished run available. Do not ask the audience to wait for a full training run. Show the same prepared dataset being reused by two model families, then inspect an existing run and checkpoint. If using the local stub, explicitly say it demonstrates orchestration with simulated training output, not real model learning. Real metric comparisons should use completed GPU runs.

### 16. Measure the time and reliability benefits

Use this as a backup slide if time is short. Run the same fixed experiment list manually and through the system, recording active human time separately from wall-clock and GPU time. Evaluate selected invalid inputs and restart scenarios with identical conditions. Repeat trials where practical and report variation. For cross-engine accuracy comparisons, use consistent data splits and a common evaluator; equal epochs alone do not establish equal compute. Measure deployment latency on the target device rather than inferring it from GFLOPs.

### 17. Current boundaries define the next engineering work

Be direct about what remains. More capacity can be configured when hardware exists, but distributed training, scheduling policy, and multi-user control require additional engineering. The current filesystem lock does not support replicated control-plane ownership. A language assistant is an analysis interface, not an autonomous experiment agent. The artifact URL cache key does not guarantee dataset content identity; stronger versioning is a suitable future improvement.

### 18. Extend through explicit task and execution contracts

This is a proposed sequence, not an existing implementation or a committed schedule. First strengthen experimental evidence and reliability. Then introduce task-specific contracts for preprocessing, compatible models, training, and evaluation before adding text or audio adapters. Multi-modal support here means supporting multiple data modalities through separate task pipelines; joint image-text-audio models would be an additional extension. Production serving, registry integration, and drift-triggered retraining expand the lifecycle beyond the current training scope.

### 19. Automate the experiment loop

Close by returning to the original pain point. The contribution is a reusable operational layer around model training: supported datasets are prepared, user-selected experiments are queued, execution is tracked, and results are collected in one place. The current foundation demonstrates this for image object detection across multiple model families. Thank the audience and invite discussion of the architecture, implementation progress, or next task pipeline.

### 20. Sources and implementation evidence

All external entries on this slide are clickable in PowerPoint. Source URLs are also included in the companion Markdown guide. The technical-debt paper supports the claim that substantial engineering surrounds model code. Google Cloud supplies the MLOps lifecycle framing. Ultralytics documents the RT-DETR family. Hugging Face demonstrates audio-specific preprocessing. None establishes a measured productivity improvement for this project.

## External references

- [Sculley et al. / NeurIPS 2015: Hidden Technical Debt in Machine Learning Systems](https://research.google/pubs/hidden-technical-debt-in-machine-learning-systems/)
- [Google Cloud / Architecture Center: MLOps: Continuous delivery and automation pipelines in machine learning](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)
- [Ultralytics / Model documentation: RT-DETR: transformer-based object detection](https://docs.ultralytics.com/models/rtdetr/)
- [Hugging Face / Transformers documentation: Audio classification: preprocessing and sampling-rate requirements](https://huggingface.co/docs/transformers/main/tasks/audio_classification)
