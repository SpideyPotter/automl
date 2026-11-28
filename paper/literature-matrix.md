# Literature matrix (reading notes for Section II)

Every entry below is in `references.bib`. The citation metadata was checked on
2026-11-24 against the publisher's DOI record, or against OpenAlex and the
source web page where there is no DOI. The short notes are **pointers for your
reading, not text for the paper**. Read each paper, check each note against it,
and write Section II and Table I in your own words (AI-content cap: 10%).

Aim for 10–15 papers in Related Work and 6–10 rows in Table I. Rows marked ★
are good candidates for the table.

## A. AutoML and hyperparameter optimisation
| Key | Venue | Problem | Approach | Gap with respect to AutoMl |
|---|---|---|---|---|
| ★ `feurer2015autosklearn` | NeurIPS 2015 | Choosing models and hyperparameters for tabular data automatically | Bayesian optimisation, meta-learning warm start, ensembles (auto-sklearn) | Tabular data only, runs on its own machine, no GPU cluster or detection workloads |
| `hutter2019automl` | Springer book 2019 | Overview of the AutoML field | HPO, meta-learning, NAS; describes the main systems | Background reading for the definitions |
| ★ `he2021automl` | Knowl.-Based Syst. 2021 | Survey of the AutoML pipeline | Data preparation, feature engineering, model generation, evaluation | Mostly about search; says little about operating on shared hardware |
| `jin2019autokeras` | KDD 2019 | Efficient neural architecture search | Bayesian optimisation with network morphism | Searches architectures, not a comparison across detector families |
| ★ `akiba2019optuna` | KDD 2019 | Hyperparameter optimisation framework | Search spaces defined in code, pruning | A library: the user still writes the training loop, data handling and cluster glue |
| `golovin2017vizier` | KDD 2017 | Black-box optimisation as a service | Service API, early stopping, transfer learning | Internal to Google; tuning only, not execution on a cluster |
| `li2018hyperband` | JMLR 2018 | Spending resources efficiently in HPO | Bandit-based successive halving | A possible future search strategy (future work) |
| ★ `liaw2018tune` | arXiv 2018 | Distributed model selection | Ray-based scheduling of trials | Needs a Ray cluster; no handling of dataset formats or MIG quotas |

## B. MLOps, experiment tracking and ML technical debt
| Key | Venue | Problem | Approach | Gap |
|---|---|---|---|---|
| ★ `sculley2015hidden` | NeurIPS 2015 | Hidden maintenance cost in ML systems | Catalogue of debt types: glue code, pipeline jungles, configuration debt | Motivation: AutoMl targets glue code and configuration |
| ★ `kreuzberger2023mlops` | IEEE Access 2023 | Defining MLOps | Literature review plus interviews; principles, components, roles, architecture | Production-oriented; heavy stacks for one researcher with one slice |
| `amershi2019se4ml` | ICSE-SEIP 2019 | How ML changes software engineering | Case study at Microsoft; nine-stage workflow | Motivation for the experimentation workflow |
| ★ `chen2020mlflow` | DEEM@SIGMOD 2020 | ML lifecycle management | MLflow tracking, projects, models, registry | Tracks runs but does not schedule them on a quota'd GPU or validate datasets |
| `vartak2016modeldb` | HILDA@SIGMOD 2016 | Model management | Store and query models and their metadata | Tracking only, no execution |

## C. GPU clusters, scheduling and Kubernetes
| Key | Venue | Problem | Approach | Gap |
|---|---|---|---|---|
| `verma2015borg` | EuroSys 2015 | Cluster management at scale | Borg: admission, packing, quotas | Origin of Kubernetes concepts (background) |
| `burns2016borg` | CACM 2016 | Lessons from Borg, Omega and Kubernetes | Container-centric API design | Background for pods and resource quotas |
| ★ `gu2019tiresias` | NSDI 2019 | Scheduling deep-learning jobs on GPU clusters | Scheduling without knowing job durations (2D-LAS) | Operator-level scheduler; a student cannot deploy it in a restricted namespace |
| ★ `jeon2019philly` | USENIX ATC 2019 | Characterising multi-tenant GPU clusters | Trace analysis of Microsoft Philly | Evidence for queueing and failure problems that AutoMl handles at the user level |
| ★ `li2022miso` | SoCC 2022 | Using MIG partitions efficiently | Predict the best MIG slice using MPS | MIG background; AutoMl works inside a fixed slice |
| `nvidia2024mig` | NVIDIA docs | MIG partitioning | Official guide | Defines 2g.35gb and related profiles (Background section) |

## D. Object-detection models (the workloads)
| Key | Venue | Use in the paper |
|---|---|---|
| `redmon2016yolo` | CVPR 2016 | One-stage detection; YOLO lineage |
| `jocher2023ultralytics` | Software | YOLOv8, YOLO11 and the RT-DETR implementation used in the experiments |
| `ren2015fasterrcnn` | TPAMI 2017 | Two-stage baseline |
| `lin2017fpn` | CVPR 2017 | The FPN in Faster R-CNN R50-FPN |
| `carion2020detr` | ECCV 2020 | Transformer detection (background for RT-DETR) |
| `zhao2024rtdetr` | CVPR 2024 | RT-DETR-L model family |
| `lin2014coco` | ECCV 2014 | COCO pretraining and the mAP50:95 definition |
| `ultralytics2024wildlife` | Dataset docs | African Wildlife: 1,504 images, 4 classes |

## E. Reproducibility and variance
| Key | Venue | Use in the paper |
|---|---|---|
| ★ `bouthillier2021variance` | MLSys 2021 | Why seeds and other sources of variance must be reported: justifies 3 seeds and mean ± std |
| `pineau2021reproducibility` | JMLR 2021 | Reproducibility checklist: justifies the provenance panel and parameter table |

## F. LLM agents for ML experimentation
| Key | Venue | Problem | Gap |
|---|---|---|---|
| ★ `huang2024mlagentbench` | ICML 2024 | Benchmark for agents doing ML experiments | Agents act freely; AutoMl's planner only proposes, and a human approves |
| `zhang2023automlgpt` | arXiv 2023 | GPT-driven AutoML pipeline | Preprint; no execution grounded in a cluster |
| `yao2023react` | ICLR 2023 | Interleaving reasoning and tool calls | The tool-calling pattern behind the grounded assistant |

## Gap to argue (in your words)
No tool in groups A–C takes a researcher from a **dataset link** to a
**seed-replicated, multi-family detector comparison** while staying within a
**restricted namespace with a single MIG slice**. That setting has no admin
rights and allows no CPU-only pods. Tracking tools (B) record runs but do not
run them. HPO tools (A) assume someone else has solved the data and compute
plumbing. Cluster schedulers (C) need operator-level control.

## Note for the threats-to-validity paragraph
Reference [`he2021automl`] and the others describe *search*. AutoMl runs
user-chosen configurations. Don't describe it as performing search (the
project's presentation guide makes the same point).
