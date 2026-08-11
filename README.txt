================================================================================
ARTIFACT EVALUATION README
================================================================================

TARGET CATEGORY: Code

TARGET BADGE: Available

================================================================================
INFO
================================================================================

Title      : FAME: Failure-Aware Mixture-of-Experts for Message-Level Log
             Anomaly Detection
Venue      : ISSRE 2026 — International Symposium on Software Reliability
             Engineering
Submission : 215

Authors:
  Huanchi Wang, Zihang Huang, Yifang Tian, Kristina Dzeparoska,
  Hans-Arno Jacobsen, and Alberto Leon-Garcia

  Department of Electrical and Computer Engineering
  University of Toronto, Toronto, ON, Canada

  {huanchi.wang, zihang.huang, yifang.tian, kristina.dzeparoska}@mail.utoronto.ca
  jacobsen@eecg.toronto.edu, alberto.leongarcia@utoronto.ca

Artifact DOI : 10.5281/zenodo.21893492
Artifact URL : https://zenodo.org/records/21893492
Source Code  : https://github.com/HuanchiW95/FAME-Failure-Aware-Mixture-of-Experts

================================================================================
EXPECTED BEHAVIOUR
================================================================================

FAME is a six-step pipeline for detecting anomalies in system logs under an
extreme label-budget constraint. Rather than labeling every log line, FAME
requires only K=100 labeled lines per event template — a significant reduction
in annotation cost compared to fully-supervised methods.

The pipeline operates in two high-level stages:

  OFFLINE SETUP (Steps 1–5, run once):
    1. Parse raw logs into event templates using Drain3.
    2. Sample K labeled lines per template; compute binary anomaly signals.
    3. Use an LLM to partition templates into failure domains; validate the
       grouping with deterministic feasibility certification.
    4. Train a two-stage router (DistilBERT binary gate + multiclass selector).
    5. Train per-domain expert classifiers (BERT) using a two-phase approach:
       Phase 1 — domain-adaptive masked language modelling on normal logs;
       Phase 2 — supervised binary classification with Focal Loss.
    6. Calibrate per-expert decision thresholds on a held-out validation set.

  ONLINE INFERENCE (Step 6, repeatable):
    Each incoming log line is routed through the gate → selector → expert
    without any further LLM involvement. The pipeline outputs a binary anomaly
    decision and a continuous anomaly score per line.

Expected output after a full pipeline run:
  output/step6/results.json — containing global metrics (Precision, Recall,
  F1, AUROC, PR-AUC), per-expert metrics, and routing statistics.

================================================================================
ARTIFACT DESCRIPTION
================================================================================

The artifact is the complete source code of the FAME pipeline, organized as:

  FAME-Failure-Aware-Mixture-of-Experts/
  ├── README.txt                       <- This file
  ├── README.md                        <- Full technical documentation
  ├── LICENSE                          <- Open-source license
  ├── environment.yaml                 <- Conda environment specification
  │
  ├── configs/
  │   ├── __init__.py
  │   └── pipeline_config.py           <- All hyperparameters and file paths
  │
  ├── step1_run.py                     <- Orchestrator: Steps 1A → 1B → 1C
  ├── step1a_strip_labels.py           <- Strip labels; assign train/val/test
  ├── step1b_drain_parse.py            <- Drain3 log parsing
  ├── step1c_build_stats.py            <- K-shot sampling and binary signals
  │
  ├── step2_feasibility.py             <- LLM grouping validation
  │
  ├── step3_run.py                     <- Orchestrator: Steps 3A → 3B → 3C
  ├── step3a_preprocess.py             <- Tokenize logs for router training
  ├── step3b_train_gate.py             <- Train DistilBERT binary gate
  ├── step3c_train_selector.py         <- Train DistilBERT multiclass selector
  │
  ├── step4_run.py                     <- Orchestrator: Steps 4A → 4B → 4C
  ├── step4a_preprocess.py             <- Build per-expert training tensors
  ├── step4b_train_expert.py           <- Two-phase expert training (MLM + BCE)
  ├── step4c_score_val.py              <- Score held-out val set per expert
  │
  ├── step5_calibrate.py               <- Per-expert threshold calibration
  │
  ├── step6_run.py                     <- Orchestrator: Steps 6A → 6B
  ├── step6a_inference.py              <- Batched test-set inference
  ├── step6b_evaluate.py               <- Compute Precision/Recall/F1/AUROC
  │
  ├── llm_groups.json                  <- LLM-generated failure domain grouping
  └── final_groups.json                <- Validated grouping (used by pipeline)

NOTE ON DATASET:
  This pipeline was developed and evaluated on the BGL (Blue Gene/L) log
  dataset, available from the LogHub repository:
    https://github.com/logpai/loghub
  The dataset is not included in this artifact. Place BGL.log in the project
  root before running the pipeline. The expected path is configured in
  configs/pipeline_config.py (RAW_LOG = "./BGL.log").

NOTE ON LLM GROUPING:
  Step 2 requires querying an LLM to partition event templates into failure
  domains. The LLM response for the BGL dataset is already provided as
  llm_groups.json, so re-running Step 2 does not require a new LLM query.

================================================================================
ENVIRONMENT SETUP
================================================================================

HARDWARE REQUIREMENTS:
  - CUDA-capable GPU with at least 10 GB VRAM
    (tested with CUDA 12.2, driver 535.x on NVIDIA RTX 3080)
  - RAM: 16 GB minimum, 32 GB recommended
  - Disk: ~10 GB free (models, training data, outputs)

SOFTWARE REQUIREMENTS:
  - Linux or macOS (Linux strongly recommended for DDP training)
  - Conda (Miniconda or Anaconda)
  - Python 3.10 (managed via conda)

INSTALLATION:

  1. Install conda if not already installed:
       https://docs.conda.io/en/latest/miniconda.html

  2. Create and activate the environment:
       conda env create -f environment.yaml
       conda activate facet

     If the PyTorch installation fails due to a CUDA version mismatch,
     install PyTorch manually first:
       pip install torch==2.5.1 torchvision==0.20.1 \
           --index-url https://download.pytorch.org/whl/cu121
       pip install transformers==4.46.3 tokenizers==0.20.3 \
           huggingface_hub==0.36.2 safetensors==0.7.0 accelerate==1.13.0
       pip install drain3==0.9.11 pandas==2.3.3 numpy==2.2.6 \
           scikit-learn==1.7.2 scipy==1.15.3 tqdm==4.67.3

  3. Verify GPU availability:
       python -c "import torch; print(torch.cuda.is_available())"
     Expected output: True

KEY DEPENDENCIES:
  - Python          3.10.18
  - PyTorch         2.5.1 + CUDA 12.1
  - Transformers    4.46.3  (HuggingFace)
  - Drain3          0.9.11  (log parsing)
  - scikit-learn    1.7.2
  - pandas          2.3.3

RUNNING THE FULL PIPELINE:

  NOTE: Steps 3B, 3C, and 4B use PyTorch Distributed Data Parallel (DDP)
  and must be launched with torchrun. The orchestrator scripts (step3_run.py,
  step4_run.py) handle this automatically.

  # Step 1 — Log parsing and K-shot sampling
  python step1_run.py

  # Step 2 — Validate LLM grouping (llm_groups.json already provided)
  python step2_feasibility.py

  # Step 3 — Train router (gate + selector)
  torchrun --standalone --nproc_per_node=1 step3b_train_gate.py
  torchrun --standalone --nproc_per_node=1 step3c_train_selector.py

  # Step 4 — Train per-domain experts
  python step4a_preprocess.py
  torchrun --standalone --nproc_per_node=1 step4b_train_expert.py --class_id <ID>
  python step4c_score_val.py

  # Step 5 — Calibrate thresholds
  python step5_calibrate.py

  # Step 6 — Inference and evaluation
  python step6_run.py

  This artifact is configured for single-GPU execution. Replace
  --nproc_per_node=1 with the number of available GPUs for multi-GPU
  training. Full pipeline runtime on the complete BGL dataset:
  approximately 4–5 hours on a single NVIDIA RTX 3080.

================================================================================
