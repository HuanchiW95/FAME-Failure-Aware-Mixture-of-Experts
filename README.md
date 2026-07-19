# FAME: Failure-Aware Mixture-of-Experts for Message-Level Log Anomaly Detection

> **Accepted at ISSRE 2026** — International Symposium on Software Reliability Engineering

## Overview

This repository contains the official implementation of **FAME**. FAME detects anomalies in system logs under an extreme label-budget constraint: instead of labeling every log line (tens of thousands of labels), it requires only **K labeled lines per event template** (default K=100), achieving a significant reduction in annotation cost while maintaining strong detection performance.

FAME operates in two stages. An **offline setup** stage, executed once, builds the entire detection pipeline: it parses raw logs into event templates, samples K-shot labels, partitions templates into failure domains, trains a lightweight router and per-domain experts, and calibrates decision thresholds. An **online inference** stage then routes each incoming log line through the trained pipeline with no further LLM involvement.

### Key Design Decisions

- **K-Shot Sampling (Step 1C):** For each event template (EventId), only the K most-recent labeled lines from the offline region are sampled. Binary signals (`HasNormalSignal`, `HasAnomalySignal`) and at most one representative normal and anomalous line per EventId are the only inputs to the LLM. The K-shot sample is split chronologically 80/20 per EventId: the earlier 80% is used for Phase 2 training; the most-recent 20% is reserved for threshold calibration and is never used for model fitting.
- **LLM-Guided Failure-Domain Partitioning (Step 2):** An LLM proposes a partition of EventIds into failure domains (each named by underlying failure mechanism) plus a mandatory `UNIVERSAL_NORMAL` group. The proposal is then subject to deterministic feasibility certification before use.
- **Partition Certification (Step 2):** Each proposed group is certified: groups where all EventIds have `HasAnomalySignal=0` are dissolved into `UNIVERSAL_NORMAL`; groups where all EventIds have `HasAnomalySignal=1` and `HasNormalSignal=0` become pure-anomaly experts (no model trained; routing is the detector); all other groups become mixed experts. Pure-anomaly groups that are not sufficiently distinct from `UNIVERSAL_NORMAL` under TF-IDF cosine similarity are also dissolved.
- **Two-Stage Router:** A DistilBERT gate (binary: belongs to an expert domain?) followed by a DistilBERT selector (multiclass: which expert?) routes each log line at inference time.
- **Two-Phase Expert Training:** Each mixed expert (including `UNIVERSAL_NORMAL`) undergoes Phase 1 domain-adaptive MLM pre-training on a shared normal-only corpus, followed by Phase 2 supervised fine-tuning with Focal Loss. Pure-anomaly experts require no model.
- **`UNIVERSAL_NORMAL` as Fallback Detector:** Lines routed by the gate to `UNIVERSAL_NORMAL` are scored by a fused model combining the expert score and gate logit, providing a catch-all for anomalies missed by the gate.

## Repository Structure

```
├── configs/
│   ├── __init__.py
│   └── pipeline_config.py        # All hyperparameters, paths, and seeds
│
├── step1_run.py                  # Orchestrator: runs Step 1A → 1B → 1C
├── step1a_strip_labels.py        # Strip labels from raw log, assign train/val/test split
├── step1b_drain_parse.py         # Drain3 log parsing → log_parsed.csv (EventId, Content, Message)
├── step1c_build_stats.py         # K-shot sampling, binary signals, normal pool
│
├── step2_feasibility.py          # Feasibility check + LLM prompt generation + final_groups.json validation
│
├── step3_run.py                  # Orchestrator: runs Step 3A → 3B → 3C
├── step3a_preprocess.py          # Tokenize logs for gate + selector training
├── step3b_train_gate.py          # Train DistilBERT binary gate (Focal Loss, DDP)
├── step3c_train_selector.py      # Train DistilBERT multiclass selector (CrossEntropy, DDP)
│
├── step4_run.py                  # Orchestrator: runs Step 4A → 4B (per expert) → 4C
├── step4a_preprocess.py          # Build Phase 1 (MLM) and Phase 2 (BCE) training tensors per expert
├── step4b_train_expert.py        # Two-phase expert training: Phase 1 MLM + Phase 2 Focal Loss (DDP)
├── step4c_score_val.py           # Score held-out K-shot val set per expert → val_scores.npy
│
├── step5_calibrate.py            # Per-expert threshold calibration → calibration/thresholds.json
│
├── step6_run.py                  # Orchestrator: runs Step 6A → 6B
├── step6a_inference.py           # Batched test-set inference: gate → selector → expert
├── step6b_evaluate.py            # Compute and report Precision / Recall / F1 / AUROC
│
├── llm_groups.json               # LLM output (manually saved after Step 2)
├── final_groups.json             # Validated grouping used by all downstream steps
│
└── output/                       # Generated at runtime
    ├── log_labels.csv            # Full ground-truth labels (test evaluation only)
    ├── log_parsed.csv            # Drain3 output with EventId, Content columns
    ├── sampled_labels.csv        # K-shot labeled lines (training source)
    ├── sampled_labels_train.csv  # 80% K-shot split → Phase 2 training
    ├── sampled_labels_val.csv    # 20% K-shot split → calibration (held-out)
    ├── event_stats.csv           # Binary signals per EventId → sent to LLM
    └── step6/
        ├── scores.pt             # Inference scores
        └── results.json          # Final evaluation metrics
```

## Requirements

### Python & CUDA

- Python 3.8+
- PyTorch 2.0+ with CUDA
- At least 1 CUDA GPU (training uses DDP; single-GPU mode is supported)

### Python Packages

```bash
pip install torch transformers datasets drain3 scikit-learn pandas numpy
```

> **Note:** `drain3` is auto-installed by `step1b_drain_parse.py` if not found.

## Dataset Setup

This pipeline was developed and evaluated on the **BGL (Blue Gene/L) log dataset**.

1. Download `BGL.log` from the [LogHub repository](https://github.com/logpai/loghub).
2. Place `BGL.log` in the main directory (same folder as the pipeline scripts).

The expected path is configured in `configs/pipeline_config.py`:
```python
RAW_LOG = "./BGL.log"
```

**Data split (chronological, fixed):**
| Split | Lines | Purpose |
|-------|-------|---------|
| Train+Val| 0–85% | Drain parsing, K-shot sampling, model training with 20% held-out per EventID as Val |
| Test  | 85–100% | Evaluation only — never seen during training |

> The full ground-truth labels (`log_labels.csv`) are used **only for test-set evaluation**. Training uses only `sampled_labels_train.csv` (80% of the K-shot budget) and `sampled_labels_val.csv` (20% held-out, for calibration).

## Pipeline Steps

The pipeline is divided into 6 main steps. Steps 1, 3, 4, and 6 have orchestrator scripts that run their sub-steps automatically.

---

### Step 1 — Log Parsing & K-Shot Sampling

```bash
python step1_run.py
```

This runs three sub-steps in sequence:

| Sub-step | Script | Output |
|----------|--------|--------|
| 1A | `step1a_strip_labels.py` | `output/log_labels.csv`, `output/split_meta.json`, `output/stripped_lines.json` |
| 1B | `step1b_drain_parse.py` | `output/log_parsed.csv`, `output/drain_state.pkl` |
| 1C | `step1c_build_stats.py` | `output/sampled_labels*.csv`, `output/event_stats.csv`, `output/normal_line_ids.json` |

**What happens:**
- **1A:** Reads `BGL.log`, strips the label column (first token), assigns each line to train/val/test, and saves full ground-truth labels.
- **1B:** Runs Drain3 on train+val lines to produce event templates and EventIds. Outputs `log_parsed.csv` with `LineId`, `EventId`, `EventTemplate`, and `Content` columns.
- **1C:** For each anomalous EventId, takes the K most-recent lines from train+val (chronological last-K). Computes binary signals (`HasNormalSignal`, `HasAnomalySignal`) from the sample. Splits the K-shot sample 80/20 per EventId into train and val CSVs.

---

### Step 2 — Feasibility Check & LLM Grouping

```bash
python step2_feasibility.py
```

**What happens:**
- Reads `output/event_stats.csv` and prints a structured LLM prompt.
- Send `output/event_stats.csv` to your LLM with the printed prompt.
- Save the LLM JSON response as `llm_groups.json` in the project root.
- Re-run `step2_feasibility.py` — it detects `llm_groups.json`, validates it, auto-repairs any issues (e.g., groups with no anomaly signal are dissolved to `UNIVERSAL_NORMAL`), and writes `final_groups.json`.

**Output:** `final_groups.json` — the class grouping used by all downstream steps.

> `llm_groups.json` is already provided in this repository for the BGL dataset. Re-running Step 2 after it exists will directly produce `final_groups.json` without needing to query the LLM again.

---

### Step 3 — Router Training (Gate + Selector)

```bash
python step3_run.py
```

| Sub-step | Script | Output |
|----------|--------|--------|
| 3A | `step3a_preprocess.py` | `training_data/router_gate_*.pt`, `training_data/router_selector_*.pt` |
| 3B | `step3b_train_gate.py` | `models/router_gate/pytorch_model.bin` |
| 3C | `step3c_train_selector.py` | `models/router_selector/pytorch_model.bin` |

**What happens:**
- **3A:** Tokenizes all train+val logs (using `Content`) and assigns gate labels (0=UNIVERSAL_NORMAL, 1=NEEDS_SPECIALIST) and selector labels (which specialist class). Caps gate negatives at 3× positives and overall at 200K samples.
- **3B:** Trains a DistilBERT binary gate with Focal Loss (γ=2, α=0.75) using DDP. Early stops when val recall ≥ 0.95.
- **3C:** Trains a DistilBERT multiclass selector with weighted CrossEntropy using DDP. Early stops when val accuracy ≥ 0.80.

---

### Step 4 — Expert Training

```bash
python step4_run.py
```

| Sub-step | Script | Output |
|----------|--------|--------|
| 4A | `step4a_preprocess.py` | `training_data/expert_{id}_*.pt` per class |
| 4B | `step4b_train_expert.py --class_id N` | `models/expert_{id}/` per class |
| 4C | `step4c_score_val.py` | `models/expert_{id}/val_scores.npy` per class |

**What happens:**
- **4A:** Builds per-expert Phase 1 (MLM) and Phase 2 (BCE) training tensors. UNIVERSAL_NORMAL uses its own pure-normal pool for Phase 1. Specialists borrow UNIVERSAL_NORMAL's pure-normal pool for Phase 1 (avoids learning from anomaly-dominated unlabeled data). Phase 2 anomaly examples come from the K-shot train split; normal examples from the UNIVERSAL_NORMAL pool.
- **4B:** Two-phase training per expert:
  - **Phase 1 (MLM):** Self-supervised masked language modelling on normal logs. Adapts BERT to the log domain.
  - **Phase 2 (BCE):** Supervised binary classification (anomaly vs. normal) using Focal Loss (γ=2, α=0.75). For small K-shot datasets, uses fixed-step training (500 steps) with AUROC-based early stopping.
- **4C:** Scores the held-out K-shot val set (20% split) per expert using the trained Phase 2 model.

---

### Step 5 — Threshold Calibration

```bash
python step5_calibrate.py
```

**Output:** `calibration/thresholds.json`

**What happens:**
- For each mixed specialist expert: sweeps 1,000 score percentiles and selects the threshold τ that maximises a composite score (0.5×Recall + 0.2×Precision + 0.3×F1) subject to a hard recall floor of 0.90. If the floor cannot be met, the lowest threshold (maximum recall) is used as fallback.
- For `UNIVERSAL_NORMAL`: the expert BCE score is fused with the gate logit via a logit-domain weighted sum (`fused = sigmoid(logit(bce) + w × logit(gate_prob))`). Both the fusion weight `w` and the threshold are selected by grid search over candidate (w, τ) pairs, maximising the same composite score subject to recall ≥ 0.75. Falls back to the 99th percentile of normal BCE scores if gate fusion finds no valid threshold.

---

### Step 6 — Inference & Evaluation

```bash
python step6_run.py
```

Optional flags:
```bash
python step6_run.py --skip_infer   # Skip inference if scores.pt already exists
python step6_run.py --skip_eval    # Skip evaluation if results.json already exists
```

| Sub-step | Script | Output |
|----------|--------|--------|
| 6A | `step6a_inference.py` | `output/step6/scores.pt` |
| 6B | `step6b_evaluate.py` | `output/step6/results.json` |

**What happens:**
- **6A:** For each test log, routes through the trained pipeline:
  1. **Gate:** If gate score < 0.5 → routed to `UNIVERSAL_NORMAL`; the fused score `s̃_u` is compared against the calibrated threshold τ_u to produce the binary decision.
  2. **Selector:** If gate score ≥ 0.5 → selector assigns the line to expert domain c*.
  3. **Expert decision:** For pure-anomaly experts (ρ=1), the line is flagged immediately. For mixed experts (ρ=0), the expert score s_c*(x) is compared against its calibrated threshold τ_c*. When the expert path is taken, the routing label ĉ=c* is emitted alongside the binary decision.
- **6B:** Computes global Precision, Recall, F1, AUROC, PR-AUC and per-expert breakdowns.

## Configuration

All hyperparameters and file paths are centrally managed in `configs/pipeline_config.py`. Key settings are listed below.

### Data & Split

| Parameter | Default | Description |
|-----------|---------|-------------|
| `RAW_LOG` | `./BGL.log` | Path to the raw log file |
| `TRAIN_RATIO` | `0.70` | Fraction of lines used for training |
| `VAL_RATIO` | `0.85` | Cumulative fraction for train+val (test = remainder) |
| `K_SHOT_PER_EVENTID` | `100` | Max labeled lines sampled per event template |
| `K_SHOT_TRAIN_FRAC` | `0.80` | Fraction of K-shot sample used for Phase 2 training |

### Drain3 Parsing

| Parameter | Default | Description |
|-----------|---------|-------------|
| `DRAIN_SIM_TH` | `0.50` | Drain similarity threshold for template merging |
| `DRAIN_DEPTH` | `4` | Drain parse tree depth |

### Model & Tokenisation

| Parameter | Default | Description |
|-----------|---------|-------------|
| `BERT_PATH` | `bert-base-uncased` | BERT model for expert classifiers (Phase 1 + Phase 2) |
| `DISTILBERT_PATH` | `distilbert-base-uncased` | DistilBERT model for gate and selector |
| `MAX_SEQ_LEN` | `128` | Maximum tokenised sequence length |

### Training — Phase 1 (MLM)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `P1_EPOCHS` | `10` | Maximum MLM training epochs |
| `P1_LR` | `2e-5` | Learning rate |
| `P1_BATCH_SIZE` | `32` | Batch size per GPU |
| `P1_PATIENCE` | `3` | Early stopping patience (val loss) |
| `MASK_PROB` | `0.15` | Token masking probability for MLM |

### Training — Phase 2 (BCE / Focal Loss)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `P2_EPOCHS` | `5` | Maximum BCE training epochs |
| `P2_LR` | `1e-5` | Learning rate |
| `P2_BATCH_SIZE` | `16` | Batch size per GPU |
| `P2_PATIENCE` | `3` | Early stopping patience (AUROC) |
| `P2_FREEZE_LAYERS` | `10` | Number of BERT encoder layers frozen during Phase 2 |

### Training — Router (Gate + Selector)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ROUTER_EPOCHS` | `5` | Maximum router training epochs |
| `ROUTER_LR` | `3e-5` | Learning rate |
| `ROUTER_BATCH_SIZE` | `32` | Batch size per GPU |
| `GATE_RECALL_TARGET` | `0.95` | Early stop gate when val recall ≥ this |
| `SELECTOR_ACC_TARGET` | `0.80` | Early stop selector when val accuracy ≥ this |

### Calibration & Inference

| Parameter | Default | Description |
|-----------|---------|-------------|
| `TAU_GATE_LOW` | `0.50` | Gate threshold below which logs go to UNIVERSAL_NORMAL |
| `TAU_GATE_HIGH` | `0.50` | Gate threshold above which logs go to selector |
| `CALIB_RECALL_WEIGHT` | `0.5` | Recall weight in specialist composite calibration score |
| `CALIB_PRECISION_WEIGHT` | `0.2` | Precision weight in specialist composite calibration score |
| `CALIB_F1_WEIGHT` | `0.3` | F1 weight in specialist composite calibration score |
| `CALIB_MIN_RECALL` | `0.80` | Hard recall floor for specialist calibration (from config; code uses 0.90 as local floor) |
| `CALIB_RECALL_FLOOR_UNIV` | `0.75` | Recall floor for UNIVERSAL_NORMAL gate-BCE fusion calibration |
| `CALIB_FPR_CAP_UNIV` | `0.02` | Max FPR on val normals for UNIVERSAL_NORMAL fallback strategy |

### Reproducibility

| Parameter | Default | Description |
|-----------|---------|-------------|
| `PIPELINE_SEED` | `1005` | Global random seed (set via `os.environ["PIPELINE_SEED"]`) |

The seed controls PyTorch, NumPy, and Python `random` to ensure fully reproducible results.

## Experimental Notes: TGME and Mahalanobis

> **Important:** The two techniques described in this section — Template-Guided Message Extraction (TGME) and Mahalanobis-distance scoring — are **experimental explorations that are not part of this paper submission**. They were investigated during development but were ultimately abandoned. The code for both remains in the repository as inactive, commented-out code for transparency. Neither technique is executed in the submitted pipeline.

---

### Template-Guided Message Extraction (TGME)

**What it was:** TGME was a two-stage text preprocessing approach designed to strip structured metadata (dates, timestamps, node IDs, IP addresses, hex values) from log lines before feeding them to BERT, leaving only the human-readable semantic message.

**Why it was disabled:**
This is the future test we are conducting and is not in the scope of the current submission.

TGME is disabled at every stage of the active pipeline:

- `step1b_drain_parse.py` (line 171): `drain_input = content` — Stage 1 is bypassed. The `Message` column is still written to `log_parsed.csv` but since `drain_input == content`, it is equivalent to `Content` in most cases.
- `step3a_preprocess.py`: Explicitly uses `Content` for tokenisation with the comment `# TGME DISABLED`.
- `step4a_preprocess.py`: Same — `# TGME DISABLED: always use Content column`.
- `step6a_inference.py`: `extract_message_inference()` returns raw content unchanged with the comment `# NO-TGME: return raw content unchanged. Training (step1b) also used raw content — consistent train/inference.`
- The `Message` column in `log_parsed.csv` is **never read by any downstream step**. All preprocessing and inference steps exclusively consume the `Content` column.

TGME was disabled because the `Content` column (raw log after label strip) provided sufficient signal for BERT, and maintaining train/inference consistency with raw content was simpler and more robust.

---

### Mahalanobis-Distance Scoring

**What it was:** Mahalanobis scoring was an OOD (out-of-distribution) detection approach for the UNIVERSAL_NORMAL expert. After Phase 1 MLM training, CLS embeddings from normal logs were extracted, reduced with PCA (64 components), and used to fit a mean vector and precision matrix. At inference, logs whose CLS embeddings were geometrically far from the normal manifold (high Mahalanobis distance) would be flagged as anomalies — even if the Focal Loss BCE model assigned them a low anomaly probability.

**Why it was abandoned:**
This is the future test we are conducting and is not in the scope of the current submission.
The function `extract_mahalanobis_params()` in `step4b_train_expert.py` is **never called** in `main()`. As a result, `mahal_params.npz` is never produced, and every downstream Mahalanobis path in `step4c_score_val.py` and `step6a_inference.py` is gated on `os.path.exists(mahal_path)`, which is always `False`. 

The submitted pipeline runs exclusively on **Focal Loss BCE binary classification** for all experts.

## Results

Final evaluation results are written to `output/step6/results.json` after running `python step6_run.py`. The file contains:

- **Global metrics:** Precision, Recall, F1, AUROC, PR-AUC, and the confusion matrix over the full test set.
- **Per-expert metrics:** Precision, Recall, F1, AUROC, PR-AUC, and routing counts for each expert class.
- **Routing statistics:** Three-zone breakdown (confident-normal / uncertain / confident-specialist) with anomaly counts and recall per zone.

To view results after running the full pipeline:

```bash
python step6_run.py
cat output/step6/results.json
```

To monitor training progress of any step in real-time:

```bash
tail -f logs/step3b_gate.log      # Gate training
tail -f logs/step4b_expert_1.log  # Expert 1 training
tail -f logs/step6a_inference.log # Inference
```

### Quick-Start (Full Pipeline)

> **Important — Launch commands:** Steps 3B, 3C, and 4B use **PyTorch Distributed Data Parallel (DDP)** and must be launched via `torchrun`. The orchestrator scripts (`step3_run.py`, `step4_run.py`) invoke these sub-steps automatically, but they require `torchrun` to be available and used as the Python interpreter when running the orchestrators.
>
> **For single-GPU runs**, use the provided `launch_pipeline.sh` script which correctly calls `torchrun --standalone --nproc_per_node=1` for the DDP steps. Do **not** run `step3_run.py` or `step4_run.py` with plain `python` — DDP steps will fail with `ValueError: environment variable RANK expected, but not set`.

```bash
# 1. Parse logs and build K-shot sample (plain python, no DDP)
python step1_run.py

# 2. Validate LLM grouping (llm_groups.json already provided)
python step2_feasibility.py

# 3–4. Train gate, selector, and experts (uses torchrun internally)
#      Use launch_pipeline.sh which calls torchrun for DDP steps:
bash launch_pipeline.sh

# OR run each step individually with the correct launcher:
# Step 3A (no DDP):
python step3a_preprocess.py

# Steps 3B, 3C (DDP — must use torchrun):
torchrun --standalone --nproc_per_node=<N_GPUS> step3b_train_gate.py
torchrun --standalone --nproc_per_node=<N_GPUS> step3c_train_selector.py

# Step 4A (no DDP):
python step4a_preprocess.py

# Step 4B for each expert (DDP — must use torchrun):
torchrun --standalone --nproc_per_node=<N_GPUS> step4b_train_expert.py --class_id <ID>

# Step 4C (no DDP):
python step4c_score_val.py

# 5. Calibrate per-expert thresholds (no DDP)
python step5_calibrate.py

# 6. Run inference and evaluate (no DDP)
python step6_run.py
```

**For multi-GPU training** (e.g., 4 GPUs), replace `--nproc_per_node=1` with `--nproc_per_node=4`.
