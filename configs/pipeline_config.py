#!/usr/bin/env python3
"""
configs/pipeline_config.py
All output paths are self-contained within the project folder.
Models, logs, calibration, training_data are all under the project root.
"""
import os
os.environ["PIPELINE_SEED"] = "1005"  # XXXX-7 SEED K=100 XXXX-7=5

_HF_CACHE = os.path.join(os.path.expanduser("~"), ".hf_cache")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HOME",            _HF_CACHE)
os.environ.setdefault("TRANSFORMERS_CACHE", _HF_CACHE)

# BERT / DistilBERT are loaded directly from HuggingFace Hub (no local snapshot needed)
BERT_PATH       = "bert-base-uncased"
DISTILBERT_PATH = "distilbert-base-uncased"

# ── Reproducibility seed ──────────────────────────────────────────────────────
# PIPELINE_SEED is set per-XXXX-7 by run_variance_test.py (Seed = K*1000 + XXXX-7).
# When set, all random sources are seeded: torch, numpy, Python random, cuDNN.
# This ensures every (K, XXXX-7) combination is fully reproducible.
import torch as _torch
_seed_val = os.environ.get("PIPELINE_SEED", "")
PIPELINE_SEED = int(_seed_val) if _seed_val.strip().isdigit() else None
if PIPELINE_SEED is not None:
    import random as _random, numpy as _np
    _random.seed(PIPELINE_SEED)
    _np.random.seed(PIPELINE_SEED)
    _torch.manual_seed(PIPELINE_SEED)
    _torch.cuda.manual_seed_all(PIPELINE_SEED)
    _torch.backends.cudnn.deterministic = True
    _torch.backends.cudnn.benchmark     = False
del _torch, _seed_val

# Raw log is shared (read-only) — same source as the main pipeline
RAW_LOG         = "./BGL.log"

# All outputs are self-contained under the project root (directory containing this configs/ folder)
_BASE           = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
OUTPUT_DIR      = os.path.join(_BASE, "output")
TRAINING_DATA   = os.path.join(_BASE, "training_data")
MODELS_DIR      = os.path.join(_BASE, "models")
CALIBRATION_DIR = os.path.join(_BASE, "calibration")
LOGS_DIR        = os.path.join(_BASE, "logs")

LABELS_CSV              = os.path.join(OUTPUT_DIR, "log_labels.csv")              # ALL labels — ground truth for eval only
SAMPLED_LABELS_CSV      = os.path.join(OUTPUT_DIR, "sampled_labels.csv")          # full K-shot sample (both train+val)
SAMPLED_LABELS_TRAIN_CSV = os.path.join(OUTPUT_DIR, "sampled_labels_train.csv")   # 80% of K-shot → Phase 2 training
SAMPLED_LABELS_VAL_CSV   = os.path.join(OUTPUT_DIR, "sampled_labels_val.csv")     # 20% of K-shot → calibration only (independent val)
K_SHOT_PER_EVENTID = 100
K_SHOT_TRAIN_FRAC       = 0.80  # fraction of K-shot sample used for training (remainder = held-out val)
PARSED_CSV      = os.path.join(OUTPUT_DIR, "log_parsed.csv")
SPLIT_META      = os.path.join(OUTPUT_DIR, "split_meta.json")
EVENT_STATS_CSV = os.path.join(OUTPUT_DIR, "event_stats.csv")
NORMAL_IDS_JSON = os.path.join(OUTPUT_DIR, "normal_line_ids.json")
AUDIT_JSON      = os.path.join(OUTPUT_DIR, "step1_audit.json")
DRAIN_STATE     = os.path.join(OUTPUT_DIR, "drain_state.pkl")
LLM_GROUPS_JSON = os.path.join(_BASE, "llm_groups.json")
FINAL_GROUPS    = os.path.join(_BASE, "final_groups.json")
THRESHOLDS_JSON = os.path.join(CALIBRATION_DIR, "thresholds.json")
SCORES_PT       = os.path.join(OUTPUT_DIR, "step6", "scores.pt")
RESULTS_JSON    = os.path.join(OUTPUT_DIR, "step6", "results.json")

TRAIN_RATIO  = 0.70
VAL_RATIO    = 0.85
DRAIN_SIM_TH = 0.50
DRAIN_DEPTH  = 4
MAX_SEQ_LEN  = 128
TOK_BATCH    = 128

MASK_PROB        = 0.15
MAX_NORMAL_TRAIN = 200_000
MAX_NORMAL_VAL   = 10_000
P1_EPOCHS = 10;  P1_LR = 2e-5;  P1_BATCH_SIZE = 32
P1_WARMUP_RATIO = 0.10;  P1_WEIGHT_DECAY = 0.01;  P1_PATIENCE = 3

MAX_LABELED_TRAIN = 100_000
MAX_LABELED_VAL   = 10_000
P2_EPOCHS = 5;  P2_LR = 1e-5;  P2_BATCH_SIZE = 16
P2_WARMUP_RATIO = 0.10;  P2_WEIGHT_DECAY = 0.01;  P2_PATIENCE = 3
P2_FREEZE_LAYERS = 10
GRAD_CLIP = 1.0

ROUTER_EPOCHS = 5;  ROUTER_LR = 3e-5;  ROUTER_BATCH_SIZE = 32
ROUTER_WARMUP_RATIO = 0.10;  ROUTER_WEIGHT_DECAY = 0.01;  ROUTER_PATIENCE = 1
GATE_RECALL_TARGET   = 0.95
SELECTOR_ACC_TARGET  = 0.80

MIN_ANOMALY_LINES         = 100
MIN_NORMAL_LINES          = 0
MIN_SPECIALIST_ANOM_RATIO = 0.01
MIN_UNIVERSAL_EID_RATIO   = 0.25
MIN_UNIVERSAL_LINE_RATIO  = 0.40
MAX_GATE_NEG_RATIO        = 3
MIN_ANOMALY_FOR_P2        = 50

MAHAL_N_COMPONENTS = 64
MAHAL_BATCH_SIZE   = 64

_TEST_TRAIN_RATIO = (1.0 - VAL_RATIO) / TRAIN_RATIO
TAU_GATE_LOW  = 0.50
TAU_GATE_HIGH = 0.50
MULTI_GPU_INFERENCE = 1
MIN_PURE_ANOMALY_LINES = int(MIN_ANOMALY_FOR_P2 / _TEST_TRAIN_RATIO)
BORROW_NORMAL_RATIO = 3
DISTINCTIVENESS_THRESHOLD = 0.3
BORROW_MAX_LINES = int(20 * MIN_ANOMALY_FOR_P2 / _TEST_TRAIN_RATIO)

# ── Step 5 Calibration Parameters (operator-tunable) ─────────────────────────
# These control the threshold calibration strategy in step5_calibrate.py.
# Tune based on operational requirements:
#   - Higher CALIB_RECALL_WEIGHT / lower CALIB_PRECISION_WEIGHT → catch more anomalies (fewer FNs)
#   - Higher CALIB_MIN_RECALL → stricter recall guarantee
#   - Lower CALIB_MIN_PRECISION → tolerate more false positives (alert fatigue risk)
#
# Design rationale (7% anomaly rate, systems anomaly detection):
#   FN cost >> FP cost → recall-dominant weights (approximates F-beta with beta=2)
#   At 7% anomaly rate, 20% precision (1 true anomaly per 5 alerts) is acceptable.
#
# Specialist experts (IO_SUBSYSTEM, CONTROL_PLANE, etc.):
CALIB_RECALL_WEIGHT    = 0.5   # weight on recall in composite score
CALIB_PRECISION_WEIGHT = 0.2   # weight on precision in composite score
CALIB_F1_WEIGHT        = 0.3   # weight on F1 in composite score
CALIB_MIN_RECALL       = 0.80  # hard recall floor: must catch at least this fraction of anomalies
CALIB_MIN_PRECISION    = 0.20  # hard precision floor: tolerate down to this precision

# UNIVERSAL_NORMAL expert (handles 665K+ normal logs — FPs very costly):
CALIB_RECALL_FLOOR_UNIV = 0.75  # recall floor for gate-BCE fusion calibration
CALIB_FPR_CAP_UNIV      = 0.02  # max 2% FPR on val normals (fallback strategy)
