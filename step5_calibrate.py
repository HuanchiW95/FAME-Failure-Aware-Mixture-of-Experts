#!/usr/bin/env python3
"""
step5_calibrate.py -- Per-expert threshold calibration (FAME pipeline).

Reads  : models/expert_{id}/val_scores.npy, val_labels.npy (from step4c)
Writes : calibration/thresholds.json
"""
import os, sys, json, logging, time
import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from configs.pipeline_config import (
    MODELS_DIR, CALIBRATION_DIR, FINAL_GROUPS, THRESHOLDS_JSON,
    TAU_GATE_LOW, TAU_GATE_HIGH,
    CALIB_RECALL_WEIGHT, CALIB_PRECISION_WEIGHT, CALIB_F1_WEIGHT,
    CALIB_MIN_RECALL, CALIB_MIN_PRECISION,
    CALIB_RECALL_FLOOR_UNIV, CALIB_FPR_CAP_UNIV,
)
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [STEP5-1SHOT] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
RECALL_FLOOR = 0.90              # hard recall floor fallback (when both floors cannot be met)

SPECIALIST_ALPHA = CALIB_RECALL_WEIGHT
SPECIALIST_BETA  = CALIB_PRECISION_WEIGHT
SPECIALIST_GAMMA = CALIB_F1_WEIGHT
SPECIALIST_MIN_RECALL    = CALIB_MIN_RECALL
SPECIALIST_MIN_PRECISION = CALIB_MIN_PRECISION
UNIVERSAL_NORMAL_FPR_CAP = CALIB_FPR_CAP_UNIV
RECALL_FLOOR_UNIV = CALIB_RECALL_FLOOR_UNIV


def get_gate_probs_for_val(class_id, device):
    """
    Run the gate model on the UNIVERSAL_NORMAL val labeled set to get gate_probs.
    Returns gate_probs array aligned with val_scores.npy, or None if gate unavailable.
    """
    from configs.pipeline_config import TRAINING_DATA, DISTILBERT_PATH
    from transformers import DistilBertModel, DistilBertTokenizer

    gate_dir   = os.path.join(MODELS_DIR, "router_gate")
    gate_model_path = os.path.join(gate_dir, "pytorch_model.bin")
    val_pt_path = os.path.join(TRAINING_DATA, f"expert_{class_id}_val_labeled.pt")
    val_lid_path = os.path.join(MODELS_DIR, f"expert_{class_id}", "val_line_ids.npy")

    if not os.path.exists(gate_model_path):
        log.warning(f"  Gate model not found at {gate_model_path} -- skipping gate fusion")
        return None
    if not os.path.exists(val_pt_path):
        log.warning(f"  Val labeled PT not found at {val_pt_path} -- skipping gate fusion")
        return None

    log.info(f"  Loading gate model for UNIVERSAL_NORMAL gate-BCE fusion calibration ...")

    class RouterGate(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = DistilBertModel.from_pretrained(DISTILBERT_PATH)
            self.dropout = torch.nn.Dropout(0.1)
            self.head    = torch.nn.Linear(self.encoder.config.hidden_size, 1)
        def forward(self, input_ids, attention_mask):
            h = self.encoder(input_ids, attention_mask).last_hidden_state[:, 0]
            return self.head(self.dropout(h)).squeeze(-1)

    gate = RouterGate().to(device).eval()
    gate.load_state_dict(torch.load(gate_model_path, map_location=device))

    val_data = torch.load(val_pt_path, weights_only=False)
    input_ids = val_data["input_ids"]
    attn_masks = val_data["attention_masks"]
    N = len(input_ids)

    all_probs = []
    BATCH = 256
    with torch.no_grad():
        for i in range(0, N, BATCH):
            ids_b  = input_ids[i:i+BATCH].to(device)
            mask_b = attn_masks[i:i+BATCH].to(device)
            probs  = torch.sigmoid(gate(ids_b, mask_b)).cpu().numpy()
            all_probs.extend(probs)

    log.info(f"  Gate probs for {N:,} val lines: mean={np.mean(all_probs):.4f} p50={np.median(all_probs):.4f}")
    return np.array(all_probs, dtype=np.float32)


def calibrate_universal_normal(class_id, class_name):
    """
    Calibration for UNIVERSAL_NORMAL — Gate-BCE log-odds fusion.

    fused_logit = logit(bce_score) + W_GATE * logit(gate_prob)
    fused_score = sigmoid(fused_logit)
    tau applied to fused_score.

    W_GATE and tau are calibrated jointly on the val set by grid search,
    maximizing F1 subject to recall >= RECALL_FLOOR_UNIV.

    Gate probs are computed by running the gate model on the val labeled PT
    (same tokenized inputs used for BCE scoring). This is valid because the
    gate was trained on the same tokenization (DistilBERT).

    Fallback: p99 of normal BCE scores if gate model unavailable.
    """
    expert_dir  = os.path.join(MODELS_DIR, f"expert_{class_id}")
    scores_path = os.path.join(expert_dir, "val_scores.npy")
    labels_path = os.path.join(expert_dir, "val_labels.npy")

    if not os.path.exists(scores_path):
        log.warning(f"  val_scores.npy not found for UNIVERSAL_NORMAL -- using tau=0.5")
        return {"class_id": class_id, "class_name": class_name, "tau": 0.5,
                "calibration": "default_no_scores", "val_f1": 0.0,
                "val_precision": 0.0, "val_recall": 0.0, "n_normal_val": 0, "n_anomaly_val": 0}

    scores = np.load(scores_path).astype(np.float32)
    labels = np.load(labels_path).astype(np.int32) if os.path.exists(labels_path) else None

    if labels is None:
        log.warning(f"  val_labels.npy not found — using p99 of scores as tau")
        tau = float(np.percentile(scores, 99))
        return {"class_id": class_id, "class_name": class_name, "tau": tau,
                "calibration": "p99_no_labels", "val_f1": 0.0,
                "val_precision": 0.0, "val_recall": 0.0, "n_normal_val": 0, "n_anomaly_val": 0}

    n_anom = int((labels == 1).sum())
    n_norm = int((labels == 0).sum())
    log.info(f"  UNIVERSAL_NORMAL calibration:")
    log.info(f"    val_scores: {len(scores):,} | normal={n_norm:,} | anomaly={n_anom:,}")
    log.info(f"    score range: [{scores.min():.4f}, {scores.max():.4f}]")

    norm_scores = scores[labels == 0]
    eps = 1e-6
    bce_logit = np.log((scores + eps) / (1 - scores + eps))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gate_probs = get_gate_probs_for_val(class_id, device)

    if gate_probs is not None and len(gate_probs) == len(scores):
        gate_logit = np.log((gate_probs + eps) / (1 - gate_probs + eps))
        log.info(f"  Gate-BCE fusion grid search (W_GATE x tau) ...")

        best_tau = None; best_w = 0.5; best_f1 = 0.0; best_prec = 0.0; best_rec = 0.0
        candidate_taus = np.unique(np.percentile(scores, np.linspace(0, 100, 500)))

        for w_gate in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]:
            fused = 1.0 / (1.0 + np.exp(-(bce_logit + w_gate * gate_logit)))
            fused_taus = np.unique(np.percentile(fused, np.linspace(0, 100, 500)))
            for tau in fused_taus:
                preds = (fused >= tau).astype(int)
                rec  = float(recall_score(labels, preds, zero_division=0))
                prec = float(precision_score(labels, preds, zero_division=0))
                f1   = float(f1_score(labels, preds, zero_division=0))
                if rec >= RECALL_FLOOR_UNIV:
                    composite = SPECIALIST_ALPHA * rec + SPECIALIST_BETA * prec + SPECIALIST_GAMMA * f1
                    if composite > (SPECIALIST_ALPHA * best_rec + SPECIALIST_BETA * best_prec + SPECIALIST_GAMMA * best_f1):
                        best_f1 = f1; best_prec = prec; best_rec = rec
                        best_tau = float(tau); best_w = float(w_gate)

        if best_tau is not None:
            log.info(f"  Gate-BCE fusion: W_GATE={best_w:.2f} tau={best_tau:.4f} | "
                     f"F1={best_f1:.4f} Prec={best_prec:.4f} Rec={best_rec:.4f}")
            return {"class_id": class_id, "class_name": class_name,
                    "tau": best_tau, "w_gate": best_w,
                    "calibration": f"gate_bce_fusion_w{best_w:.2f}",
                    "val_f1": best_f1, "val_precision": best_prec, "val_recall": best_rec,
                    "n_normal_val": int(n_norm), "n_anomaly_val": int(n_anom)}
        else:
            log.warning(f"  Gate-BCE fusion found no valid tau -- falling back to p99")

    if n_norm >= 10:
        tau_p99 = float(np.percentile(norm_scores, 99))
        preds_p99 = (scores >= tau_p99).astype(int)
        rec_p99  = float(recall_score(labels, preds_p99, zero_division=0))
        f1_p99   = float(f1_score(labels, preds_p99, zero_division=0))
        prec_p99 = float(precision_score(labels, preds_p99, zero_division=0))
        fpr_p99  = float((norm_scores >= tau_p99).mean())
        log.info(f"  p99-normals: tau={tau_p99:.4f} recall={rec_p99:.4f} F1={f1_p99:.4f} FPR={fpr_p99:.4f}")
        if rec_p99 >= RECALL_FLOOR_UNIV:
            return {"class_id": class_id, "class_name": class_name, "tau": tau_p99, "w_gate": 0.0,
                    "calibration": "p99_normal_scores", "val_f1": f1_p99,
                    "val_precision": prec_p99, "val_recall": rec_p99, "val_fpr": fpr_p99,
                    "n_normal_val": int(n_norm), "n_anomaly_val": int(n_anom)}

    candidate_taus = np.unique(np.percentile(scores, np.linspace(0, 100, 2000)))
    best_tau = None; best_f1 = 0.0; best_prec = 0.0; best_rec = 0.0; best_fpr = 1.0
    for cap in [UNIVERSAL_NORMAL_FPR_CAP, 0.05, 1.0]:
        for tau in reversed(candidate_taus):
            fpr = float((norm_scores >= tau).mean()) if n_norm > 0 else 0.0
            if fpr > cap: continue
            preds = (scores >= tau).astype(int)
            rec = float(recall_score(labels, preds, zero_division=0))
            f1  = float(f1_score(labels, preds, zero_division=0))
            if rec >= RECALL_FLOOR_UNIV and f1 > best_f1:
                best_f1 = f1; best_tau = float(tau)
                best_prec = float(precision_score(labels, preds, zero_division=0))
                best_rec = rec; best_fpr = fpr
        if best_tau is not None:
            calib = f"fpr_cap_{cap:.0%}_recall_{RECALL_FLOOR_UNIV}"; break
    if best_tau is None:
        best_tau = float(np.percentile(scores, 95)); calib = "p95_last_resort"
        preds = (scores >= best_tau).astype(int)
        best_f1 = float(f1_score(labels, preds, zero_division=0))
        best_prec = float(precision_score(labels, preds, zero_division=0))
        best_rec  = float(recall_score(labels, preds, zero_division=0))
    log.info(f"  UNIVERSAL_NORMAL [{calib}]: tau={best_tau:.4f} | F1={best_f1:.4f} | Prec={best_prec:.4f} | Rec={best_rec:.4f}")
    return {"class_id": class_id, "class_name": class_name, "tau": best_tau, "w_gate": 0.0,
            "calibration": calib, "val_f1": best_f1, "val_precision": best_prec,
            "val_recall": best_rec, "n_normal_val": int(n_norm), "n_anomaly_val": int(n_anom)}


def calibrate_expert(class_id, class_name):
    expert_dir  = os.path.join(MODELS_DIR, f"expert_{class_id}")
    scores_path = os.path.join(expert_dir, "val_scores.npy")
    labels_path = os.path.join(expert_dir, "val_labels.npy")
    if not os.path.exists(scores_path):
        log.warning(f"  val_scores.npy not found for expert {class_id} -- skipping.")
        return None

    scores = np.load(scores_path).astype(np.float32)
    labels = np.load(labels_path).astype(np.int32)
    n_anom = labels.sum(); n_norm = len(labels) - n_anom
    log.info(f"  Samples: {len(labels):,} | normal={n_norm:,} | anomaly={n_anom:,} | "
             f"score range [{scores.min():.4f}, {scores.max():.4f}]")

    if n_anom == 0:
        return {"class_id": class_id, "class_name": class_name, "tau": 0.5,
                "calibration": "default_no_anomalies", "val_f1": 0.0,
                "val_precision": 0.0, "val_recall": 0.0,
                "n_normal_val": int(n_norm), "n_anomaly_val": int(n_anom)}

    if n_norm == 0:
        return {"class_id": class_id, "class_name": class_name, "tau": 0.5,
                "calibration": "n_norm_zero_default", "val_f1": 1.0,
                "val_precision": 1.0, "val_recall": 1.0,
                "n_normal_val": int(n_norm), "n_anomaly_val": int(n_anom)}

    candidate_taus = np.unique(np.percentile(scores, np.linspace(0, 100, 1000)))
    best_tau = float(candidate_taus[0]); best_f1 = 0.0; best_prec = 0.0; best_rec = 0.0
    floor_satisfied = False

    for tau in candidate_taus:
        preds = (scores >= tau).astype(int)
        rec = float(recall_score(labels, preds, zero_division=0))
        f1  = float(f1_score(labels, preds, zero_division=0))
        if rec >= RECALL_FLOOR:
            floor_satisfied = True
            if f1 > best_f1 or (f1 == best_f1 and float(tau) < best_tau):
                best_f1 = f1; best_tau = float(tau)
                best_prec = float(precision_score(labels, preds, zero_division=0))
                best_rec = rec

    if not floor_satisfied:
        best_tau = float(candidate_taus[0])
        preds = (scores >= best_tau).astype(int)
        best_f1   = float(f1_score(labels, preds, zero_division=0))
        best_prec = float(precision_score(labels, preds, zero_division=0))
        best_rec  = float(recall_score(labels, preds, zero_division=0))
        calib = f"f1_sweep_max_recall_fallback"
    else:
        calib = f"f1_sweep_recall_floor_{RECALL_FLOOR}"

    log.info(f"  tau={best_tau:.4f} | F1={best_f1:.4f} | Prec={best_prec:.4f} | Rec={best_rec:.4f} | [{calib}]")
    return {"class_id": class_id, "class_name": class_name, "tau": best_tau,
            "calibration": calib, "val_f1": best_f1, "val_precision": best_prec,
            "val_recall": best_rec, "n_normal_val": int(n_norm), "n_anomaly_val": int(n_anom)}


def main():
    t0 = time.time()
    os.makedirs(CALIBRATION_DIR, exist_ok=True)
    if not os.path.exists(FINAL_GROUPS): raise FileNotFoundError(f"Required: {FINAL_GROUPS}")
    with open(FINAL_GROUPS) as f: groups = json.load(f)

    log.info("=" * 55)
    log.info("  STEP 5 -- EXPERT CALIBRATION (K-SHOT VAL)")
    log.info(f"  RECALL_FLOOR = {RECALL_FLOOR} | UNIVERSAL_NORMAL FPR_CAP = {UNIVERSAL_NORMAL_FPR_CAP:.0%}")
    log.info(f"  Val labels: 20% held-out K-shot split (NOT full line labels)")
    log.info(f"  Test evaluation uses full log_labels.csv (46K ground truth)")
    log.info("=" * 55)

    universal_id = groups["universal_class_id"]
    thresholds = {}
    for cls in groups["classes"]:
        cid = cls["class_id"]; name = cls["class_name"]
        log.info(f"\n  Expert {cid}: {name}")
        if cid == universal_id:
            result = calibrate_universal_normal(cid, name)
        else:
            result = calibrate_expert(cid, name)
        if result is not None: thresholds[str(cid)] = result

    output = {
        "soft_routing": {
            "tau_gate_low":   TAU_GATE_LOW,
            "tau_gate_high":  TAU_GATE_HIGH,
            "tau_fused":      0.5,
            "scoring_method": "focal_loss_binary_classifier",
            "recall_floor":   RECALL_FLOOR,
            "mode":           "k_shot",
        }
    }
    output.update(thresholds)
    with open(THRESHOLDS_JSON, "w") as f: json.dump(output, f, indent=2)

    log.info("\n" + "=" * 55)
    log.info("  CALIBRATION SUMMARY (FAME)")
    for cid_str, t in thresholds.items():
        log.info(f"  Expert {cid_str:>3} ({t['class_name'][:25]:<25}) "
                 f"tau={t['tau']:.4f} | F1={t['val_f1']:.4f} | [{t['calibration']}]")
    log.info(f"\n  Thresholds → {THRESHOLDS_JSON}")
    log.info(f"  Step 5 complete in {time.time()-t0:.1f}s")
    log.info("  Next: python step6_run.py")
    log.info("=" * 55)

if __name__ == "__main__": main()
