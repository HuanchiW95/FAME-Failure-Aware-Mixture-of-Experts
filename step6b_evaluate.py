#!/usr/bin/env python3
"""
step6b_evaluate.py -- End-to-end evaluation on test set.

IMPROVEMENT 3: Reports three-zone routing breakdown
(confident-normal / uncertain / confident-specialist) using gate_probs
saved in scores.pt by step6a.

Reads  : output/step6/scores.pt
         final_groups.json
         calibration/thresholds.json
         models/router_gate/training_meta.json
Writes : output/step6/results.json
"""

import os, sys, json, logging, time
import numpy as np
import torch
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, average_precision_score
)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# configs/ is in configs/
from configs.pipeline_config import (
    SCORES_PT, RESULTS_JSON, FINAL_GROUPS, MODELS_DIR, THRESHOLDS_JSON
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [STEP6B] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)


def log_confusion_matrix(tn, fp, fn, tp):
    log.info(f"    Confusion Matrix:")
    log.info(f"                       Pred NORMAL   Pred ANOMALY")
    log.info(f"    True NORMAL        {tn:>10,}    {fp:>10,}")
    log.info(f"    True ANOMALY       {fn:>10,}    {tp:>10,}")


def get_expert_tag(cid, is_pure):
    if is_pure:
        return " [PURE-ANOMALY]"
    flag_path = os.path.join(MODELS_DIR, f"expert_{cid}", "training_complete.flag")
    if os.path.exists(flag_path):
        with open(flag_path) as f:
            reason = f.read().strip()
        if reason.startswith("phase2_skipped"):
            return " [Mahalanobis]"
    return ""


def main():
    t0 = time.time()
    os.makedirs(os.path.dirname(RESULTS_JSON), exist_ok=True)

    for p in (SCORES_PT, FINAL_GROUPS, THRESHOLDS_JSON):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required file missing: {p}")

    # ── Load inference outputs ────────────────────────────────────────────────
    data         = torch.load(SCORES_PT, weights_only=False)
    scores       = np.array(data["fused_scores"],  dtype=np.float32)
    true_labels  = np.array(data["true_labels"],   dtype=np.int32)
    routed_class = np.array(data["routed_class"],  dtype=np.int32)
    predictions  = np.array(data["predictions"],   dtype=np.int32)
    gate_probs   = np.array(
        data.get("gate_probs", np.full(len(scores), np.nan)),
        dtype=np.float32
    )

    with open(FINAL_GROUPS) as f:
        groups = json.load(f)
    universal_id = groups["universal_class_id"]

    with open(THRESHOLDS_JSON) as f:
        thresholds = json.load(f)
    sr            = thresholds.get("soft_routing", {})
    tau_gate_low  = float(sr.get("tau_gate_low",  0.30))
    tau_gate_high = float(sr.get("tau_gate_high", 0.50))
    tau_fused     = float(sr.get("tau_fused",     0.50))

    log.info("=" * 62)
    log.info("  STEP 6B -- EVALUATION RESULTS")
    log.info("=" * 62)
    log.info(f"  Test samples  : {len(true_labels):,}")
    log.info(f"  True anomalies: {true_labels.sum():,} ({100*true_labels.mean():.2f}%)")

    # ── Global metrics ────────────────────────────────────────────────────────
    prec = precision_score(true_labels, predictions, zero_division=0)
    rec  = recall_score(true_labels, predictions, zero_division=0)
    f1   = f1_score(true_labels, predictions, zero_division=0)
    cm   = confusion_matrix(true_labels, predictions)
    tn, fp, fn, tp = cm.ravel()

    try:    auroc  = float(roc_auc_score(true_labels, scores))
    except: auroc  = float("nan")
    try:    pr_auc = float(average_precision_score(true_labels, scores))
    except: pr_auc = float("nan")

    log.info("\n-- GLOBAL METRICS ------------------------------------------")
    log.info(f"  Precision : {prec:.4f}")
    log.info(f"  Recall    : {rec:.4f}")
    log.info(f"  F1        : {f1:.4f}")
    log.info(f"  AUROC     : {auroc:.4f}  (note: heterogeneous score space)")
    log.info(f"  PR-AUC    : {pr_auc:.4f}")
    log.info("")
    log_confusion_matrix(tn, fp, fn, tp)

    # ── Per-expert metrics ────────────────────────────────────────────────────
    log.info("\n-- PER-EXPERT METRICS --------------------------------------")
    per_expert = {}

    for cls in groups["classes"]:
        cid     = cls["class_id"]
        name    = cls["class_name"]
        is_pure = cls.get("is_pure_anomaly", False)
        tag     = get_expert_tag(cid, is_pure)

        mask     = routed_class == cid
        n_routed = int(mask.sum())

        log.info(f"\n  Expert {cid:>3} ({name}{tag})")
        log.info(f"  {'-' * 58}")

        if n_routed == 0:
            log.info(f"  No logs routed to this expert.")
            continue

        e_true   = true_labels[mask]
        e_preds  = predictions[mask]
        e_scores = scores[mask]
        n_anom   = int(e_true.sum())
        n_norm   = n_routed - n_anom
        tau_e    = float(thresholds.get(str(cid), {}).get("tau", 0.5))

        e_tp = int(((e_preds == 1) & (e_true == 1)).sum())
        e_fp = int(((e_preds == 1) & (e_true == 0)).sum())
        e_tn = int(((e_preds == 0) & (e_true == 0)).sum())
        e_fn = int(((e_preds == 0) & (e_true == 1)).sum())

        try:    e_auroc = float(roc_auc_score(e_true, e_scores))
        except: e_auroc = float("nan")
        try:    e_prauc = float(average_precision_score(e_true, e_scores))
        except: e_prauc = float("nan")

        e_prec = float(precision_score(e_true, e_preds, zero_division=0))
        e_rec  = float(recall_score(e_true, e_preds, zero_division=0))
        e_f1   = float(f1_score(e_true, e_preds, zero_division=0))

        log.info(f"  Routed : {n_routed:,}  |  "
                 f"True anomalies : {n_anom:,}  |  True normal : {n_norm:,}")
        log.info("")

        if is_pure:
            log_confusion_matrix(e_tn, e_fp, e_fn, e_tp)
        else:
            log.info(f"  Precision  : {e_prec:.4f}")
            log.info(f"  Recall     : {e_rec:.4f}")
            log.info(f"  F1         : {e_f1:.4f}")
            log.info(f"  AUROC      : {e_auroc:.4f}")
            log.info(f"  PR-AUC     : {e_prauc:.4f}")
            log.info(f"  Threshold  : {tau_e:.4f}")
            log.info("")
            log_confusion_matrix(e_tn, e_fp, e_fn, e_tp)

        per_expert[str(cid)] = {
            "class_name":      name,
            "is_pure_anomaly": is_pure,
            "n_routed":        n_routed,
            "n_anomaly":       n_anom,
            "precision":       e_prec,
            "recall":          e_rec,
            "f1":              e_f1,
            "auroc":           e_auroc,
            "pr_auc":          e_prauc,
            "tau":             tau_e,
            "tp": e_tp, "fp": e_fp,
            "tn": e_tn, "fn": e_fn,
        }

    # ── IMPROVEMENT 3: Three-zone routing metrics ─────────────────────────────
    log.info("\n-- ROUTING METRICS (THREE-ZONE) ----------------------------")
    has_gate_probs = not np.isnan(gate_probs).all()

    if has_gate_probs:
        conf_normal_mask = gate_probs < tau_gate_low
        uncertain_mask   = (gate_probs >= tau_gate_low) & (gate_probs < tau_gate_high)
        conf_spec_mask   = gate_probs >= tau_gate_high
        n_total          = len(gate_probs)

        n_conf_normal = int(conf_normal_mask.sum())
        n_uncertain   = int(uncertain_mask.sum())
        n_conf_spec   = int(conf_spec_mask.sum())

        anom_in_cn  = int(true_labels[conf_normal_mask].sum())
        anom_in_unc = int(true_labels[uncertain_mask].sum())
        anom_in_cs  = int(true_labels[conf_spec_mask].sum())

        pred_in_cn  = int(predictions[conf_normal_mask].sum())
        pred_in_unc = int(predictions[uncertain_mask].sum())
        pred_in_cs  = int(predictions[conf_spec_mask].sum())

        # Recall per zone
        rec_cn  = pred_in_cn  / max(anom_in_cn,  1)
        rec_unc = pred_in_unc / max(anom_in_unc, 1)
        rec_cs  = pred_in_cs  / max(anom_in_cs,  1)

        log.info(f"  tau_gate_low  : {tau_gate_low:.2f}")
        log.info(f"  tau_gate_high : {tau_gate_high:.2f}")
        log.info(f"  tau_fused     : {tau_fused:.4f}")
        log.info(f"")
        log.info(f"  {'Zone':<32} {'Logs':>10} {'True Anom':>10} "
                 f"{'Pred Anom':>10} {'Recall':>8}")
        log.info(f"  {'-'*74}")
        log.info(f"  {'Confident Normal (< '+str(tau_gate_low)+')':<32} "
                 f"{n_conf_normal:>10,} {anom_in_cn:>10,} {pred_in_cn:>10,} {rec_cn:>8.3f}")
        log.info(f"  {'Uncertain ['+str(tau_gate_low)+', '+str(tau_gate_high)+')':<32} "
                 f"{n_uncertain:>10,} {anom_in_unc:>10,} {pred_in_unc:>10,} {rec_unc:>8.3f}")
        log.info(f"  {'Conf. Specialist (>= '+str(tau_gate_high)+')':<32} "
                 f"{n_conf_spec:>10,} {anom_in_cs:>10,} {pred_in_cs:>10,} {rec_cs:>8.3f}")

        routing_info = {
            "tau_gate_low":                 tau_gate_low,
            "tau_gate_high":                tau_gate_high,
            "tau_fused":                    tau_fused,
            "n_confident_normal":           n_conf_normal,
            "n_uncertain":                  n_uncertain,
            "n_confident_specialist":       n_conf_spec,
            "anom_in_confident_normal":     anom_in_cn,
            "anom_in_uncertain":            anom_in_unc,
            "anom_in_confident_specialist": anom_in_cs,
            "pred_in_confident_normal":     pred_in_cn,
            "pred_in_uncertain":            pred_in_unc,
            "pred_in_confident_specialist": pred_in_cs,
            "pct_confident_normal":    round(100 * n_conf_normal / max(n_total, 1), 2),
            "pct_uncertain":           round(100 * n_uncertain   / max(n_total, 1), 2),
            "pct_confident_specialist":round(100 * n_conf_spec   / max(n_total, 1), 2),
        }
    else:
        # Fallback: original two-zone stats (gate_probs not saved by old step6a)
        n_to_universal  = int((routed_class == universal_id).sum())
        n_to_specialist = int((routed_class != universal_id).sum())
        pct_univ = 100 * n_to_universal  / max(len(routed_class), 1)
        pct_spec = 100 * n_to_specialist / max(len(routed_class), 1)
        log.info(f"  Routed to UNIVERSAL_NORMAL : {n_to_universal:>8,}  ({pct_univ:.1f}%)")
        log.info(f"  Routed to specialists      : {n_to_specialist:>8,}  ({pct_spec:.1f}%)")
        routing_info = {
            "n_to_universal":   n_to_universal,
            "n_to_specialist":  n_to_specialist,
            "pct_universal":    round(pct_univ, 2),
            "pct_specialist":   round(pct_spec, 2),
        }

    gate_meta_path = os.path.join(MODELS_DIR, "router_gate", "training_meta.json")
    if os.path.exists(gate_meta_path):
        with open(gate_meta_path) as f:
            gm = json.load(f)
        tau_gate = gm.get("tau_gate")
        log.info(f"  tau_gate (training) : {tau_gate}")
        log.info(f"  Gate val recall     : {gm.get('best_val_recall', 'N/A')}")

    # ── Save results ──────────────────────────────────────────────────────────
    results = {
        "global": {
            "precision": float(prec),
            "recall":    float(rec),
            "f1":        float(f1),
            "auroc":     auroc,
            "pr_auc":    pr_auc,
            "tp": int(tp), "fp": int(fp),
            "tn": int(tn), "fn": int(fn),
            "n_test":    int(len(true_labels)),
            "n_anomaly": int(true_labels.sum()),
        },
        "per_expert": per_expert,
        "routing":    routing_info,
    }

    with open(RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=2)

    log.info("\n" + "=" * 62)
    log.info(f"  FINAL RESULT: Precision={prec:.4f} | Recall={rec:.4f} | F1={f1:.4f}")
    log.info(f"  Results saved to: {RESULTS_JSON}")
    log.info(f"  Step 6B complete in {time.time()-t0:.1f}s")
    log.info("=" * 62)


if __name__ == "__main__":
    main()
