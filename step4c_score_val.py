#!/usr/bin/env python3
"""
step4c_score_val.py -- Compute classification scores on labeled val set per expert.

GATE-CALIBRATED SCORING: Also saves val_line_ids.npy so that step5 can
look up gate_probs for each val log and compute combined scores via
log-odds fusion: sigmoid(logit(gate_prob) + logit(bce_score)).

Reads  : models/expert_{id}/pytorch_model.bin (Phase 2 trained experts)
         models/expert_{id}_phase1/mahal_params.npz (Mahalanobis experts)
         training_data/expert_{id}_val_labeled.pt
Writes : models/expert_{id}/val_scores.npy
         models/expert_{id}/val_labels.npy
         models/expert_{id}/val_line_ids.npy   <- NEW: for gate-calibrated calibration
"""

import os, sys, json, logging, time
import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# configs/ is in configs/
from configs.pipeline_config import (
    BERT_PATH, TRAINING_DATA, MODELS_DIR, FINAL_GROUPS,
    MAHAL_BATCH_SIZE
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [STEP4C] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

from transformers import BertPreTrainedModel, BertModel
import torch.nn as nn


class ExpertBertForClassification(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.bert       = BertModel(config, add_pooling_layer=False)
        self.dropout    = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()
    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        out    = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls    = self.dropout(out.last_hidden_state[:, 0])
        logits = self.classifier(cls).squeeze(-1)
        return {"logits": logits}


def extract_cls_embeddings(model, input_ids, attention_masks, device, batch_size=256):
    all_cls = []
    N = len(input_ids)
    with torch.no_grad():
        for i in range(0, N, batch_size):
            ids_b  = input_ids[i:i+batch_size].to(device)
            mask_b = attention_masks[i:i+batch_size].to(device)
            out    = model.bert(input_ids=ids_b, attention_mask=mask_b)
            cls    = out.last_hidden_state[:, 0].cpu().numpy()
            all_cls.append(cls)
            if (i // batch_size + 1) % 20 == 0:
                log.info(f"    CLS extraction: {min(i+batch_size, N):,}/{N:,}")
    return np.concatenate(all_cls, axis=0)


def mahalanobis_from_embeddings(embeddings, mu, precision, pca_components, pca_mean):
    z   = (embeddings - pca_mean) @ pca_components.T
    z_c = z - mu
    return np.sqrt(np.einsum('ni,ij,nj->n', z_c, precision, z_c)).astype(np.float32)


def score_expert_mahalanobis(class_id, device):
    from transformers import BertForMaskedLM
    phase1_dir = os.path.join(MODELS_DIR, f"expert_{class_id}_phase1")
    val_path   = os.path.join(TRAINING_DATA, f"expert_{class_id}_val_labeled.pt")
    expert_dir = os.path.join(MODELS_DIR, f"expert_{class_id}")
    mahal_path = os.path.join(phase1_dir, "mahal_params.npz")

    for p, label in [(os.path.join(phase1_dir, "config.json"), "Phase 1 model"),
                     (mahal_path, "mahal_params.npz"),
                     (val_path,   "val_labeled.pt")]:
        if not os.path.exists(p):
            log.warning(f"  Expert {class_id}: {label} not found -- skipping.")
            return

    log.info(f"  Expert {class_id}: Mahalanobis scoring ...")
    params         = np.load(mahal_path)
    mu             = params["mu"]
    precision      = params["precision"]
    pca_components = params["pca_components"]
    pca_mean       = params["pca_mean"]

    model = BertForMaskedLM.from_pretrained(
        phase1_dir).to(device).eval()

    val_data   = torch.load(val_path, weights_only=False)
    input_ids  = val_data["input_ids"]
    attn_masks = val_data["attention_masks"]
    labels_arr = val_data["binary_labels"].numpy().astype(np.int32)
    line_ids   = val_data.get("line_ids", None)

    embeddings = extract_cls_embeddings(model, input_ids, attn_masks, device, MAHAL_BATCH_SIZE)
    scores     = mahalanobis_from_embeddings(embeddings, mu, precision, pca_components, pca_mean)

    os.makedirs(expert_dir, exist_ok=True)
    np.save(os.path.join(expert_dir, "val_scores.npy"),  scores)
    np.save(os.path.join(expert_dir, "val_labels.npy"),  labels_arr)
    if line_ids is not None:
        np.save(os.path.join(expert_dir, "val_line_ids.npy"),
                line_ids.numpy().astype(np.int64))

    log.info(f"  Expert {class_id} [Mahalanobis]: {len(labels_arr):,} val samples | "
             f"score range [{scores.min():.4f}, {scores.max():.4f}]")
    del model
    torch.cuda.empty_cache()


def score_expert_universal_normal_combined(class_id, device, focal_probs, labels_arr, line_ids):
    """
    For UNIVERSAL_NORMAL: augment Focal Loss sigmoid scores with Mahalanobis distance.

    Combined score = max(focal_score, mahal_normalized)
    where mahal_normalized = 1 - exp(-dist / p99_normal_dist)
      → 0 for embeddings close to normal manifold
      → approaches 1 for OOD embeddings (unseen anomaly templates)

    This ensures unseen anomaly templates (OOD EventIds) that fool the Focal Loss
    model are still flagged if their embeddings are geometrically far from the
    normal UNIVERSAL_NORMAL manifold learned during Phase 1 MLM.
    """
    from transformers import BertForMaskedLM
    phase1_dir = os.path.join(MODELS_DIR, f"expert_{class_id}_phase1")
    mahal_path = os.path.join(phase1_dir, "mahal_params.npz")
    val_normal_path  = os.path.join(TRAINING_DATA, f"expert_{class_id}_val_normal.pt")
    val_labeled_path = os.path.join(TRAINING_DATA, f"expert_{class_id}_val_labeled.pt")

    if not os.path.exists(mahal_path):
        log.info(f"  [MAHAL] mahal_params.npz not found -- using Focal Loss scores only.")
        return focal_probs

    log.info(f"  [MAHAL] Computing Mahalanobis on UNIVERSAL_NORMAL val set ...")
    params         = np.load(mahal_path)
    mu             = params["mu"]
    precision      = params["precision"]
    pca_components = params["pca_components"]
    pca_mean       = params["pca_mean"]

    MAHAL_BS = 256

    def _extract_cls(model, input_ids, attn_masks):
        all_cls = []
        N = len(input_ids)
        with torch.no_grad():
            for i in range(0, N, MAHAL_BS):
                ids_b  = input_ids[i:i+MAHAL_BS].to(device)
                mask_b = attn_masks[i:i+MAHAL_BS].to(device)
                out    = model.bert(input_ids=ids_b, attention_mask=mask_b)
                all_cls.append(out.last_hidden_state[:, 0].cpu().numpy())
        return np.concatenate(all_cls, axis=0).astype(np.float32)

    def _mahal_dist(embeddings):
        z   = (embeddings - pca_mean) @ pca_components.T
        z_c = z - mu
        return np.sqrt(np.einsum('ni,ij,nj->n', z_c, precision, z_c))

    p1_model = BertForMaskedLM.from_pretrained(
        phase1_dir).to(device).eval()

    # Step 1: Get p99 of Mahalanobis distances on NORMAL val logs (calibration reference)
    if os.path.exists(val_normal_path):
        vn = torch.load(val_normal_path, weights_only=False)
        emb_normal = _extract_cls(p1_model, vn["input_ids"], vn["attention_masks"])
        dists_normal = _mahal_dist(emb_normal)
        mahal_p99 = float(np.percentile(dists_normal, 99))
        log.info(f"  [MAHAL] val normal distances: mean={dists_normal.mean():.3f} | p99={mahal_p99:.3f}")
        np.save(os.path.join(MODELS_DIR, f"expert_{class_id}", "val_mahal_dists_normal.npy"),
                dists_normal.astype(np.float32))
    else:
        # Fallback: estimate p99 from labeled val set normal samples
        log.warning(f"  [MAHAL] val_normal.pt not found — estimating p99 from labeled val normals.")
        mahal_p99 = None

    # Step 2: Compute distances on the labeled val set (the same samples as focal_probs)
    vl = torch.load(val_labeled_path, weights_only=False)
    emb_labeled = _extract_cls(p1_model, vl["input_ids"], vl["attention_masks"])
    del p1_model; torch.cuda.empty_cache()

    dists_labeled = _mahal_dist(emb_labeled)

    if mahal_p99 is None:
        # Estimate from labeled val normal samples
        normal_mask = (labels_arr == 0)
        if normal_mask.sum() > 0:
            mahal_p99 = float(np.percentile(dists_labeled[normal_mask], 99))
            log.info(f"  [MAHAL] p99 estimated from labeled normals: {mahal_p99:.3f}")
        else:
            mahal_p99 = float(np.percentile(dists_labeled, 95))
            log.info(f"  [MAHAL] p99 estimated from all labeled val (fallback): {mahal_p99:.3f}")

    # Normalize: 1 - exp(-dist / p99)  →  [0, 1]
    mahal_normalized = (1.0 - np.exp(-dists_labeled / max(mahal_p99, 1e-6))).astype(np.float32)

    # Combined: max(focal, mahal_normalized)
    combined = np.maximum(focal_probs, mahal_normalized)

    n_anom = int(labels_arr.sum())
    n_norm = len(labels_arr) - n_anom
    log.info(f"  [MAHAL] UNIVERSAL_NORMAL combined scoring:")
    log.info(f"    samples={len(focal_probs):,} | normal={n_norm:,} | anomaly={n_anom:,}")
    log.info(f"    Focal flags @ 0.5 : {int((focal_probs >= 0.5).sum()):,}")
    log.info(f"    Mahal flags @ 0.5 : {int((mahal_normalized >= 0.5).sum()):,}")
    log.info(f"    Combined flags    : {int((combined >= 0.5).sum()):,}")

    # Save raw mahal distances for diagnostics
    np.save(os.path.join(MODELS_DIR, f"expert_{class_id}", "val_mahal_dists_labeled.npy"),
            dists_labeled.astype(np.float32))

    return combined


def score_expert_universal_normal_mahal_only(class_id, device):
    """
    Score UNIVERSAL_NORMAL using Mahalanobis distances only (no BCE, no labels).

    Since Phase 2 is skipped for UNIVERSAL_NORMAL, there is no val_labeled.pt.
    Instead, we score the val_normal.pt (pure normal logs) to get the normal
    distance distribution, then save:
      - val_scores.npy : mahal_norm values for val_normal logs (all label=0)
      - val_labels.npy : all zeros (all normal)
      - val_mahal_dists_normal.npy : raw distances for p99 normalization reference

    Step5 then uses p99 of val_scores.npy to set the threshold.
    """
    from transformers import BertForMaskedLM
    phase1_dir    = os.path.join(MODELS_DIR, f"expert_{class_id}_phase1")
    expert_dir    = os.path.join(MODELS_DIR, f"expert_{class_id}")
    val_norm_path = os.path.join(TRAINING_DATA, f"expert_{class_id}_val_normal.pt")
    mahal_path    = os.path.join(phase1_dir, "mahal_params.npz")

    if not os.path.exists(mahal_path):
        log.warning(f"  Expert {class_id} (UNIVERSAL_NORMAL): mahal_params.npz not found -- skipping.")
        return
    if not os.path.exists(val_norm_path):
        log.warning(f"  Expert {class_id} (UNIVERSAL_NORMAL): val_normal.pt not found -- skipping.")
        return

    log.info(f"  Expert {class_id} (UNIVERSAL_NORMAL) [Mahalanobis-only]: scoring val normal logs ...")
    params         = np.load(mahal_path)
    mu             = params["mu"]
    precision      = params["precision"]
    pca_components = params["pca_components"]
    pca_mean       = params["pca_mean"]

    # Use TRAIN p99 for normalization to avoid covariate shift.
    # Val/test normals have higher Mahal distances than train normals (temporal drift).
    # Normalizing by val p99 causes test normals to score even higher → high FPR.
    # Normalizing by train p99 anchors the scale to what the model actually learned.
    if "train_p99" in params:
        mahal_p99 = float(params["train_p99"][0])
        log.info(f"  Using train_p99={mahal_p99:.4f} for normalization (from mahal_params.npz)")
    else:
        # Fallback: compute from val normal distances (old behavior, less accurate)
        mahal_p99 = None
        log.warning(f"  train_p99 not in mahal_params.npz — will compute from val normals (old behavior)")

    MAHAL_BS = 256
    p1_model = BertForMaskedLM.from_pretrained(phase1_dir).to(device).eval()

    vn = torch.load(val_norm_path, weights_only=False)
    input_ids  = vn["input_ids"]
    attn_masks = vn["attention_masks"]
    N = len(input_ids)

    all_cls = []
    with torch.no_grad():
        for i in range(0, N, MAHAL_BS):
            ids_b  = input_ids[i:i+MAHAL_BS].to(device)
            mask_b = attn_masks[i:i+MAHAL_BS].to(device)
            out    = p1_model.bert(input_ids=ids_b, attention_mask=mask_b)
            all_cls.append(out.last_hidden_state[:, 0].cpu().numpy())
            if (i // MAHAL_BS + 1) % 20 == 0:
                log.info(f"    CLS {min(i+MAHAL_BS,N):,}/{N:,}")
    del p1_model; torch.cuda.empty_cache()

    emb_normal  = np.concatenate(all_cls, axis=0).astype(np.float32)
    z           = (emb_normal - pca_mean) @ pca_components.T
    z_c         = z - mu
    dists_normal = np.sqrt(np.einsum('ni,ij,nj->n', z_c, precision, z_c)).astype(np.float32)

    # If train_p99 not available, fall back to val p99
    if mahal_p99 is None:
        mahal_p99 = float(np.percentile(dists_normal, 99))
        log.warning(f"  Fallback: using val_normal p99={mahal_p99:.4f} for normalization")

    val_p99 = float(np.percentile(dists_normal, 99))
    log.info(f"  val_normal: N={N:,} | dist range=[{dists_normal.min():.3f},{dists_normal.max():.3f}]")
    log.info(f"  val p99={val_p99:.4f} | normalization p99={mahal_p99:.4f} (train-anchored)")

    # Normalize: mahal_norm = 1 - exp(-dist / train_p99) ∈ [0, 1]
    # Note: val/test normals will have mahal_norm > 0.63 if their distances > train_p99
    # This is expected (temporal drift) — calibration tau must account for this
    mahal_norm = (1.0 - np.exp(-dists_normal / max(mahal_p99, 1e-6))).astype(np.float32)

    # All val_normal logs are label=0 (normal)
    labels_arr = np.zeros(N, dtype=np.int32)

    os.makedirs(expert_dir, exist_ok=True)
    np.save(os.path.join(expert_dir, "val_scores.npy"),             mahal_norm)
    np.save(os.path.join(expert_dir, "val_labels.npy"),             labels_arr)
    np.save(os.path.join(expert_dir, "val_mahal_dists_normal.npy"), dists_normal)

    # Save train_p99 used for normalization so step5 and step6a use the same value
    np.save(os.path.join(expert_dir, "mahal_train_p99.npy"), np.array([mahal_p99], dtype=np.float32))

    log.info(f"  mahal_norm range=[{mahal_norm.min():.4f},{mahal_norm.max():.4f}]")
    log.info(f"  Saved val_scores.npy (mahal_norm), val_labels.npy, val_mahal_dists_normal.npy, mahal_train_p99.npy")


def score_expert(class_id, device, universal_id=None):
    expert_dir = os.path.join(MODELS_DIR, f"expert_{class_id}")
    val_path   = os.path.join(TRAINING_DATA, f"expert_{class_id}_val_labeled.pt")

    # Case 1: training_complete.flag
    flag_path = os.path.join(expert_dir, "training_complete.flag")
    if os.path.exists(flag_path):
        with open(flag_path) as f:
            reason = f.read().strip()
        if reason == "pure_anomaly":
            log.info(f"  Expert {class_id}: pure-anomaly (Tier 3) -- no scoring needed.")
            return
        if reason.startswith("phase2_skipped"):
            # UNIVERSAL_NORMAL Mahalanobis-only: score val_normal (no labeled val)
            if "universal_normal_mahal_only" in reason and universal_id == class_id:
                score_expert_universal_normal_mahal_only(class_id, device)
            else:
                score_expert_mahalanobis(class_id, device)
            return

    # Case 2: no model
    if not os.path.exists(os.path.join(expert_dir, "config.json")):
        log.warning(f"  Expert {class_id}: model not found -- skipping.")
        return

    # Case 3: no val data
    if not os.path.exists(val_path):
        log.warning(f"  Expert {class_id}: val_labeled.pt not found -- skipping.")
        return

    log.info(f"  Expert {class_id}: Focal Loss scoring ...")
    model = ExpertBertForClassification.from_pretrained(
        expert_dir).to(device).eval()

    val_data = torch.load(val_path, weights_only=False)
    line_ids = val_data.get("line_ids", None)

    ds = TensorDataset(
        val_data["input_ids"],
        val_data["attention_masks"],
        val_data["binary_labels"]
    )
    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=4)

    all_probs  = []
    all_labels = []
    with torch.no_grad():
        for ids, attn, labels in loader:
            ids, attn = ids.to(device), attn.to(device)
            out   = model(input_ids=ids, attention_mask=attn)
            probs = torch.sigmoid(out["logits"]).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy())

    probs_arr  = np.array(all_probs,  dtype=np.float32)
    labels_arr = np.array(all_labels, dtype=np.int32)

    np.save(os.path.join(expert_dir, "val_scores.npy"),  probs_arr)
    np.save(os.path.join(expert_dir, "val_labels.npy"),  labels_arr)
    if line_ids is not None:
        np.save(os.path.join(expert_dir, "val_line_ids.npy"),
                line_ids.numpy().astype(np.int64))
        log.info(f"  Saved val_line_ids.npy ({len(line_ids):,} line IDs)")

    n_anom = labels_arr.sum()
    n_norm = len(labels_arr) - n_anom
    log.info(f"  Expert {class_id}: {len(labels_arr):,} val samples | "
             f"normal={n_norm:,} | anomaly={n_anom:,} | "
             f"score range [{probs_arr.min():.4f}, {probs_arr.max():.4f}]")


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")

    if not os.path.exists(FINAL_GROUPS):
        raise FileNotFoundError(f"Required: {FINAL_GROUPS}")

    with open(FINAL_GROUPS) as f:
        groups = json.load(f)

    universal_id = groups["universal_class_id"]
    log.info(f"Scoring {len(groups['classes'])} experts ...")
    log.info(f"UNIVERSAL_NORMAL class_id={universal_id}")
    for cls in groups["classes"]:
        log.info(f"\n-- Expert {cls['class_id']}: {cls['class_name']} "
                 + ("[PURE-ANOMALY]" if cls.get("is_pure_anomaly") else "") + " --")
        score_expert(cls["class_id"], device, universal_id=universal_id)
        torch.cuda.empty_cache()

    log.info(f"\nStep 4C complete in {time.time()-t0:.1f}s")
    log.info("Next: python step5_calibrate.py")


if __name__ == "__main__":
    main()
