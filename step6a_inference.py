#!/usr/bin/env python3
"""
step6a_inference.py -- Batched inference on TEST SET ONLY.

Anomaly scoring: experts are binary classifiers trained with Focal Loss
(gamma=2, alpha=0.75). At inference, sigmoid(logits) gives an anomaly
probability score in [0,1]. No gate-score fusion -- the gate encodes
routing confidence (content domain), not anomaly likelihood.

UNIVERSAL_NORMAL: scored with sigmoid(logits) on ALL routed logs; tau
calibrated via one-class p99 of normal val scores.
Tier 3 PURE-ANOMALY: score=1.0 (gate routing = anomaly detection).
Specialists: sigmoid(logits) >= tau -> ANOMALY.

Supports single-GPU and multi-GPU (torchrun).
"""
import os, sys, json, logging, time
import torch
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# configs/ is in configs/
from configs.pipeline_config import (
    RAW_LOG, SPLIT_META, FINAL_GROUPS, MODELS_DIR,
    THRESHOLDS_JSON, SCORES_PT, DISTILBERT_PATH, BERT_PATH, MAX_SEQ_LEN,
    MAHAL_BATCH_SIZE, MULTI_GPU_INFERENCE
)

_distributed = "LOCAL_RANK" in os.environ
if _distributed:
    import torch.distributed as dist
    dist.init_process_group(backend="gloo")
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()
    rank       = dist.get_rank()
else:
    local_rank = 0; world_size = 1; rank = 0

is_main = (rank == 0)
torch.cuda.set_device(local_rank)
device = torch.device("cuda", local_rank)

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [STEP6A rank" + str(rank) + "] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
def log0(msg):
    if is_main: log.info(msg)

from transformers import (
    DistilBertModel, DistilBertTokenizer,
    BertPreTrainedModel, BertModel, BertForMaskedLM, BertTokenizer
)
import torch.nn as nn


class RouterGate(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = DistilBertModel.from_pretrained(DISTILBERT_PATH)
        self.dropout = torch.nn.Dropout(0.1)
        self.head    = torch.nn.Linear(self.encoder.config.hidden_size, 1)
    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids, attention_mask).last_hidden_state[:, 0]
        return self.head(self.dropout(h)).squeeze(-1)


class RouterSelector(torch.nn.Module):
    def __init__(self, K):
        super().__init__()
        self.encoder = DistilBertModel.from_pretrained(DISTILBERT_PATH)
        self.dropout = torch.nn.Dropout(0.1)
        self.head    = torch.nn.Linear(self.encoder.config.hidden_size, K)
    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids, attention_mask).last_hidden_state[:, 0]
        return self.head(self.dropout(h))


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


class MahalanobisScorer:
    def __init__(self, phase1_dir, device):
        params              = np.load(os.path.join(phase1_dir, "mahal_params.npz"))
        self.mu             = params["mu"]
        self.precision      = params["precision"]
        self.pca_components = params["pca_components"]
        self.pca_mean       = params["pca_mean"]
        self.model          = BertForMaskedLM.from_pretrained(
            phase1_dir).to(device).eval()
        self.device         = device
    def score(self, texts, tokenizer, batch_size=None):
        bs = batch_size or MAHAL_BATCH_SIZE
        all_cls = []
        N = len(texts)
        with torch.no_grad():
            for i in range(0, N, bs):
                batch = texts[i:i+bs]
                enc   = tokenizer(batch, padding="max_length", truncation=True,
                                  max_length=MAX_SEQ_LEN, return_tensors="pt")
                out   = self.model.bert(
                    input_ids=enc["input_ids"].to(self.device),
                    attention_mask=enc["attention_mask"].to(self.device))
                cls   = out.last_hidden_state[:, 0].cpu().numpy()
                all_cls.append(cls)
        embeddings = np.concatenate(all_cls, axis=0)
        z   = (embeddings - self.pca_mean) @ self.pca_components.T
        z_c = z - self.mu
        return np.sqrt(np.einsum('ni,ij,nj->n', z_c, self.precision, z_c)).astype(np.float32)


def main():
    t0 = time.time()
    if is_main: os.makedirs(os.path.dirname(SCORES_PT), exist_ok=True)
    log0(f"Device: {device} | world_size: {world_size}")
    log0("Scoring method: Focal-Loss binary classifier (sigmoid(logits) >= tau → ANOMALY)")

    for p in (SPLIT_META, FINAL_GROUPS, THRESHOLDS_JSON):
        if not os.path.exists(p): raise FileNotFoundError(f"Required: {p}")

    with open(SPLIT_META) as f: meta = json.load(f)
    VAL_END = meta["VAL_END"]

    with open(FINAL_GROUPS) as f: groups = json.load(f)
    universal_id = groups["universal_class_id"]
    specialists  = [c for c in groups["classes"] if c["class_id"] != universal_id]

    with open(THRESHOLDS_JSON) as f: thresholds = json.load(f)
    sr            = thresholds.get("soft_routing", {})
    tau_gate_low  = float(sr.get("tau_gate_low",  0.50))
    tau_gate_high = float(sr.get("tau_gate_high", 0.50))
    NOGATE_ABLATION = os.environ.get("NOGATE_ABLATION", "0") == "1"
    if NOGATE_ABLATION:
        log0("NO-GATE ABLATION: Symmetric routing — all logs go through selector only (no gate)")
    else:
        log0(f"Gate routing: tau_low={tau_gate_low} | tau_high={tau_gate_high} "
             f"({'binary' if tau_gate_low == tau_gate_high else 'three-zone'})")

    sel_map_path = os.path.join("training_data", "selector_label_map.json")
    idx_to_spec_id = {}
    if os.path.exists(sel_map_path):
        with open(sel_map_path) as f: sel_map = json.load(f)
        idx_to_spec_id = {int(k): int(v) for k, v in sel_map["label_to_class_id"].items()}

    # Load router models
    gate = None
    gate_path = os.path.join(MODELS_DIR, "router_gate", "pytorch_model.bin")
    if not NOGATE_ABLATION and os.path.exists(gate_path):
        log0("Loading router gate ...")
        gate = RouterGate().to(device).eval()
        gate.load_state_dict(torch.load(gate_path, map_location=device))
    elif NOGATE_ABLATION:
        log0("NO-GATE ABLATION: gate model not loaded (symmetric routing)")
    else:
        raise FileNotFoundError(f"Gate model not found: {gate_path}")

    selector = None
    sel_path  = os.path.join(MODELS_DIR, "router_selector", "pytorch_model.bin")
    sel_meta  = os.path.join(MODELS_DIR, "router_selector", "training_meta.json")
    if specialists and os.path.exists(sel_path):
        log0("Loading router selector ...")
        # Use num_specialists from training_meta.json if available —
        # final_groups.json may have been updated after selector was trained.
        if os.path.exists(sel_meta):
            with open(sel_meta) as f: _sm = json.load(f)
            n_sel = int(_sm.get("num_specialists", len(specialists)))
            log0(f"  Selector: using num_specialists={n_sel} from training_meta.json")
        else:
            n_sel = len(specialists)
        selector = RouterSelector(n_sel).to(device).eval()
        selector.load_state_dict(torch.load(sel_path, map_location=device))

    univ_mahal_scorer = None
    univ_mahal_p99    = None
    phase1_dir_univ   = os.path.join(MODELS_DIR, f"expert_{universal_id}_phase1")
    mahal_path_univ   = os.path.join(phase1_dir_univ, "mahal_params.npz")
    if os.path.exists(mahal_path_univ) and os.path.exists(os.path.join(phase1_dir_univ, "config.json")):
        univ_mahal_scorer = MahalanobisScorer(phase1_dir_univ, device)
        params_univ = np.load(mahal_path_univ)
        if "train_p99" in params_univ:
            univ_mahal_p99 = float(params_univ["train_p99"][0])
            log0(f"  UNIVERSAL_NORMAL Mahalanobis loaded | train_p99={univ_mahal_p99:.3f}")
        else:
            train_p99_path = os.path.join(MODELS_DIR, f"expert_{universal_id}", "mahal_train_p99.npy")
            if os.path.exists(train_p99_path):
                univ_mahal_p99 = float(np.load(train_p99_path)[0])
                log0(f"  UNIVERSAL_NORMAL Mahalanobis loaded | train_p99={univ_mahal_p99:.3f}")
            else:
                univ_mahal_normal_path = os.path.join(MODELS_DIR, f"expert_{universal_id}", "val_mahal_dists_normal.npy")
                if os.path.exists(univ_mahal_normal_path):
                    dists_normal = np.load(univ_mahal_normal_path)
                    univ_mahal_p99 = float(np.percentile(dists_normal, 99))
                    log0(f"  UNIVERSAL_NORMAL Mahalanobis loaded | val_p99={univ_mahal_p99:.3f}")
                else:
                    univ_mahal_p99 = 10.0
                    log0(f"  UNIVERSAL_NORMAL Mahalanobis loaded | p99=10.0 (fallback)")
    else:
        log0(f"  UNIVERSAL_NORMAL: no mahal_params.npz found -- Mahalanobis OOD detection disabled.")

    # Load BCE expert models (excluding UNIVERSAL_NORMAL)
    experts = {}
    for cls in groups["classes"]:
        cid        = cls["class_id"]
        is_pure    = cls.get("is_pure_anomaly", False)
        expert_dir = os.path.join(MODELS_DIR, f"expert_{cid}")
        flag_path  = os.path.join(expert_dir, "training_complete.flag")

        # UNIVERSAL_NORMAL: load BCE model if available (one-shot trained), else skip
        if cid == universal_id:
            if not os.path.exists(os.path.join(os.path.join(MODELS_DIR, f"expert_{cid}"), "config.json")):
                log0(f"  Expert {cid} (UNIVERSAL_NORMAL): no BCE model -- predict NORMAL")
                continue
            # else: fall through to load BCE model below

        if os.path.exists(flag_path):
            with open(flag_path) as f:
                reason = f.read().strip()
            if reason == "pure_anomaly":
                log0(f"  Expert {cid} ({cls['class_name']}): PURE-ANOMALY Tier 3 (score=1.0)")
                continue
            if reason.startswith("phase2_skipped"):
                continue  # handled by mahal_scorers

        if os.path.exists(os.path.join(expert_dir, "config.json")):
            experts[cid] = ExpertBertForClassification.from_pretrained(
                expert_dir).to(device).eval()
            tag = " [BORROW]" if is_pure else ""
            log0(f"  Expert {cid} ({cls['class_name']}){tag}: BCE loaded")

    # Mahalanobis scorers
    mahal_scorers = {}
    for cls in groups["classes"]:
        cid = cls["class_id"]
        if cid == universal_id: continue
        flag_path = os.path.join(MODELS_DIR, f"expert_{cid}", "training_complete.flag")
        if not os.path.exists(flag_path): continue
        with open(flag_path) as f:
            reason = f.read().strip()
        if not reason.startswith("phase2_skipped"): continue
        phase1_dir = os.path.join(MODELS_DIR, f"expert_{cid}_phase1")
        mahal_path = os.path.join(phase1_dir, "mahal_params.npz")
        if os.path.exists(mahal_path) and os.path.exists(os.path.join(phase1_dir, "config.json")):
            mahal_scorers[cid] = MahalanobisScorer(phase1_dir, device)
            log0(f"  Expert {cid} ({cls['class_name']}): Mahalanobis loaded")

    distil_tok = DistilBertTokenizer.from_pretrained(DISTILBERT_PATH)
    bert_tok   = BertTokenizer.from_pretrained(BERT_PATH)

    def extract_message_inference(content):
        return content

    # Load test data
    log0(f"\nLoading TEST data (LineId > {VAL_END:,}) ...")
    rows = []
    with open(RAW_LOG, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, start=1):
            if i <= VAL_END: continue
            line = line.rstrip("\n")
            if not line.strip(): continue
            parts = line.split(None, 1)
            rows.append((i, parts[0], parts[1] if len(parts) > 1 else ""))

    df = pd.DataFrame(rows, columns=["LineId", "Label", "Content"])
    df["true_label"] = (df["Label"] != "-").astype(int)
    df["Content"] = df["Content"].apply(extract_message_inference)
    texts       = df["Content"].tolist()
    true_labels = df["true_label"].values
    line_ids    = df["LineId"].values
    N           = len(texts)
    log0(f"Test: {N:,} lines | anomalies: {true_labels.sum():,} ({100*true_labels.mean():.2f}%)")

    # Partition across ranks
    chunk_size  = (N + world_size - 1) // world_size
    local_start = rank * chunk_size
    local_end   = min(local_start + chunk_size, N)
    local_texts  = texts[local_start:local_end]
    local_labels = true_labels[local_start:local_end]
    local_ids    = line_ids[local_start:local_end]
    local_N      = len(local_texts)
    log.info(f"  Rank {rank}: [{local_start}, {local_end}) -- {local_N} logs")

    fused_scores     = np.zeros(local_N, dtype=np.float32)
    routed_class     = np.full(local_N, universal_id, dtype=np.int32)
    predictions      = np.zeros(local_N, dtype=np.int32)   # default: NORMAL
    gate_probs_local = np.zeros(local_N, dtype=np.float32)
    INFER_BATCH      = 128

    if NOGATE_ABLATION:
        # ── NO-GATE ABLATION: skip gate entirely, route ALL logs via selector ──
        log.info(f"  Rank {rank}: Step 1/3 SKIPPED (no-gate ablation)")
        # All logs go to selector — no confident-normal early exit
        confident_normal_mask     = np.zeros(local_N, dtype=bool)
        uncertain_mask            = np.zeros(local_N, dtype=bool)
        confident_specialist_mask = np.ones(local_N, dtype=bool)   # treat all as "needs selector"
        needs_selector_mask       = np.ones(local_N, dtype=bool)
        log.info(f"  Rank {rank}: NO-GATE — all {local_N:,} logs sent to selector")
    else:
        # Step 1: Gate routing (standard path)
        log.info(f"  Rank {rank}: Step 1/3 Gate routing ...")
        for i in range(0, local_N, INFER_BATCH):
            batch = local_texts[i:i+INFER_BATCH]
            enc   = distil_tok(batch, padding="max_length", truncation=True,
                               max_length=MAX_SEQ_LEN, return_tensors="pt")
            with torch.no_grad():
                probs = torch.sigmoid(gate(enc["input_ids"].to(device),
                                           enc["attention_mask"].to(device))).cpu().numpy()
            gate_probs_local[i:i+len(batch)] = probs
            if (i // INFER_BATCH + 1) % 50 == 0:
                log.info(f"    Rank {rank} Gate: {min(i+INFER_BATCH, local_N):,}/{local_N:,}")
        confident_normal_mask     = gate_probs_local < tau_gate_low
        uncertain_mask            = (gate_probs_local >= tau_gate_low) & (gate_probs_local < tau_gate_high)
        confident_specialist_mask = gate_probs_local >= tau_gate_high
        needs_selector_mask       = uncertain_mask | confident_specialist_mask
        log.info(f"  Rank {rank}: conf-normal={confident_normal_mask.sum():,} | "
                 f"uncertain={uncertain_mask.sum():,} | conf-spec={confident_specialist_mask.sum():,}")

    # Step 2: Selector routing (runs for ALL logs in no-gate mode)
    if selector is not None and needs_selector_mask.sum() > 0:
        log.info(f"  Rank {rank}: Step 2/3 Selector routing ...")
        sel_indices = np.where(needs_selector_mask)[0]
        for i in range(0, len(sel_indices), INFER_BATCH):
            batch_idx   = sel_indices[i:i+INFER_BATCH]
            batch_texts = [local_texts[j] for j in batch_idx]
            enc = distil_tok(batch_texts, padding="max_length", truncation=True,
                             max_length=MAX_SEQ_LEN, return_tensors="pt")
            with torch.no_grad():
                preds = selector(enc["input_ids"].to(device),
                                 enc["attention_mask"].to(device)).argmax(dim=1).cpu().numpy()
            for orig_idx, pred_label in zip(batch_idx, preds):
                routed_class[orig_idx] = idx_to_spec_id.get(int(pred_label), universal_id)
    elif needs_selector_mask.sum() > 0 and specialists:
        routed_class[needs_selector_mask] = specialists[0]["class_id"]

    # Step 3: Expert scoring (Focal-Loss binary classifiers)
    log.info(f"  Rank {rank}: Step 3/3 Expert scoring (Focal-Loss sigmoid threshold) ...")

    for cls in groups["classes"]:
        cid     = cls["class_id"]
        is_pure = cls.get("is_pure_anomaly", False)

        _univ_w_gate = float(thresholds.get(str(universal_id), {}).get("w_gate", 0.0))

        if cid == universal_id and univ_mahal_scorer is not None and universal_id not in experts:
            indices = np.where(routed_class == cid)[0]
            if len(indices) == 0: continue
            tau_e = float(thresholds.get(str(cid), {}).get("tau", 5.0))
            expert_texts = [local_texts[j] for j in indices]
            log.info(f"  Rank {rank}: UNIVERSAL_NORMAL [Mahalanobis ONLY]: "
                     f"{len(indices):,} logs | tau={tau_e:.4f}")
            mahal_raw  = univ_mahal_scorer.score(expert_texts, bert_tok)
            mahal_norm = (1.0 - np.exp(-mahal_raw / max(univ_mahal_p99, 1e-6))).astype(np.float32)
            fused_scores[indices]  = mahal_norm
            predictions[indices]   = (mahal_norm >= tau_e).astype(np.int32)
            n_flagged = int(predictions[indices].sum())
            log.info(f"  Rank {rank}: UNIVERSAL_NORMAL flagged={n_flagged:,} | "
                     f"mahal_norm range=[{mahal_norm.min():.4f},{mahal_norm.max():.4f}]")
            continue

        if cid == universal_id and universal_id in experts:
            indices = np.where(routed_class == cid)[0]
            log.info(f"  Rank {rank}: UNIVERSAL_NORMAL [BCE+Mahal]: {len(indices):,} logs")
        else:
            indices = np.where(
                (confident_specialist_mask | uncertain_mask) & (routed_class == cid)
            )[0]

        if len(indices) == 0: continue

        # Tier 3 PURE-ANOMALY (no BCE model): score=1.0
        if is_pure and cid not in experts and cid not in mahal_scorers:
            fused_scores[indices] = 1.0
            predictions[indices]  = 1
            log.info(f"  Rank {rank} Expert {cid} ({cls['class_name']}) [PURE-ANOMALY Tier 3]: "
                     f"{len(indices):,} -> ALL ANOMALY")
            continue

        # Mahalanobis (phase2-skipped non-universal)
        if cid in mahal_scorers:
            tau_e = float(thresholds.get(str(cid), {}).get("tau", 5.0))
            expert_texts = [local_texts[j] for j in indices]
            raw_scores   = mahal_scorers[cid].score(expert_texts, bert_tok)
            fused_scores[indices] = raw_scores
            predictions[indices]  = (raw_scores >= tau_e).astype(np.int32)
            log.info(f"  Rank {rank} Expert {cid} ({cls['class_name']}) [Mahalanobis]: "
                     f"{len(indices):,} | tau={tau_e:.4f}")
            continue

        # BCE expert: sigmoid(logits) >= tau -> ANOMALY
        if cid not in experts:
            log.warning(f"  Rank {rank} Expert {cid}: not loaded -- skipping {len(indices):,}")
            continue

        tau_e = float(thresholds.get(str(cid), {}).get("tau", 0.5))
        expert_texts = [local_texts[j] for j in indices]
        all_probs = []
        for i in range(0, len(expert_texts), INFER_BATCH):
            batch = expert_texts[i:i+INFER_BATCH]
            enc   = bert_tok(batch, padding="max_length", truncation=True,
                             max_length=MAX_SEQ_LEN, return_tensors="pt")
            with torch.no_grad():
                out   = experts[cid](input_ids=enc["input_ids"].to(device),
                                     attention_mask=enc["attention_mask"].to(device))
                probs = torch.sigmoid(out["logits"]).cpu().numpy()
            all_probs.extend(probs)
        focal_scores_arr = np.array(all_probs, dtype=np.float32)

        if cid == universal_id:
            eps = 1e-6
            if _univ_w_gate > 0.0:
                bce_logit  = np.log((focal_scores_arr + eps) / (1 - focal_scores_arr + eps))
                gate_probs_indices = gate_probs_local[indices]
                gate_logit = np.log((gate_probs_indices + eps) / (1 - gate_probs_indices + eps))
                fused_logit = bce_logit + _univ_w_gate * gate_logit
                final_scores = (1.0 / (1.0 + np.exp(-fused_logit))).astype(np.float32)
                log.info(f"  Rank {rank} Expert {cid} (UNIVERSAL_NORMAL) [Gate-BCE fusion w={_univ_w_gate:.2f}]: "
                         f"{len(indices):,} | tau={tau_e:.4f}")
            elif univ_mahal_scorer is not None:
                mahal_raw = univ_mahal_scorer.score(expert_texts, bert_tok)
                mahal_norm = (1.0 - np.exp(-mahal_raw / max(univ_mahal_p99, 1e-6))).astype(np.float32)
                final_scores = np.maximum(focal_scores_arr, mahal_norm)
                log.info(f"  Rank {rank} Expert {cid} (UNIVERSAL_NORMAL) [Focal+Mahal]: "
                         f"{len(indices):,} | tau={tau_e:.4f}")
            else:
                final_scores = focal_scores_arr
                log.info(f"  Rank {rank} Expert {cid} (UNIVERSAL_NORMAL) [BCE only]: "
                         f"{len(indices):,} | tau={tau_e:.4f}")
        else:
            final_scores = focal_scores_arr

        fused_scores[indices] = final_scores
        predictions[indices]  = (final_scores >= tau_e).astype(np.int32)
        tag = " [BORROW]" if is_pure else (" [UNIVERSAL_NORMAL]" if cid == universal_id else "")
        log.info(f"  Rank {rank} Expert {cid} ({cls['class_name']}){tag} [BCE]: "
                 f"{len(indices):,} | tau={tau_e:.4f} | "
                 f"flagged={predictions[indices].sum():,} | TN={int((predictions[indices]==0).sum())}")

    # Gather results on rank 0
    local_result = {
        "fused_scores": fused_scores, "predictions":  predictions,
        "routed_class": routed_class, "true_labels":  local_labels,
        "line_ids":     local_ids,    "gate_probs":   gate_probs_local,
        "start":        local_start,  "end":          local_end,
    }

    if _distributed:
        if is_main:
            all_results = [None] * world_size
            dist.gather_object(local_result, all_results, dst=0)
        else:
            dist.gather_object(local_result, None, dst=0)
        dist.barrier()
    else:
        all_results = [local_result]

    if is_main:
        full_scores = np.zeros(N, dtype=np.float32)
        full_preds  = np.zeros(N, dtype=np.int32)
        full_routed = np.full(N, universal_id, dtype=np.int32)
        full_labels = np.zeros(N, dtype=np.int32)
        full_ids    = np.zeros(N, dtype=np.int64)
        full_gprobs = np.zeros(N, dtype=np.float32)
        for r in all_results:
            s, e = r["start"], r["end"]
            full_scores[s:e] = r["fused_scores"]
            full_preds[s:e]  = r["predictions"]
            full_routed[s:e] = r["routed_class"]
            full_labels[s:e] = r["true_labels"]
            full_ids[s:e]    = r["line_ids"]
            full_gprobs[s:e] = r["gate_probs"]
        torch.save({
            "fused_scores": full_scores, "true_labels":  full_labels,
            "routed_class": full_routed, "predictions":  full_preds,
            "line_ids":     full_ids,    "gate_probs":   full_gprobs,
        }, SCORES_PT)
        log0(f"\nSaved {SCORES_PT}")
        log0(f"Step 6A complete in {time.time()-t0:.1f}s")

    if _distributed:
        dist.destroy_process_group()


if __name__ == "__main__": main()
