#!/usr/bin/env python3
"""
step4b_train_expert.py -- Two-phase expert training (BERT, DDP).

Launch: torchrun --standalone --nproc_per_node=4 step4b_train_expert.py --class_id N
"""
import os, sys, json, argparse, logging, time
from datetime import timedelta
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset, DistributedSampler
from torch.optim import AdamW
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# configs/ is in the same directory
from configs.pipeline_config import (
    BERT_PATH, TRAINING_DATA, MODELS_DIR, FINAL_GROUPS,
    P1_EPOCHS, P1_LR, P1_BATCH_SIZE, P1_WARMUP_RATIO, P1_WEIGHT_DECAY, P1_PATIENCE,
    P2_EPOCHS, P2_LR, P2_BATCH_SIZE, P2_WARMUP_RATIO, P2_WEIGHT_DECAY, P2_PATIENCE,
    P2_FREEZE_LAYERS, GRAD_CLIP, MAHAL_N_COMPONENTS, MAHAL_BATCH_SIZE
)

dist.init_process_group(backend="gloo")
local_rank = int(os.environ["LOCAL_RANK"])
world_size = dist.get_world_size()
rank       = dist.get_rank()
is_main    = (rank == 0)
torch.cuda.set_device(local_rank)
device = torch.device("cuda", local_rank)

logging.basicConfig(level=logging.INFO,
    format=f"%(asctime)s [STEP4B rank{rank}] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
def log0(msg):
    if is_main: log.info(msg)

from transformers import BertPreTrainedModel, BertModel

class ExpertBertForClassification(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.bert       = BertModel(config, add_pooling_layer=False)
        self.dropout    = torch.nn.Dropout(config.hidden_dropout_prob)
        self.classifier = torch.nn.Linear(config.hidden_size, 1)
        self.post_init()
    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        out    = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls    = self.dropout(out.last_hidden_state[:, 0])
        logits = self.classifier(cls).squeeze(-1)
        loss   = torch.nn.BCEWithLogitsLoss()(logits, labels) if labels is not None else None
        return {"loss": loss, "logits": logits}

def make_loader(ds, sampler, bs):
    return DataLoader(ds, sampler=sampler, batch_size=bs, num_workers=4, pin_memory=True)

def broadcast_stop(patience, limit):
    stop = torch.zeros(1, device=device)
    if is_main and patience >= limit: stop.fill_(1)
    dist.broadcast(stop, src=0)
    return stop.item() > 0

def write_completion_flag(class_id, reason):
    expert_dir = os.path.join(MODELS_DIR, f"expert_{class_id}")
    os.makedirs(expert_dir, exist_ok=True)
    with open(os.path.join(expert_dir, "training_complete.flag"), "w") as f:
        f.write(reason)


def train_phase1(class_id):
    from transformers import BertForMaskedLM, get_linear_schedule_with_warmup
    log0(f"\n{'='*62}\n  PHASE 1 -- Self-Supervised MLM (Normal Logs Only)\n{'='*62}")
    train_data = torch.load(os.path.join(TRAINING_DATA, f"expert_{class_id}_train_normal.pt"), weights_only=False)
    val_data   = torch.load(os.path.join(TRAINING_DATA, f"expert_{class_id}_val_normal.pt"),   weights_only=False)
    train_ds = TensorDataset(train_data["masked_ids"], train_data["attention_masks"], train_data["mlm_labels"])
    val_ds   = TensorDataset(val_data["masked_ids"],   val_data["attention_masks"],   val_data["mlm_labels"])
    log0(f"  Train: {len(train_ds):,} | Val: {len(val_ds):,}")
    train_sampler = DistributedSampler(train_ds, world_size, rank, shuffle=True)
    val_sampler   = DistributedSampler(val_ds,   world_size, rank, shuffle=False)
    train_loader  = make_loader(train_ds, train_sampler, P1_BATCH_SIZE)
    val_loader    = make_loader(val_ds,   val_sampler,   P1_BATCH_SIZE * 2)
    model = BertForMaskedLM.from_pretrained(BERT_PATH).to(device)
    model = DDP(model, device_ids=[local_rank])
    optimizer = AdamW(model.parameters(), lr=P1_LR, weight_decay=P1_WEIGHT_DECAY)
    total_steps  = len(train_loader) * P1_EPOCHS
    warmup_steps = int(P1_WARMUP_RATIO * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    best_val_loss = float("inf"); best_state = None; patience = 0
    REPORT_EVERY = max(1, len(train_loader) // 5)
    for epoch in range(1, P1_EPOCHS + 1):
        train_sampler.set_epoch(epoch)
        model.train()
        tl = torch.zeros(1, device=device); nb = torch.zeros(1, device=device)
        for batch_idx, (m_ids, attn, mlm_lbl) in enumerate(train_loader):
            m_ids, attn, mlm_lbl = m_ids.to(device), attn.to(device), mlm_lbl.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(input_ids=m_ids, attention_mask=attn, labels=mlm_lbl)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step(); scheduler.step()
            tl += out.loss.detach(); nb += 1
            if is_main and (batch_idx + 1) % REPORT_EVERY == 0:
                log0(f"  P1 Epoch {epoch}/{P1_EPOCHS} | batch {batch_idx+1}/{len(train_loader)} | loss={out.loss.item():.4f}")
        model.eval()
        vl = torch.zeros(1, device=device); vb = torch.zeros(1, device=device)
        with torch.no_grad():
            for m_ids, attn, mlm_lbl in val_loader:
                m_ids, attn, mlm_lbl = m_ids.to(device), attn.to(device), mlm_lbl.to(device)
                out = model(input_ids=m_ids, attention_mask=attn, labels=mlm_lbl)
                vl += out.loss.detach(); vb += 1
        for t in (tl, nb, vl, vb): dist.all_reduce(t, op=dist.ReduceOp.SUM)
        if is_main:
            avg_v = (vl / vb).item()
            log0(f"  P1 Epoch {epoch}/{P1_EPOCHS} | val_loss={avg_v:.4f}")
            if avg_v < best_val_loss:
                best_val_loss = avg_v
                best_state = {k: v.detach().cpu() for k, v in model.module.state_dict().items()}
                patience = 0
            else:
                patience += 1
        if broadcast_stop(patience, P1_PATIENCE): log0(f"  Early stop P1 epoch {epoch}"); break
    dist.barrier()
    phase1_dir = os.path.join(MODELS_DIR, f"expert_{class_id}_phase1")
    if is_main:
        os.makedirs(phase1_dir, exist_ok=True)
        if best_state is None:
            best_state = {k: v.detach().cpu() for k, v in model.module.state_dict().items()}
        model.module.load_state_dict(best_state)
        model.module.save_pretrained(phase1_dir)
        log0(f"  Phase 1 saved to {phase1_dir}")
    dist.barrier()
    return phase1_dir


def extract_mahalanobis_params(class_id, phase1_dir, train_data):
    """
    This code block is for future work. This is not in the FAME paper scope.
    Extract Mahalanobis parameters from Phase 1 BERT CLS embeddings on normal training logs.

    Called on rank 0 only, after Phase 1 training completes for UNIVERSAL_NORMAL.
    Uses the original (unmasked) input_ids from the normal training set to get
    clean CLS embeddings — not the masked versions used for MLM training.

    Steps:
      1. Extract CLS embeddings from all normal train logs using Phase 1 BERT
      2. PCA: reduce 768-dim embeddings to MAHAL_N_COMPONENTS (default 64)
      3. Fit mean (mu) and precision matrix on PCA-projected embeddings
      4. Save mahal_params.npz to phase1_dir for use in step4c and step6a

    Saves: models/expert_{class_id}_phase1/mahal_params.npz
      Keys: mu, precision, pca_components, pca_mean
    """
    from transformers import BertForMaskedLM
    from sklearn.decomposition import PCA
    log.info(f"\n  [MAHALANOBIS] Extracting CLS embeddings for UNIVERSAL_NORMAL ...")
    mahal_path = os.path.join(phase1_dir, "mahal_params.npz")
    if os.path.exists(mahal_path):
        log.info(f"  mahal_params.npz already exists at {phase1_dir} -- skipping.")
        return

    p1_model = BertForMaskedLM.from_pretrained(phase1_dir).to(device).eval()

    # Use unmasked input_ids (original tokens) for clean CLS embeddings
    # train_data["input_ids"] = original unmasked tokens (from build_normal_pt in step4a)
    input_ids  = train_data["input_ids"]
    attn_masks = train_data["attention_masks"]
    N          = len(input_ids)

    all_cls = []
    with torch.no_grad():
        for i in range(0, N, MAHAL_BATCH_SIZE):
            ids_b  = input_ids[i:i+MAHAL_BATCH_SIZE].to(device)
            mask_b = attn_masks[i:i+MAHAL_BATCH_SIZE].to(device)
            out    = p1_model.bert(input_ids=ids_b, attention_mask=mask_b)
            cls    = out.last_hidden_state[:, 0].cpu().numpy()
            all_cls.append(cls)
            if (i // MAHAL_BATCH_SIZE + 1) % 50 == 0:
                log.info(f"    CLS extraction: {min(i+MAHAL_BATCH_SIZE, N):,}/{N:,}")
    del p1_model
    torch.cuda.empty_cache()

    embeddings = np.concatenate(all_cls, axis=0).astype(np.float32)
    log.info(f"  CLS embeddings: {embeddings.shape} (N={N}, dim=768)")

    # PCA dimensionality reduction: 768 -> MAHAL_N_COMPONENTS
    n_components = min(MAHAL_N_COMPONENTS, embeddings.shape[0] - 1, embeddings.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    z   = pca.fit_transform(embeddings).astype(np.float32)
    log.info(f"  PCA: {embeddings.shape[1]} -> {n_components} components | "
             f"explained variance: {pca.explained_variance_ratio_.sum():.3f}")

    # Fit Mahalanobis parameters: mean and precision matrix (inverse covariance)
    mu        = z.mean(axis=0).astype(np.float32)
    z_c       = z - mu
    cov       = (z_c.T @ z_c) / max(len(z_c) - 1, 1)
    # Regularize covariance for numerical stability (prevent singular matrix)
    cov      += np.eye(n_components, dtype=np.float32) * 1e-6
    precision = np.linalg.inv(cov).astype(np.float32)

    np.savez(mahal_path,
             mu=mu,
             precision=precision,
             pca_components=pca.components_.astype(np.float32),
             pca_mean=pca.mean_.astype(np.float32))
    log.info(f"  Mahalanobis params saved to {mahal_path}")
    log.info(f"  mu.shape={mu.shape} | precision.shape={precision.shape}")

    # Sanity check: compute distances on training embeddings (should be ~chi-squared distributed)
    z_c_check = z - mu
    dists = np.sqrt(np.einsum('ni,ij,nj->n', z_c_check, precision, z_c_check))
    log.info(f"  Train Mahal distances: mean={dists.mean():.3f} | p50={np.percentile(dists,50):.3f} | "
             f"p95={np.percentile(dists,95):.3f} | p99={np.percentile(dists,99):.3f}")


TINY_DATASET_THRESHOLD = 4000
TINY_BATCH_SIZE = 8


def train_phase2(class_id, phase1_dir, is_universal=False):
    from transformers import BertForMaskedLM, get_linear_schedule_with_warmup
    log0(f"\n{'='*62}\n  PHASE 2 -- Supervised Binary Classification\n{'='*62}")
    train_data = torch.load(os.path.join(TRAINING_DATA, f"expert_{class_id}_train_labeled.pt"), weights_only=False)
    val_data   = torch.load(os.path.join(TRAINING_DATA, f"expert_{class_id}_val_labeled.pt"),   weights_only=False)
    train_ds = TensorDataset(train_data["input_ids"], train_data["attention_masks"], train_data["binary_labels"])
    val_ds   = TensorDataset(val_data["input_ids"],   val_data["attention_masks"],   val_data["binary_labels"])
    n_anom = int(train_data["binary_labels"].sum().item())
    n_norm = len(train_ds) - n_anom
    log0(f"  Train: {len(train_ds):,} | normal={n_norm:,} | anomaly={n_anom:,}")

    tiny_mode = (len(train_ds) <= TINY_DATASET_THRESHOLD)
    if tiny_mode:
        log0(f"  [TINY-DATASET MODE] {len(train_ds)} samples <= {TINY_DATASET_THRESHOLD} threshold.")
        log0(f"  Training on rank 0 only with batch_size={TINY_BATCH_SIZE} for more gradient steps.")

    pos_weight_val = n_norm / max(n_anom, 1) if n_anom > 0 else 1.0

    if tiny_mode:
        if is_main:
            _p2_gen = torch.Generator(); _p2_gen.manual_seed(int(os.environ.get("PIPELINE_SEED", "0")) + 3 + class_id)
            train_loader = DataLoader(train_ds, batch_size=TINY_BATCH_SIZE,
                                      shuffle=True, generator=_p2_gen, num_workers=0, pin_memory=True,
                                      drop_last=False)
            val_loader   = DataLoader(val_ds,   batch_size=TINY_BATCH_SIZE * 2,
                                      shuffle=False, num_workers=0, pin_memory=True)
        else:
            train_loader = []
            val_loader   = []
    else:
        train_sampler = DistributedSampler(train_ds, world_size, rank, shuffle=True)
        val_sampler   = DistributedSampler(val_ds,   world_size, rank, shuffle=False)
        train_loader  = make_loader(train_ds, train_sampler, P2_BATCH_SIZE)
        val_loader    = make_loader(val_ds,   val_sampler,   P2_BATCH_SIZE * 2)
    model = ExpertBertForClassification.from_pretrained(BERT_PATH)
    if phase1_dir and os.path.exists(os.path.join(phase1_dir, "config.json")):
        p1_model = BertForMaskedLM.from_pretrained(phase1_dir)
        model.bert.load_state_dict(p1_model.bert.state_dict())
        del p1_model
        log0(f"  Loaded Phase 1 BERT weights from {phase1_dir}")
    else:
        log0("  Using base BERT weights (no Phase 1 -- BORROW path)")
    for p in model.bert.embeddings.parameters(): p.requires_grad = False
    for i in range(P2_FREEZE_LAYERS):
        for p in model.bert.encoder.layer[i].parameters(): p.requires_grad = False
    model = model.to(device)
    expert_dir = os.path.join(MODELS_DIR, f"expert_{class_id}")

    if tiny_mode:
        if is_main:
            from itertools import cycle as _cycle
            FOCAL_GAMMA = 2.0
            FOCAL_ALPHA = 0.75   # 75% weight to anomaly (positive) class

            def focal_loss(logits, targets, gamma=FOCAL_GAMMA, alpha=FOCAL_ALPHA):
                bce     = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, targets, reduction="none")
                p_t     = torch.exp(-bce)
                alpha_t = targets * alpha + (1 - targets) * (1 - alpha)
                return (alpha_t * (1 - p_t) ** gamma * bce).mean()

            FIXED_STEPS           = 500
            EVAL_EVERY            = 50
            REPORT_EVERY          = 50
            TINY_PATIENCE         = 10
            MIN_STEPS_BEFORE_STOP = 200

            warmup_steps_tiny = int(P2_WARMUP_RATIO * FIXED_STEPS)
            optimizer_tiny = AdamW([p for p in model.parameters() if p.requires_grad],
                                   lr=P2_LR, weight_decay=P2_WEIGHT_DECAY)
            scheduler_tiny = get_linear_schedule_with_warmup(
                optimizer_tiny, warmup_steps_tiny, FIXED_STEPS)

            log0(f"  Fixed-step training: {FIXED_STEPS} steps | eval every {EVAL_EVERY} | "
                 f"AUROC stopping (patience={TINY_PATIENCE}, min={MIN_STEPS_BEFORE_STOP}) | "
                 f"Focal Loss (gamma={FOCAL_GAMMA}, alpha={FOCAL_ALPHA})")

            from sklearn.metrics import roc_auc_score as _roc_auc_tiny
            best_metric = 0.0; best_state = None; patience = 0
            data_iter = _cycle(train_loader)

            model.train()
            for step in range(1, FIXED_STEPS + 1):
                ids, attn, labels = next(data_iter)
                ids, attn, labels = ids.to(device), attn.to(device), labels.to(device)
                optimizer_tiny.zero_grad(set_to_none=True)
                out  = model(input_ids=ids, attention_mask=attn)
                loss = focal_loss(out["logits"], labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer_tiny.step(); scheduler_tiny.step()

                if step % REPORT_EVERY == 0:
                    log.info(f"  Step {step}/{FIXED_STEPS} | loss={loss.item():.4f}")

                if step % EVAL_EVERY == 0:
                    model.eval()
                    all_probs_v = []; all_lbls_v = []
                    with torch.no_grad():
                        for ids_v, attn_v, labels_v in val_loader:
                            ids_v, attn_v = ids_v.to(device), attn_v.to(device)
                            out_v  = model(input_ids=ids_v, attention_mask=attn_v)
                            probs_v = torch.sigmoid(out_v["logits"]).cpu().numpy()
                            all_probs_v.extend(probs_v)
                            all_lbls_v.extend(labels_v.numpy())
                    import numpy as _np_t
                    probs_arr = _np_t.array(all_probs_v); lbls_arr = _np_t.array(all_lbls_v)
                    try:
                        auroc_v = float(_roc_auc_tiny(lbls_arr, probs_arr)) if lbls_arr.sum() > 0 else 0.5
                    except Exception: auroc_v = 0.5
                    preds_v = (probs_arr >= 0.5).astype(int)
                    tp_v = float(((preds_v==1)&(lbls_arr==1)).sum())
                    fp_v = float(((preds_v==1)&(lbls_arr==0)).sum())
                    fn_v = float(((preds_v==0)&(lbls_arr==1)).sum())
                    prec_v = tp_v/(tp_v+fp_v+1e-8); rec_v = tp_v/(tp_v+fn_v+1e-8)
                    f1_v = 2*prec_v*rec_v/(prec_v+rec_v+1e-8)
                    log.info(f"  Step {step}/{FIXED_STEPS} [EVAL] "
                             f"AUROC={auroc_v:.4f} F1={f1_v:.4f} prec={prec_v:.4f} rec={rec_v:.4f}")

                    if auroc_v > best_metric:
                        best_metric = auroc_v
                        best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                        patience = 0
                    else:
                        patience += 1

                    if patience >= TINY_PATIENCE and step >= MIN_STEPS_BEFORE_STOP:
                        log.info(f"  Early stop at step {step} (AUROC patience={TINY_PATIENCE})")
                        break

                    model.train()

            # Save model on rank 0
            if best_state is None:
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            model.load_state_dict(best_state)
            os.makedirs(expert_dir, exist_ok=True)
            model.save_pretrained(expert_dir)
            with open(os.path.join(expert_dir, "training_meta.json"), "w") as f:
                json.dump({"class_id": class_id, "best_val_auroc": best_metric,
                           "phase1_dir": phase1_dir, "p2_freeze_layers": P2_FREEZE_LAYERS,
                           "tiny_mode": True, "tiny_batch_size": TINY_BATCH_SIZE}, f, indent=2)
            log.info(f"  Phase 2 saved to {expert_dir} | best AUROC={best_metric:.4f} [TINY-DATASET MODE]")

        dist.barrier()

    else:
        FOCAL_GAMMA = 2.0
        FOCAL_ALPHA = 0.75   # consistent with tiny-mode path

        def focal_loss_ddp(logits, targets):
            bce     = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, targets, reduction="none")
            p_t     = torch.exp(-bce)
            alpha_t = targets * FOCAL_ALPHA + (1 - targets) * (1 - FOCAL_ALPHA)
            return (alpha_t * (1 - p_t) ** FOCAL_GAMMA * bce).mean()

        model = DDP(model, device_ids=[local_rank])
        optimizer = AdamW([p for p in model.parameters() if p.requires_grad],
                          lr=P2_LR, weight_decay=P2_WEIGHT_DECAY)
        total_steps  = len(train_loader) * P2_EPOCHS
        warmup_steps = int(P2_WARMUP_RATIO * total_steps)
        scheduler    = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        best_f1 = 0.0; best_state = None; patience = 0
        REPORT_EVERY = max(1, len(train_loader) // 5)
        log0(f"  Focal Loss (gamma={FOCAL_GAMMA}, alpha={FOCAL_ALPHA})")
        for epoch in range(1, P2_EPOCHS + 1):
            train_sampler.set_epoch(epoch)
            model.train()
            tl = torch.zeros(1, device=device); nb = torch.zeros(1, device=device)
            for batch_idx, (ids, attn, labels) in enumerate(train_loader):
                ids, attn, labels = ids.to(device), attn.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                out  = model(input_ids=ids, attention_mask=attn)
                loss = focal_loss_ddp(out["logits"], labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step(); scheduler.step()
                tl += loss.detach(); nb += 1
                if is_main and (batch_idx + 1) % REPORT_EVERY == 0:
                    log0(f"  P2 Epoch {epoch}/{P2_EPOCHS} | batch {batch_idx+1}/{len(train_loader)} | loss={loss.item():.4f}")
            model.eval()
            all_logits_local = []
            all_labels_local = []
            tp = torch.zeros(1, device=device); fp = torch.zeros(1, device=device)
            fn = torch.zeros(1, device=device)
            with torch.no_grad():
                for ids, attn, labels in val_loader:
                    ids, attn, labels = ids.to(device), attn.to(device), labels.to(device)
                    out   = model(input_ids=ids, attention_mask=attn)
                    probs = torch.sigmoid(out["logits"])
                    preds = (probs >= 0.5).long()
                    lbls  = labels.long()
                    tp += ((preds==1)&(lbls==1)).sum().float()
                    fp += ((preds==1)&(lbls==0)).sum().float()
                    fn += ((preds==0)&(lbls==1)).sum().float()
                    all_logits_local.append(probs.cpu())
                    all_labels_local.append(lbls.cpu())
            for t in (tl, nb, tp, fp, fn): dist.all_reduce(t, op=dist.ReduceOp.SUM)
            if is_main:
                from sklearn.metrics import roc_auc_score as _roc_auc
                prec = (tp/(tp+fp+1e-8)).item(); rec = (tp/(tp+fn+1e-8)).item()
                f1   = 2*prec*rec/(prec+rec+1e-8)
                _probs_np = torch.cat(all_logits_local).numpy()
                _lbls_np  = torch.cat(all_labels_local).numpy()
                try:
                    auroc = float(_roc_auc(_lbls_np, _probs_np)) if _lbls_np.sum() > 0 else 0.5
                except Exception:
                    auroc = 0.5
                log0(f"  P2 Epoch {epoch}/{P2_EPOCHS} | prec={prec:.4f} rec={rec:.4f} "
                     f"F1={f1:.4f} AUROC={auroc:.4f}")
                if auroc > best_f1:
                    best_f1 = auroc
                    best_state = {k: v.detach().cpu() for k, v in model.module.state_dict().items()}
                    patience = 0
                else:
                    patience += 1
            if broadcast_stop(patience, P2_PATIENCE): log0(f"  Early stop P2 epoch {epoch}"); break
        dist.barrier()
        if is_main:
            os.makedirs(expert_dir, exist_ok=True)
            if best_state is None:
                best_state = {k: v.detach().cpu() for k, v in model.module.state_dict().items()}
            model.module.load_state_dict(best_state)
            model.module.save_pretrained(expert_dir)
            with open(os.path.join(expert_dir, "training_meta.json"), "w") as f:
                json.dump({"class_id": class_id, "best_val_auroc": best_f1,
                           "phase1_dir": phase1_dir, "p2_freeze_layers": P2_FREEZE_LAYERS}, f, indent=2)
            log0(f"  Phase 2 saved to {expert_dir} | best AUROC={best_f1:.4f}")
        dist.barrier()


def main(args):
    t0 = time.time()
    class_id = args.class_id
    with open(FINAL_GROUPS) as f: groups = json.load(f)
    cls_cfg = next((c for c in groups["classes"] if c["class_id"] == class_id), None)
    if cls_cfg is None: raise ValueError(f"class_id={class_id} not found")
    is_pure = cls_cfg.get("is_pure_anomaly", False)
    log0(f"\nExpert {class_id}: {cls_cfg['class_name']}" +
         (" [PURE-ANOMALY]" if is_pure else ""))
    log0(f"World size: {world_size} GPUs")

    if is_pure:
        train_labeled_path = os.path.join(TRAINING_DATA, f"expert_{class_id}_train_labeled.pt")
        if not os.path.exists(train_labeled_path):
            log0("  PURE-ANOMALY (no borrow data): gate routing = anomaly detection.")
            if is_main:
                write_completion_flag(class_id, "pure_anomaly")
                log0(f"  Wrote training_complete.flag to models/expert_{class_id}/")
            dist.barrier()
            dist.destroy_process_group()
            sys.exit(0)
        else:
            log0("  PURE-ANOMALY with BORROW: Phase 1 skipped, Phase 2 BCE with borrowed normals.")
            # Fall through to normal Phase 1/Phase 2 logic below

    _SKIP_ALL_P1 = os.environ.get("SKIP_PHASE1", "0") == "1"
    skip_p1 = _SKIP_ALL_P1 or os.path.exists(os.path.join(TRAINING_DATA, f"expert_{class_id}_skip_phase1.flag"))
    skip_p2 = os.path.exists(os.path.join(TRAINING_DATA, f"expert_{class_id}_skip_phase2.flag"))

    # ── Phase 1 ───────────────────────────────────────────────────────────────
    phase1_dir = os.path.join(MODELS_DIR, f"expert_{class_id}_phase1")
    with open(FINAL_GROUPS) as _fg: _universal_id = json.load(_fg)["universal_class_id"]
    is_universal = (class_id == _universal_id)

    if skip_p1:
        log0("  Phase 1: SKIPPED (skip_phase1.flag exists)")
        phase1_dir = None
    elif os.path.exists(os.path.join(phase1_dir, "config.json")):
        log0(f"  Phase 1 model already exists at {phase1_dir} -- skipping re-training.")
    elif not is_universal:
        univ_phase1_dir = os.path.join(MODELS_DIR, f"expert_{_universal_id}_phase1")
        if os.path.exists(os.path.join(univ_phase1_dir, "config.json")):
            log0(f"  Phase 1: REUSING UNIVERSAL_NORMAL Phase 1 model ({univ_phase1_dir})")
            log0(f"  Reason: All specialists use identical UNIVERSAL_NORMAL pure-normal pool for Phase 1 MLM.")
            log0(f"  Skipping redundant training — will use expert_{_universal_id}_phase1 as phase1_dir.")
            phase1_dir = univ_phase1_dir
        else:
            log0(f"  Phase 1: UNIVERSAL_NORMAL model not found at {univ_phase1_dir} -- training from scratch.")
            phase1_dir = train_phase1(class_id)
    else:
        phase1_dir = train_phase1(class_id)

    # ── Phase 2 ───────────────────────────────────────────────────────────────
    if skip_p2:
        # Read reason from flag file for more informative completion flag
        skip_p2_path = os.path.join(TRAINING_DATA, f"expert_{class_id}_skip_phase2.flag")
        skip_p2_reason = "insufficient_anomalies"
        if os.path.exists(skip_p2_path):
            with open(skip_p2_path) as _f: skip_p2_reason = _f.read().strip()
        completion_reason = f"phase2_skipped:{skip_p2_reason}"
        log0(f"  Phase 2: SKIPPED ({skip_p2_reason}).")
        if is_main:
            write_completion_flag(class_id, completion_reason)
            log0(f"  Wrote training_complete.flag='{completion_reason}' to models/expert_{class_id}/")
        dist.barrier()
        dist.destroy_process_group()
        sys.exit(0)
    else:
        train_phase2(class_id, phase1_dir, is_universal=is_universal)

    log0(f"\nExpert {class_id} complete in {timedelta(seconds=int(time.time()-t0))}")
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--class_id", type=int, required=True)
    main(parser.parse_args())
