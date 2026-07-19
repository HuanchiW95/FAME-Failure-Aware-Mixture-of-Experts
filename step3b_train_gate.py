#!/usr/bin/env python3
"""
step3b_train_gate.py -- Train binary router gate with Focal Loss.
Outputs to models/router_gate/.
Launch: torchrun --standalone --nproc_per_node=4 step3b_train_gate.py
"""
import os, sys, json, logging, time
from datetime import timedelta
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset, DistributedSampler
from torch.optim import AdamW
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from configs.pipeline_config import (
    DISTILBERT_PATH, TRAINING_DATA, MODELS_DIR,
    ROUTER_EPOCHS, ROUTER_LR, ROUTER_BATCH_SIZE,
    ROUTER_WARMUP_RATIO, ROUTER_WEIGHT_DECAY, ROUTER_PATIENCE,
    GATE_RECALL_TARGET, GRAD_CLIP
)

dist.init_process_group(backend="gloo")
local_rank = int(os.environ["LOCAL_RANK"])
world_size = dist.get_world_size()
rank       = dist.get_rank()
is_main    = (rank == 0)
torch.cuda.set_device(local_rank)
device = torch.device("cuda", local_rank)
logging.basicConfig(level=logging.INFO,
    format=f"%(asctime)s [STEP3B-1SHOT rank{rank}] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
def log0(msg):
    if is_main: log.info(msg)

class RouterGate(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import DistilBertModel
        self.encoder = DistilBertModel.from_pretrained(DISTILBERT_PATH)
        self.dropout = torch.nn.Dropout(0.1)
        self.head    = torch.nn.Linear(self.encoder.config.hidden_size, 1)
    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.head(self.dropout(h)).squeeze(-1)

def main():
    t0 = time.time()
    gate_dir = os.path.join(MODELS_DIR, "router_gate")
    os.makedirs(gate_dir, exist_ok=True)
    log0(f"STEP 3B (FAME) -- GATE TRAINING | Focal Loss (gamma=2, alpha=0.75)")

    train_data = torch.load(os.path.join(TRAINING_DATA, "router_gate_train.pt"), weights_only=False)
    val_data   = torch.load(os.path.join(TRAINING_DATA, "router_gate_val.pt"),   weights_only=False)
    train_ds = TensorDataset(train_data["input_ids"], train_data["attention_masks"], train_data["labels"])
    val_ds   = TensorDataset(val_data["input_ids"],   val_data["attention_masks"],   val_data["labels"])
    num_pos = (train_data["labels"]==1).sum().item(); num_neg = (train_data["labels"]==0).sum().item()
    log0(f"  Train: {len(train_ds):,} | SPECIALIST={num_pos:,} | UNIVERSAL={num_neg:,}")

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
    # Seeded generator for reproducible batch order
    _gen = torch.Generator(); _gen.manual_seed(int(os.environ.get("PIPELINE_SEED", "0")) + 1)
    val_sampler   = DistributedSampler(val_ds,   num_replicas=world_size, rank=rank, shuffle=False)
    train_loader  = DataLoader(train_ds, sampler=train_sampler, generator=_gen, batch_size=ROUTER_BATCH_SIZE, num_workers=4, pin_memory=True)
    val_loader    = DataLoader(val_ds,   sampler=val_sampler,   batch_size=ROUTER_BATCH_SIZE*4, num_workers=4, pin_memory=True)

    model = DDP(RouterGate().to(device), device_ids=[local_rank])

    FOCAL_GAMMA = 2.0; FOCAL_ALPHA = 0.75
    def gate_focal_loss(logits, targets):
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none")
        p_t = torch.exp(-bce)
        alpha_t = targets.float()*FOCAL_ALPHA + (1-targets.float())*(1-FOCAL_ALPHA)
        return (alpha_t*(1-p_t)**FOCAL_GAMMA*bce).mean()

    optimizer = AdamW(model.parameters(), lr=ROUTER_LR, weight_decay=ROUTER_WEIGHT_DECAY)
    from transformers import get_linear_schedule_with_warmup
    scheduler = get_linear_schedule_with_warmup(optimizer, int(ROUTER_WARMUP_RATIO*len(train_loader)*ROUTER_EPOCHS), len(train_loader)*ROUTER_EPOCHS)

    best_recall = 0.0; best_state = None; patience = 0; epoch = 0
    REPORT_EVERY = max(1, len(train_loader)//10)
    for epoch in range(1, ROUTER_EPOCHS+1):
        train_sampler.set_epoch(epoch); model.train()
        el = torch.zeros(1, device=device); nb = torch.zeros(1, device=device)
        for bi, (ids, mask, labels) in enumerate(train_loader):
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = gate_focal_loss(model(ids, mask), labels)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step(); scheduler.step(); el += loss.detach(); nb += 1
            if is_main and (bi+1)%REPORT_EVERY==0: log0(f"  Epoch {epoch} | batch {bi+1}/{len(train_loader)} | loss={loss.item():.4f}")
        model.eval()
        tp=torch.zeros(1,device=device); fn=torch.zeros(1,device=device); fp=torch.zeros(1,device=device); tn=torch.zeros(1,device=device)
        with torch.no_grad():
            for ids, mask, labels in val_loader:
                ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
                preds = (torch.sigmoid(model(ids,mask))>=0.5).long()
                tp+=((preds==1)&(labels==1)).sum().float(); fn+=((preds==0)&(labels==1)).sum().float()
                fp+=((preds==1)&(labels==0)).sum().float(); tn+=((preds==0)&(labels==0)).sum().float()
        for t in (tp,fn,fp,tn,el,nb): dist.all_reduce(t, op=dist.ReduceOp.SUM)
        if is_main:
            recall = (tp/(tp+fn+1e-8)).item(); fpr = (fp/(fp+tn+1e-8)).item()
            log0(f"  Epoch {epoch} | recall={recall:.4f} | FPR={fpr:.4f}")
            if recall>best_recall: best_recall=recall; best_state={k:v.detach().cpu() for k,v in model.module.state_dict().items()}; patience=0
            else: patience+=1
        stop=torch.zeros(1,device=device)
        if is_main:
            if best_recall>=GATE_RECALL_TARGET: stop.fill_(1)
            elif patience>=ROUTER_PATIENCE: stop.fill_(1)
        dist.broadcast(stop, src=0)
        if stop.item()>0: break

    dist.barrier()
    if is_main:
        if best_state is None: best_state={k:v.detach().cpu() for k,v in model.module.state_dict().items()}
        model.module.load_state_dict(best_state)
        torch.save(model.module.state_dict(), os.path.join(gate_dir,"pytorch_model.bin"))
        with open(os.path.join(gate_dir,"training_meta.json"),"w") as f:
            json.dump({"tau_gate":0.5,"best_val_recall":best_recall,"epochs_run":epoch,"focal_gamma":FOCAL_GAMMA,"focal_alpha":FOCAL_ALPHA}, f, indent=2)
        log0(f"  Gate saved | recall={best_recall:.4f} | {timedelta(seconds=int(time.time()-t0))}")
    dist.barrier(); dist.destroy_process_group(); sys.exit(0)

if __name__ == "__main__": main()
