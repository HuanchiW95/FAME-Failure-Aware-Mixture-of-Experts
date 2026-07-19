#!/usr/bin/env python3
"""
step3c_train_selector.py -- Train multiclass specialist selector.
Outputs to models/router_selector/.
Launch: torchrun --standalone --nproc_per_node=4 step3c_train_selector.py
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
    SELECTOR_ACC_TARGET, GRAD_CLIP
)
dist.init_process_group(backend="gloo")
local_rank = int(os.environ["LOCAL_RANK"]); world_size = dist.get_world_size()
rank = dist.get_rank(); is_main = (rank == 0)
torch.cuda.set_device(local_rank); device = torch.device("cuda", local_rank)
logging.basicConfig(level=logging.INFO,
    format=f"%(asctime)s [STEP3C-1SHOT rank{rank}] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
def log0(msg):
    if is_main: log.info(msg)

class RouterSelector(torch.nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        from transformers import DistilBertModel
        self.encoder = DistilBertModel.from_pretrained(DISTILBERT_PATH)
        self.dropout = torch.nn.Dropout(0.1)
        self.head    = torch.nn.Linear(self.encoder.config.hidden_size, num_classes)
    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.head(self.dropout(h))

def main():
    t0 = time.time()
    sel_path = os.path.join(TRAINING_DATA, "router_selector_train.pt")
    if not os.path.exists(sel_path):
        log0("router_selector_train.pt not found -- fewer than 2 specialists, skipping.")
        dist.destroy_process_group(); sys.exit(0)
    sel_dir = os.path.join(MODELS_DIR, "router_selector"); os.makedirs(sel_dir, exist_ok=True)
    log0(f"STEP 3C (FAME) -- SELECTOR TRAINING | CrossEntropy + class weights")
    train_data = torch.load(os.path.join(TRAINING_DATA,"router_selector_train.pt"), weights_only=False)
    val_data   = torch.load(os.path.join(TRAINING_DATA,"router_selector_val.pt"),   weights_only=False)
    num_specialists = int(train_data["labels"].max().item()) + 1
    log0(f"  Num specialists: {num_specialists}")
    train_ds = TensorDataset(train_data["input_ids"], train_data["attention_masks"], train_data["labels"])
    val_ds   = TensorDataset(val_data["input_ids"],   val_data["attention_masks"],   val_data["labels"])
    counts = torch.bincount(train_data["labels"], minlength=num_specialists).float()
    weights = (counts.sum()/(num_specialists*counts.clamp(min=1))).to(device)
    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
    # Seeded generator for reproducible batch order
    _gen = torch.Generator(); _gen.manual_seed(int(os.environ.get("PIPELINE_SEED", "0")) + 2)
    val_sampler   = DistributedSampler(val_ds,   num_replicas=world_size, rank=rank, shuffle=False)
    train_loader  = DataLoader(train_ds, sampler=train_sampler, generator=_gen, batch_size=ROUTER_BATCH_SIZE, num_workers=4, pin_memory=True)
    val_loader    = DataLoader(val_ds,   sampler=val_sampler,   batch_size=ROUTER_BATCH_SIZE*4, num_workers=4, pin_memory=True)
    model = DDP(RouterSelector(num_specialists).to(device), device_ids=[local_rank])
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = AdamW(model.parameters(), lr=ROUTER_LR, weight_decay=ROUTER_WEIGHT_DECAY)
    from transformers import get_linear_schedule_with_warmup
    scheduler = get_linear_schedule_with_warmup(optimizer, int(ROUTER_WARMUP_RATIO*len(train_loader)*ROUTER_EPOCHS), len(train_loader)*ROUTER_EPOCHS)
    best_acc = 0.0; best_state = None; patience = 0; epoch = 0
    REPORT_EVERY = max(1, len(train_loader)//10)
    for epoch in range(1, ROUTER_EPOCHS+1):
        train_sampler.set_epoch(epoch); model.train()
        for bi, (ids, mask, labels) in enumerate(train_loader):
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(ids, mask), labels)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step(); scheduler.step()
            if is_main and (bi+1)%REPORT_EVERY==0: log0(f"  Epoch {epoch} | batch {bi+1}/{len(train_loader)} | loss={loss.item():.4f}")
        model.eval()
        vc=torch.zeros(1,device=device); vt=torch.zeros(1,device=device)
        with torch.no_grad():
            for ids, mask, labels in val_loader:
                ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
                preds = model(ids,mask).argmax(dim=1); vc+=(preds==labels).sum().float(); vt+=labels.size(0)
        for t in (vc,vt): dist.all_reduce(t, op=dist.ReduceOp.SUM)
        if is_main:
            acc = (vc/vt.clamp(min=1)).item(); log0(f"  Epoch {epoch} | val_acc={acc:.4f}")
            if acc>best_acc: best_acc=acc; best_state={k:v.detach().cpu() for k,v in model.module.state_dict().items()}; patience=0
            else: patience+=1
        stop=torch.zeros(1,device=device)
        if is_main:
            if best_acc>=SELECTOR_ACC_TARGET: stop.fill_(1)
            elif patience>=ROUTER_PATIENCE: stop.fill_(1)
        dist.broadcast(stop, src=0)
        if stop.item()>0: break
    dist.barrier()
    if is_main:
        if best_state is None: best_state={k:v.detach().cpu() for k,v in model.module.state_dict().items()}
        model.module.load_state_dict(best_state)
        torch.save(model.module.state_dict(), os.path.join(sel_dir,"pytorch_model.bin"))
        with open(os.path.join(sel_dir,"training_meta.json"),"w") as f:
            json.dump({"num_specialists":num_specialists,"best_val_accuracy":best_acc,"epochs_run":epoch}, f, indent=2)
        log0(f"  Selector saved | acc={best_acc:.4f} | {timedelta(seconds=int(time.time()-t0))}")
    dist.barrier(); dist.destroy_process_group(); sys.exit(0)

if __name__ == "__main__": main()
