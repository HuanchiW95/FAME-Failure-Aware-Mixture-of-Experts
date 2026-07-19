#!/usr/bin/env python3
"""
step3a_preprocess.py -- Gate + selector data prep.
Pure content routing — no anomaly labels used.
Gate labels: 0=UNIVERSAL_NORMAL (by EventId group), 1=NEEDS_SPECIALIST.
Outputs to training_data/.
"""
import os, sys, json, logging, time
import torch
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from configs.pipeline_config import (
    PARSED_CSV, SPLIT_META, FINAL_GROUPS, TRAINING_DATA,
    DISTILBERT_PATH, MAX_SEQ_LEN, TOK_BATCH
)
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [STEP3A-FAME] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
RANDOM_SEED = 42
MAX_GATE_NEG_RATIO = 3

def normalize_eventid(series):
    return series.astype(str).str.strip().str.lstrip("Ee").astype(int)

def tokenize_texts(texts, tokenizer, desc):
    all_ids, all_masks = [], []
    n = len(texts)
    for i in range(0, n, TOK_BATCH):
        batch = texts[i:i+TOK_BATCH].tolist()
        enc = tokenizer(batch, padding="max_length", truncation=True,
                        max_length=MAX_SEQ_LEN, return_tensors="pt")
        all_ids.append(enc["input_ids"]); all_masks.append(enc["attention_mask"])
        if (i // TOK_BATCH + 1) % 20 == 0 or i + TOK_BATCH >= n:
            log.info(f"  {desc}: {min(i+TOK_BATCH, n):,}/{n:,}")
    return torch.cat(all_ids), torch.cat(all_masks)

def main():
    t0 = time.time()
    os.makedirs(TRAINING_DATA, exist_ok=True)
    for p in (PARSED_CSV, SPLIT_META, FINAL_GROUPS):
        if not os.path.exists(p): raise FileNotFoundError(f"Required: {p}")

    from transformers import DistilBertTokenizer
    tokenizer = DistilBertTokenizer.from_pretrained(DISTILBERT_PATH)
    with open(SPLIT_META) as f: meta = json.load(f)
    TRAIN_END = meta["TRAIN_END"]; VAL_END = meta["VAL_END"]
    with open(FINAL_GROUPS) as f: groups = json.load(f)
    universal_id = groups["universal_class_id"]
    eid_to_class = {int(e): cls["class_id"] for cls in groups["classes"] for e in cls["event_ids"]}
    specialists = [c for c in groups["classes"] if c["class_id"] != universal_id]
    spec_id_to_label = {c["class_id"]: i for i, c in enumerate(specialists)}

    log.info(f"Loading {PARSED_CSV} ...")
    df = pd.read_csv(PARSED_CSV, low_memory=False)
    df["EventId"]  = normalize_eventid(df["EventId"])
    df["Content"]  = df["Content"].fillna("").astype(str)
    df["class_id"] = df["EventId"].map(eid_to_class)
    df = df.dropna(subset=["class_id"]); df["class_id"] = df["class_id"].astype(int)
    df["split"] = "test"
    df.loc[df["LineId"] <= TRAIN_END, "split"] = "train"
    df.loc[(df["LineId"] > TRAIN_END) & (df["LineId"] <= VAL_END), "split"] = "val"
    train_df = df[df["split"] == "train"].copy()
    val_df   = df[df["split"] == "val"].copy()

    log.info("  Using Content column for tokenization")
    train_df = df[df["split"] == "train"].copy()
    val_df   = df[df["split"] == "val"].copy()

    # Gate data — pure EventId routing, no anomaly labels
    MAX_GATE_TRAIN = 200_000
    MAX_GATE_VAL   = 50_000
    for split_name, split_df in [("train", train_df), ("val", val_df)]:
        gate_df = split_df.copy()
        gate_df["gate_label"] = (gate_df["class_id"] != universal_id).astype(int)
        pos_df = gate_df[gate_df["gate_label"] == 1].copy()
        neg_df = gate_df[gate_df["gate_label"] == 0].copy()
        max_neg = MAX_GATE_NEG_RATIO * len(pos_df)
        if len(neg_df) > max_neg:
            neg_df = neg_df.sample(n=max_neg, random_state=RANDOM_SEED)
        gate_df = pd.concat([pos_df, neg_df]).sample(frac=1.0, random_state=RANDOM_SEED)
        cap = MAX_GATE_TRAIN if split_name == "train" else MAX_GATE_VAL
        if len(gate_df) > cap:
            gate_df = gate_df.sample(n=cap, random_state=RANDOM_SEED)
            log.info(f"  Gate {split_name}: capped to {cap:,} samples")
        log.info(f"  Gate {split_name}: {len(gate_df):,} total")
        ids, masks = tokenize_texts(gate_df["Content"], tokenizer, f"Gate {split_name}")
        out = os.path.join(TRAINING_DATA, f"router_gate_{split_name}.pt")
        torch.save({"input_ids": ids, "attention_masks": masks,
                    "labels": torch.tensor(gate_df["gate_label"].values, dtype=torch.long),
                    "line_ids": torch.tensor(gate_df["LineId"].values, dtype=torch.long)}, out)

    # Selector data
    if len(specialists) >= 2:
        # First pass: determine which specialists actually have train rows
        # (some specialists may have 0 train/val rows if all their EventIds
        # appear only in test or weren't correctly mapped by eid_to_class)
        train_sel = train_df[train_df["class_id"] != universal_id].copy()
        active_class_ids = set(train_sel["class_id"].unique().tolist())
        active_specialists = [s for s in specialists if s["class_id"] in active_class_ids]
        skipped = [s for s in specialists if s["class_id"] not in active_class_ids]
        if skipped:
            log.warning(f"  Selector: {len(skipped)} specialist(s) have 0 train rows — dissolving to UNIVERSAL_NORMAL:")
            for s in skipped:
                log.warning(f"    class_id={s['class_id']} ({s['class_name']}) → 0 train rows")
        log.info(f"  Selector: {len(active_specialists)}/{len(specialists)} specialists have train data")

        # Rebuild label mapping from only active specialists (compact 0..K-1)
        active_spec_id_to_label = {c["class_id"]: i for i, c in enumerate(active_specialists)}

        for split_name, split_df in [("train", train_df), ("val", val_df)]:
            sel_df = split_df[split_df["class_id"] != universal_id].copy()
            sel_df = sel_df[sel_df["class_id"].isin(active_class_ids)].copy()
            sel_df["sel_label"] = sel_df["class_id"].map(active_spec_id_to_label)
            sel_df = sel_df.dropna(subset=["sel_label"])
            sel_df["sel_label"] = sel_df["sel_label"].astype(int)
            sel_df = sel_df.sample(frac=1.0, random_state=RANDOM_SEED)
            log.info(f"  Selector {split_name}: {len(sel_df):,} rows | {sel_df['sel_label'].nunique()} unique labels")
            ids, masks = tokenize_texts(sel_df["Content"], tokenizer, f"Selector {split_name}")
            out = os.path.join(TRAINING_DATA, f"router_selector_{split_name}.pt")
            torch.save({"input_ids": ids, "attention_masks": masks,
                        "labels": torch.tensor(sel_df["sel_label"].values, dtype=torch.long),
                        "line_ids": torch.tensor(sel_df["LineId"].values, dtype=torch.long)}, out)

        # Write correct label_map (only active specialists)
        mapping_path = os.path.join(TRAINING_DATA, "selector_label_map.json")
        with open(mapping_path, "w") as f:
            import json as _json
            _json.dump({"label_to_class_id": {str(v): k for k, v in active_spec_id_to_label.items()},
                        "num_specialists": len(active_specialists),
                        "dissolved_class_ids": [s["class_id"] for s in skipped]}, f, indent=2)
        if skipped:
            log.warning(f"  Dissolved {len(skipped)} specialist(s) with 0 train data → routes to UNIVERSAL_NORMAL at inference")

    log.info(f"Step 3A (FAME) complete in {time.time()-t0:.1f}s")

if __name__ == "__main__": main()
