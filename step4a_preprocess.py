#!/usr/bin/env python3
"""
step4a_preprocess.py -- Expert data prep (k-shot, budget-constrained labeling).

Reads  : output/log_parsed.csv, output/sampled_labels_train.csv,
         output/sampled_labels_val.csv, output/normal_line_ids.json,
         final_groups.json
Writes : training_data/expert_{id}_*.pt per class
"""
import os, sys, json, logging, time
import torch
import pandas as pd
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from configs.pipeline_config import (
    PARSED_CSV, SAMPLED_LABELS_CSV, SAMPLED_LABELS_TRAIN_CSV, SAMPLED_LABELS_VAL_CSV,
    SPLIT_META, NORMAL_IDS_JSON, FINAL_GROUPS,
    TRAINING_DATA, BERT_PATH, MAX_SEQ_LEN, TOK_BATCH,
    MASK_PROB, MAX_NORMAL_TRAIN, MAX_NORMAL_VAL,
)
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [STEP4A-1SHOT] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
RANDOM_SEED = 42
MIN_ANOMALY_FOR_P2 = 1   # k-shot: even 1 anomaly EventId is enough
TINY_DATASET_THRESHOLD = 512
MIN_1SHOT_ANOMALIES = 3  # fallback threshold: use all if < 3 prototypes
BORROW_NORMAL_RATIO = 3  # normals per anomaly prototype for borrow path


def normalize_eventid(series):
    return series.astype(str).str.strip().str.lstrip("Ee").astype(int)


def make_fixed_mask(input_ids_row, line_id, mask_prob, special_ids):
    rng = torch.Generator(); rng.manual_seed(int(line_id) % (2**32))
    prob = torch.zeros(len(input_ids_row))
    for i, tok in enumerate(input_ids_row.tolist()):
        if tok not in special_ids and tok != 0: prob[i] = mask_prob
    mask = torch.bernoulli(prob, generator=rng).bool()
    if not mask.any():
        for i, tok in enumerate(input_ids_row.tolist()):
            if tok not in special_ids and tok != 0: mask[i] = True; break
    mlm_labels = input_ids_row.clone(); mlm_labels[~mask] = -100
    masked_ids  = input_ids_row.clone(); masked_ids[mask]  = 103
    return masked_ids, mlm_labels


def tokenize_df(df, tokenizer):
    all_ids, all_masks = [], []
    for i in range(0, len(df), TOK_BATCH):
        enc = tokenizer(df["Content"].tolist()[i:i+TOK_BATCH], padding="max_length",
                        truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
        all_ids.append(enc["input_ids"]); all_masks.append(enc["attention_mask"])
    return torch.cat(all_ids), torch.cat(all_masks)


def build_normal_pt(df, tokenizer, special_ids, desc):
    log.info(f"  Tokenizing {desc} ({len(df):,} lines) ...")
    ids, masks = tokenize_df(df, tokenizer)
    all_masked, all_mlm = [], []
    for i, lid in enumerate(df["LineId"].tolist()):
        m, l = make_fixed_mask(ids[i], lid, MASK_PROB, special_ids)
        all_masked.append(m); all_mlm.append(l)
    return {"input_ids": ids, "masked_ids": torch.stack(all_masked),
            "mlm_labels": torch.stack(all_mlm), "attention_masks": masks,
            "line_ids": torch.tensor(df["LineId"].values, dtype=torch.long)}


def build_labeled_pt(df, tokenizer, desc):
    log.info(f"  Tokenizing {desc} ({len(df):,} lines) ...")
    ids, masks = tokenize_df(df, tokenizer)
    return {"input_ids": ids, "attention_masks": masks,
            "binary_labels": torch.tensor(df["binary_label"].values.astype(float), dtype=torch.float32),
            "line_ids": torch.tensor(df["LineId"].values.astype(int), dtype=torch.long)}


def kshot_labeled(anom_df, norm_df, split_name, cid, pool_df=None):
    """Build k-shot labeled dataset: 1 anomaly per EventId + 1 normal per EventId (capped 10x)."""
    if len(anom_df) == 0: return None
    # 1 anomaly prototype per EventId
    one_shot_anom = (anom_df.groupby("EventId", group_keys=False)
                     .apply(lambda x: x.sample(n=1, random_state=RANDOM_SEED), include_groups=False))
    n_shots = len(one_shot_anom)
    # Fallback: too few prototypes → use all anomaly examples
    if split_name == "train" and n_shots < MIN_1SHOT_ANOMALIES:
        log.warning(f"  Expert {cid}: {n_shots} prototypes < {MIN_1SHOT_ANOMALIES} -- using ALL {len(anom_df)} anomaly lines")
        one_shot_anom = anom_df.copy(); n_shots = len(one_shot_anom)
    # 1 normal prototype per normal EventId, capped at 10x anomaly prototypes
    src = pool_df if pool_df is not None else norm_df
    if len(src) > 0:
        one_shot_norm = (src.groupby("EventId", group_keys=False)
                         .apply(lambda x: x.sample(n=1, random_state=RANDOM_SEED), include_groups=False))
        n_norm = min(len(one_shot_norm), n_shots * 10)
        sampled_norm = one_shot_norm.sample(n=n_norm, random_state=RANDOM_SEED)
    else:
        sampled_norm = pd.DataFrame(columns=anom_df.columns); n_norm = 0
    one_shot_anom = one_shot_anom.copy()
    one_shot_anom = one_shot_anom.drop(columns=["binary_label","binary_label_train","binary_label_val"], errors="ignore")
    one_shot_anom["binary_label"] = 1
    sampled_norm  = sampled_norm.copy()
    sampled_norm  = sampled_norm.drop(columns=["binary_label","binary_label_train","binary_label_val"], errors="ignore")
    sampled_norm["binary_label"]  = 0
    labeled = pd.concat([one_shot_anom.reset_index(drop=True),
                         sampled_norm.reset_index(drop=True)]).sample(frac=1.0, random_state=RANDOM_SEED)
    log.info(f"  k-shot {split_name}: {n_shots} anom + {n_norm} norm = {len(labeled)} total ({100*n_shots/max(len(labeled),1):.0f}% anom)")
    return labeled


def main():
    t0 = time.time()
    os.makedirs(TRAINING_DATA, exist_ok=True)
    stale = list(Path(TRAINING_DATA).glob("expert_*_skip_*.flag"))
    if stale:
        log.info(f"Removing {len(stale)} stale flags ...")
        for sf in stale: sf.unlink()

    from transformers import BertTokenizer
    tokenizer   = BertTokenizer.from_pretrained(BERT_PATH)
    special_ids = {tokenizer.cls_token_id, tokenizer.sep_token_id,
                   tokenizer.pad_token_id, tokenizer.unk_token_id}

    with open(SPLIT_META) as f: meta = json.load(f)
    TRAIN_END = meta["TRAIN_END"]; VAL_END = meta["VAL_END"]
    with open(NORMAL_IDS_JSON) as f: normal_ids = set(json.load(f))
    with open(FINAL_GROUPS) as f: groups = json.load(f)
    universal_id  = groups["universal_class_id"]
    eid_to_class  = {int(e): cls["class_id"] for cls in groups["classes"] for e in cls["event_ids"]}

    log.info(f"Loading {PARSED_CSV} ...")
    df = pd.read_csv(PARSED_CSV, low_memory=False)
    df["EventId"]  = normalize_eventid(df["EventId"])
    df["Content"]  = df["Content"].fillna("").astype(str)
    df["class_id"] = df["EventId"].map(eid_to_class)
    df             = df.dropna(subset=["class_id"]); df["class_id"] = df["class_id"].astype(int)

    for p in (SAMPLED_LABELS_TRAIN_CSV, SAMPLED_LABELS_VAL_CSV):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Sampled labels CSV not found: {p}\n"
                f"Run step1c_build_stats.py first to generate K-shot train/val split."
            )
    log.info(f"Loading train labels from {SAMPLED_LABELS_TRAIN_CSV} ...")
    train_labels_df = pd.read_csv(SAMPLED_LABELS_TRAIN_CSV, low_memory=False)
    train_label_map = dict(zip(train_labels_df["LineId"].astype(int),
                                train_labels_df["IsAnomaly"].astype(int)))
    n_train_anom = sum(v for v in train_label_map.values() if v == 1)
    log.info(f"  Train labels: {len(train_label_map):,} lines | anomaly={n_train_anom:,}")

    log.info(f"Loading val labels from {SAMPLED_LABELS_VAL_CSV} ...")
    val_labels_df = pd.read_csv(SAMPLED_LABELS_VAL_CSV, low_memory=False)
    val_label_map = dict(zip(val_labels_df["LineId"].astype(int),
                              val_labels_df["IsAnomaly"].astype(int)))
    n_val_anom = sum(v for v in val_label_map.values() if v == 1)
    log.info(f"  Val labels: {len(val_label_map):,} lines | anomaly={n_val_anom:,} [HELD-OUT — not seen in training]")

    sampled_label_map = {**train_label_map, **val_label_map}
    n_sampled_anom = sum(v for v in sampled_label_map.values() if v == 1)

    df["binary_label_train"] = df["LineId"].map(train_label_map).fillna(0).astype(int)
    df["binary_label_val"]   = df["LineId"].map(val_label_map).fillna(0).astype(int)
    df["binary_label"] = df["LineId"].map(sampled_label_map).fillna(0).astype(int)
    df["is_normal"] = df["LineId"].isin(normal_ids)

    log.info("  Using Content column for tokenization (TGME disabled)")
    df["split"] = "test"
    df.loc[df["LineId"] <= TRAIN_END, "split"] = "train"
    df.loc[(df["LineId"] > TRAIN_END) & (df["LineId"] <= VAL_END), "split"] = "val"

    univ_df = df[df["class_id"] == universal_id].copy()
    univ_pool = {"train": univ_df[(univ_df["split"]=="train") & (univ_df["is_normal"])].copy(),
                 "val":   univ_df[(univ_df["split"]=="val")   & (univ_df["is_normal"])].copy()}
    log.info(f"UNIVERSAL_NORMAL pool: train={len(univ_pool['train']):,} val={len(univ_pool['val']):,}")

    for cls in groups["classes"]:
        cid  = cls["class_id"]; name = cls["class_name"]
        is_pure = cls.get("is_pure_anomaly", False); borrow = cls.get("borrow_strategy", "standard")
        log.info(f"\n{'='*55}\n  Expert {cid}: {name} [strategy={borrow}]\n{'='*55}")
        cls_df = df[df["class_id"] == cid].copy()

        # Tier 3: gate routing = detection, no BCE
        if is_pure and borrow == "pure_anomaly":
            log.info(f"  Tier 3 PURE-ANOMALY: skip flags only.")
            for flag in [f"expert_{cid}_skip_phase1.flag", f"expert_{cid}_skip_phase2.flag"]:
                with open(os.path.join(TRAINING_DATA, flag), "w") as f_out: f_out.write("pure_anomaly_tier3")
            continue

        # Tier 2: borrow normals from UNIVERSAL_NORMAL pool
        if is_pure and borrow == "borrow":
            log.info(f"  Tier 2 BORROW: k-shot per EventId + UNIVERSAL_NORMAL normals")
            with open(os.path.join(TRAINING_DATA, f"expert_{cid}_skip_phase1.flag"), "w") as f_out: f_out.write("pure_anomaly_borrow")
            built = False
            for split_name in ["train", "val"]:
                lbl_col_borrow = "binary_label_train" if split_name == "train" else "binary_label_val"
                anom_df = cls_df[(cls_df["split"]==split_name) & (cls_df[lbl_col_borrow]==1)].copy()
                pool    = univ_pool[split_name]
                if len(anom_df)==0 or len(pool)==0: continue
                labeled = kshot_labeled(anom_df, None, split_name, cid, pool_df=pool)
                if labeled is None: continue
                pt = build_labeled_pt(labeled, tokenizer, f"P2-borrow-{split_name}")
                out = os.path.join(TRAINING_DATA, f"expert_{cid}_{split_name}_labeled.pt")
                torch.save(pt, out); log.info(f"  Saved {out}"); built = True
            if not built:
                with open(os.path.join(TRAINING_DATA, f"expert_{cid}_skip_phase2.flag"), "w") as f_out: f_out.write("borrow_failed")
            continue

        # Phase 1 (MLM) + Phase 2 (BCE)
        if cid == universal_id:
            p1_own_train = cls_df[(cls_df["split"]=="train") & (cls_df["is_normal"])].copy()
            kshot_normal_train = df[
                (df["split"] == "train") &
                (df["binary_label_train"] == 0) &
                (df["LineId"].isin(set(train_label_map.keys())))
            ].copy()
            p1_train_src = pd.concat([p1_own_train, kshot_normal_train]).drop_duplicates("LineId").sample(
                frac=1.0, random_state=RANDOM_SEED)
            p1_own_val = cls_df[(cls_df["split"]=="val") & (cls_df["is_normal"])].copy()
            kshot_normal_val = df[
                (df["split"] == "val") &
                (df["binary_label_val"] == 0) &
                (df["LineId"].isin(set(val_label_map.keys())))
            ].copy()
            p1_val_src = pd.concat([p1_own_val, kshot_normal_val]).drop_duplicates("LineId").sample(
                frac=1.0, random_state=RANDOM_SEED)
            p1_source_name = f"own PU-normal pool + K-shot confirmed normals ({len(kshot_normal_train):,} extra)"
        else:
            p1_train_src = univ_pool["train"].copy()
            p1_val_src   = univ_pool["val"].copy()
            p1_source_name = "UNIVERSAL_NORMAL pure-normal pool (borrowed)"

        train_normal = p1_train_src
        if len(train_normal) == 0:
            raise RuntimeError(f"Expert {cid} ({name}) has 0 Phase 1 normal lines!")
        if len(train_normal) > MAX_NORMAL_TRAIN:
            train_normal = train_normal.sample(n=MAX_NORMAL_TRAIN, random_state=RANDOM_SEED)
        log.info(f"  Phase1 train: {len(train_normal):,} ({p1_source_name})")
        pt = build_normal_pt(train_normal, tokenizer, special_ids, "P1-train")
        torch.save(pt, os.path.join(TRAINING_DATA, f"expert_{cid}_train_normal.pt"))

        val_normal = p1_val_src
        if len(val_normal) == 0:
            val_normal = train_normal.sample(n=min(100, len(train_normal)), random_state=RANDOM_SEED)
        elif len(val_normal) > MAX_NORMAL_VAL:
            val_normal = val_normal.sample(n=MAX_NORMAL_VAL, random_state=RANDOM_SEED)
        log.info(f"  Phase1 val: {len(val_normal):,} ({p1_source_name})")
        pt = build_normal_pt(val_normal, tokenizer, special_ids, "P1-val")
        torch.save(pt, os.path.join(TRAINING_DATA, f"expert_{cid}_val_normal.pt"))

        # Phase 2: K-shot BCE training for UNIVERSAL_NORMAL; k-shot for specialists.
        for split_name in ["train", "val"]:
            norm_df = cls_df[(cls_df["split"]==split_name) & (cls_df["is_normal"])].copy()

            if cid == universal_id:
                all_split_df = df[df["split"] == split_name].copy()
                lbl_col = "binary_label_train" if split_name == "train" else "binary_label_val"
                sampled_lids_set = set(train_label_map.keys() if split_name == "train" else val_label_map.keys())
                sampled_in_split = all_split_df[all_split_df["LineId"].isin(sampled_lids_set)].copy()
                anom_df_univ = sampled_in_split[sampled_in_split[lbl_col] == 1].copy()
                anom_df_univ = anom_df_univ.drop(columns=["binary_label", "binary_label_train", "binary_label_val"],
                                                   errors="ignore")
                anom_df_univ["binary_label"] = 1
                anom_df_univ = anom_df_univ.reset_index(drop=True)
                n_anom_in_sample = len(anom_df_univ)
                n_anom_eids = anom_df_univ["EventId"].nunique()

                if n_anom_in_sample == 0:
                    if split_name == "train":
                        log.warning(f"  UNIVERSAL_NORMAL: 0 anomaly lines in K-shot sample for train -- skip_phase2")
                        with open(os.path.join(TRAINING_DATA, f"expert_{cid}_skip_phase2.flag"), "w") as f_out:
                            f_out.write("no_anomalies")
                        break
                    continue

                max_norm = n_anom_in_sample * 10
                norm_pool = cls_df[(cls_df["split"] == split_name) & (cls_df["is_normal"])].copy()
                if len(norm_pool) > max_norm:
                    norm_pool = norm_pool.sample(n=max_norm, random_state=RANDOM_SEED)
                norm_pool = norm_pool.copy()
                norm_pool = norm_pool.drop(columns=["binary_label","binary_label_train","binary_label_val"], errors="ignore")
                norm_pool["binary_label"] = 0
                norm_pool = norm_pool.reset_index(drop=True)

                labeled = pd.concat([anom_df_univ, norm_pool]).reset_index(drop=True).sample(frac=1.0, random_state=RANDOM_SEED)
                n_norm_in_sample = len(norm_pool)
                log.info(f"  UNIVERSAL_NORMAL {split_name} [K-shot anom + pure-normal pool]: "
                         f"{n_anom_eids} anom EventIds | "
                         f"{n_anom_in_sample:,} anom + {n_norm_in_sample:,} norm = {len(labeled):,} total")
                pt = build_labeled_pt(labeled, tokenizer, f"P2-kshot-{split_name}")
                out = os.path.join(TRAINING_DATA, f"expert_{cid}_{split_name}_labeled.pt")
                torch.save(pt, out); log.info(f"  Saved {out}")
            else:
                # Specialist Phase 2: K-shot — use ALL K-shot labeled lines for this specialist's EventIds.
                # TRAIN → binary_label_train (80% of K-shot budget)
                # VAL   → binary_label_val   (20% held-out, never seen in training)
                # Normal examples from UNIVERSAL_NORMAL pure-normal pool (×10 cap for class balance).
                lbl_col_spec = "binary_label_train" if split_name == "train" else "binary_label_val"
                anom_df = cls_df[(cls_df["split"]==split_name) & (cls_df[lbl_col_spec]==1)].copy()
                anom_df = anom_df.drop(columns=["binary_label", "binary_label_train", "binary_label_val"],
                                        errors="ignore")
                anom_df["binary_label"] = 1
                anom_df = anom_df.reset_index(drop=True)

                if len(anom_df) == 0:
                    if split_name == "train":
                        log.warning(f"  Expert {cid}: 0 anomaly train lines in K-shot sample -- skip_phase2")
                        with open(os.path.join(TRAINING_DATA, f"expert_{cid}_skip_phase2.flag"), "w") as f_out:
                            f_out.write("no_anomalies")
                        break
                    else:
                        # Fallback: use train anomalies for val
                        anom_df = cls_df[(cls_df["split"]=="train") & (cls_df["binary_label_train"]==1)].copy()
                        anom_df = anom_df.drop(columns=["binary_label","binary_label_train","binary_label_val"],
                                                errors="ignore")
                        anom_df["binary_label"] = 1
                        anom_df = anom_df.reset_index(drop=True)

                # Normal side: UNIVERSAL_NORMAL pure-normal pool, capped at 20× anomaly count
                # (matches UNIVERSAL_NORMAL ratio — helps sharpen decision boundary)
                max_norm_spec = len(anom_df) * 20
                norm_pool_spec = univ_pool[split_name].copy()
                if len(norm_pool_spec) > max_norm_spec:
                    norm_pool_spec = norm_pool_spec.sample(n=max_norm_spec, random_state=RANDOM_SEED)
                norm_pool_spec = norm_pool_spec.drop(
                    columns=["binary_label","binary_label_train","binary_label_val"], errors="ignore")
                norm_pool_spec["binary_label"] = 0
                norm_pool_spec = norm_pool_spec.reset_index(drop=True)

                labeled = pd.concat([anom_df, norm_pool_spec]).reset_index(drop=True).sample(
                    frac=1.0, random_state=RANDOM_SEED)
                n_anom_s = len(anom_df); n_norm_s = len(norm_pool_spec)
                log.info(f"  Expert {cid} {split_name} [K-shot anom + UNIVERSAL_NORMAL normals]: "
                         f"{n_anom_s:,} anom + {n_norm_s:,} norm = {len(labeled):,} total")
                pt = build_labeled_pt(labeled, tokenizer, f"P2-kshot-{split_name}")
                out = os.path.join(TRAINING_DATA, f"expert_{cid}_{split_name}_labeled.pt")
                torch.save(pt, out); log.info(f"  Saved {out}")

    log.info(f"\nStep 4A (FAME) complete in {time.time()-t0:.1f}s")


if __name__ == "__main__": main()
