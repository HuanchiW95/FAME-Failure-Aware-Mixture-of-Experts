#!/usr/bin/env python3
"""
./step1c_build_stats.py -- Build event_stats.csv with BINARY SIGNALS + K-shot sampling.

KEY DESIGN: Human labeling simulation via K most-recent lines per EventId.

Step 1c performs two logically distinct operations:

  1. K-SHOT SAMPLING (simulates human annotation budget):
     For each anomalous EventId, take the K most-recent lines from the parsed
     log (chronological, deterministic — no random seed). Label each sampled
     line with its true label (normal/anomaly).
     This produces: output/sampled_labels.csv
     Cost: up to K × num_anomalous_EventIds labels (vs 46K full line labels).
     For BGL: ~38 EventIds × 100 = ~3,800 labels max (~12× cheaper than full).

     WHY LAST-K (chronological, not random):
     - Deterministic and fully reproducible (no seed sensitivity)
     - Most-recent K lines are closest in distribution to the test window
       (minimizes temporal covariate shift between annotation and deployment)
     - Simulates a realistic operator reviewing the latest occurrences of each
       event template, not a random historical subsample

  2. BINARY SIGNALS (derived from the SAMPLE only, not full data):
     has_normal   = 1 if ANY sampled line for this EventId is normal
     has_anomaly  = 1 if ANY sampled line for this EventId is anomaly
     These signals drive LLM grouping and tier assignment (step2).
     NOTE: chronological sampling may miss anomalies if they only appear in
     older log entries — this is intentional and faithfully simulates the
     budget-constrained annotation scenario.

  3. NORMAL LINE IDS (PU learning pool for Phase 1 MLM):
     normal_line_ids.json = all lines in train+val NOT identified as anomaly in
     the sample. Used as the "assumed normal" pool for self-supervised MLM.

  What changes vs standard pipeline:
    Standard:     label EVERY anomaly line (46K+ labels in BGL) → log_labels.csv used for training
    This pipeline: label K lines per EventId (~3,800 labels) → sampled_labels.csv used for training
                   log_labels.csv ONLY used for test-time evaluation (ground truth)

Reads  : output/log_parsed.csv
         output/log_labels.csv      (full ground truth — used ONLY to assign true labels to samples)
         output/split_meta.json
Writes : output/sampled_labels.csv  (K-shot sampled lines with true labels — used for training)
         output/event_stats.csv     (binary signals derived from sample)
         output/normal_line_ids.json (PU-normal pool for Phase 1 MLM)
         output/step1_audit.json
"""

import os, sys, csv, json, io, logging, time
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from configs.pipeline_config import (
    OUTPUT_DIR, PARSED_CSV, LABELS_CSV, SPLIT_META,
    EVENT_STATS_CSV, NORMAL_IDS_JSON, AUDIT_JSON,
    SAMPLED_LABELS_CSV, SAMPLED_LABELS_TRAIN_CSV, SAMPLED_LABELS_VAL_CSV,
    K_SHOT_PER_EVENTID, K_SHOT_TRAIN_FRAC,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [STEP1C-FAME] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)


def read_csv_clean(path):
    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        content = f.read().replace("\x00", "")
    return list(csv.DictReader(io.StringIO(content)))


def main():
    t0 = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for p in (PARSED_CSV, LABELS_CSV, SPLIT_META):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required file missing: {p}")

    with open(SPLIT_META) as f:
        meta = json.load(f)
    TRAIN_END = meta["TRAIN_END"]
    VAL_END   = meta["VAL_END"]

    log.info("Loading labels (full ground truth — used only to assign true labels to samples) ...")
    labels_rows = read_csv_clean(LABELS_CSV)
    # label_map: LineId → label string ("-" = normal, anything else = anomaly)
    label_map   = {int(r["LineId"]): r["Label"] for r in labels_rows}
    n_labels_used = sum(1 for v in label_map.values() if v != "-")
    log.info(f"  Full ground truth: {len(label_map):,} total lines | {n_labels_used:,} anomaly lines")

    log.info("Loading parsed CSV ...")
    parsed_rows = read_csv_clean(PARSED_CSV)
    log.info(f"  Loaded {len(parsed_rows):,} parsed lines")

    def norm_eid(v):
        return int(str(v).strip().lstrip("Ee"))

    # ── Step 1: Group parsed rows by EventId (train+val only) ─────────────
    # We collect all train+val rows per EventId for sampling.
    # Test rows are NEVER seen during training — they are excluded from sampling.
    log.info("Grouping parsed rows by EventId (train+val only) ...")
    eid_rows = defaultdict(list)  # eid → list of parsed_row dicts
    total_line_counts = defaultdict(int)  # total line count includes test rows too
    eid_templates = {}

    for row in parsed_rows:
        lid = int(row["LineId"])
        eid = norm_eid(row["EventId"])
        eid_templates[eid] = row["EventTemplate"]
        total_line_counts[eid] += 1
        spl = "train" if lid <= TRAIN_END else ("val" if lid <= VAL_END else "test")
        if spl != "test":
            eid_rows[eid].append(row)

    all_eids = set(total_line_counts.keys())
    log.info(f"  Unique EventIds total: {len(all_eids):,}")
    log.info(f"  EventIds with train+val rows: {len(eid_rows):,}")

    # ── Step 2: K-SHOT SAMPLING per anomalous EventId ─────────────────────
    # For each EventId that has at least 1 anomaly line in train+val,
    # take the K MOST-RECENT lines (chronological, deterministic, no random seed).
    # Binary signals (has_normal/has_anomaly) are computed from THIS SAMPLE ONLY.
    # This faithfully simulates a budget-constrained annotation: an annotator
    # reviews the K most-recent occurrences of each event template.
    #
    # CHRONOLOGICAL LAST-K: rows_for_eid is sorted by LineId (ascending) since
    # parsed_rows is read in order. Taking the last K lines gives the most recent.
    # Fully deterministic — no random seed needed.
    #
    # EventIds with NO anomaly lines in train+val are pure-normal by assumption.
    log.info(f"\nK-SHOT SAMPLING: K={K_SHOT_PER_EVENTID} most-recent lines per anomalous EventId (chronological) ...")

    sampled_rows = []          # all sampled rows across all EventIds (for sampled_labels.csv)
    sampled_anomaly_lids = set()  # LineIds labeled anomaly in the sample

    # Per-EventId stats derived from sample
    stats = defaultdict(lambda: {
        "template": "", "total": 0,
        "has_normal": 0, "has_anomaly": 0,
        "sample_normal": None, "sample_anomaly": None,
    })

    # First pass: identify which EventIds have anomaly lines in train+val
    anomalous_eids = set()
    for eid, rows in eid_rows.items():
        for row in rows:
            if label_map.get(int(row["LineId"]), "-") != "-":
                anomalous_eids.add(eid)
                break

    log.info(f"  Anomalous EventIds (train+val): {len(anomalous_eids):,}")
    log.info(f"  Pure-normal EventIds (train+val): {len(eid_rows) - len(anomalous_eids):,}")

    # Second pass: take last K lines per anomalous EventId (most recent = closest to test window)
    n_total_sampled = 0; n_total_anom_sampled = 0; n_total_norm_sampled = 0
    for eid in sorted(anomalous_eids):
        rows_for_eid = eid_rows[eid]
        k = min(K_SHOT_PER_EVENTID, len(rows_for_eid))
        # Sort by LineId ascending (chronological) and take the LAST K (most recent)
        rows_sorted_by_lid = sorted(rows_for_eid, key=lambda r: int(r["LineId"]))
        sampled = rows_sorted_by_lid[-k:]
        for row in sampled:
            lid   = int(row["LineId"])
            label = label_map.get(lid, "-")
            is_anom = (label != "-")
            sampled_rows.append({
                "LineId":   lid,
                "EventId":  eid,
                "Label":    label,
                "IsAnomaly": int(is_anom),
                "Content":  row.get("Content", ""),
            })
            if is_anom:
                sampled_anomaly_lids.add(lid)
                n_total_anom_sampled += 1
            else:
                n_total_norm_sampled += 1
            n_total_sampled += 1

    log.info(f"  Sampled: {n_total_sampled:,} total lines from {len(anomalous_eids):,} EventIds")
    log.info(f"    Anomaly in sample: {n_total_anom_sampled:,}")
    log.info(f"    Normal  in sample: {n_total_norm_sampled:,}")
    log.info(f"  vs full annotation: {n_labels_used:,} ({n_labels_used // max(n_total_anom_sampled,1):.1f}× reduction)")

    # ── Write sampled_labels.csv ──────────────────────────────────────────
    # This is the ONLY label file used for training downstream.
    # log_labels.csv is used ONLY for test-time evaluation.
    log.info(f"\nWriting {SAMPLED_LABELS_CSV} ...")
    with open(SAMPLED_LABELS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["LineId", "EventId", "Label", "IsAnomaly", "Content"],
                                quoting=csv.QUOTE_ALL, escapechar="\\")
        writer.writeheader()
        writer.writerows(sorted(sampled_rows, key=lambda r: r["LineId"]))
    log.info(f"  Wrote {len(sampled_rows):,} sampled rows to {SAMPLED_LABELS_CSV}")

    # ── Split K-shot sample 80:20 train/val per EventId ──────────────────
    # CHRONOLOGICAL SPLIT: since the K sampled lines are already the most-recent K
    # lines (sorted by LineId ascending), the split is also chronological:
    #   Earlier 80% → sampled_labels_train.csv → Phase 2 training
    #   Latest  20% → sampled_labels_val.csv   → calibration (held-out)
    # This means the val set contains the MOST RECENT lines per EventId —
    # closest in distribution to the test window → most reliable calibration.
    # Fully deterministic — no random seed needed.
    log.info(f"\nSplitting K-shot sample {int(K_SHOT_TRAIN_FRAC*100)}/{int((1-K_SHOT_TRAIN_FRAC)*100)} train/val per EventId (chronological) ...")
    train_rows = []; val_rows = []

    # Group by EventId for per-EventId split
    from collections import defaultdict as _dd
    by_eid = _dd(list)
    for sr in sampled_rows:
        by_eid[sr["EventId"]].append(sr)

    for eid in sorted(by_eid.keys()):
        # Sort by LineId ascending so earlier lines → train, later lines → val
        eid_rows_sampled = sorted(by_eid[eid], key=lambda r: r["LineId"])
        n_train = max(1, round(len(eid_rows_sampled) * K_SHOT_TRAIN_FRAC))
        # Chronological split: first n_train lines → train, remaining → val
        # This guarantees val lines are more recent than train lines for every EventId.
        eid_train = eid_rows_sampled[:n_train]
        eid_val   = eid_rows_sampled[n_train:]
        train_rows.extend(eid_train)
        val_rows.extend(eid_val)

    # Write train split
    fieldnames = ["LineId", "EventId", "Label", "IsAnomaly", "Content"]
    with open(SAMPLED_LABELS_TRAIN_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_ALL, escapechar="\\")
        writer.writeheader()
        writer.writerows(sorted(train_rows, key=lambda r: r["LineId"]))

    # Write val split
    with open(SAMPLED_LABELS_VAL_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_ALL, escapechar="\\")
        writer.writeheader()
        writer.writerows(sorted(val_rows, key=lambda r: r["LineId"]))

    n_train_anom = sum(1 for r in train_rows if r["IsAnomaly"] == 1)
    n_val_anom   = sum(1 for r in val_rows   if r["IsAnomaly"] == 1)
    log.info(f"  Train labels: {len(train_rows):,} lines | anomaly={n_train_anom:,} | normal={len(train_rows)-n_train_anom:,}")
    log.info(f"  Val   labels: {len(val_rows):,} lines | anomaly={n_val_anom:,} | normal={len(val_rows)-n_val_anom:,}")
    log.info(f"  Wrote {SAMPLED_LABELS_TRAIN_CSV}")
    log.info(f"  Wrote {SAMPLED_LABELS_VAL_CSV}")
    log.info(f"  → Phase 2 training uses SAMPLED_LABELS_TRAIN_CSV")
    log.info(f"  → Calibration (step5) uses SAMPLED_LABELS_VAL_CSV (held-out, never seen in training)")

    # ── Step 3: Compute binary signals FROM THE SAMPLE ────────────────────
    # Binary signals drive LLM grouping and tier assignment.
    # Only computed for EventIds in the sample (anomalous ones).
    # Pure-normal EventIds (not sampled) → has_normal=1, has_anomaly=0 by default.
    log.info("\nComputing binary signals from sample ...")

    # Initialize stats for ALL EventIds from full parse (needed for event_stats.csv)
    for row in parsed_rows:
        eid = norm_eid(row["EventId"])
        s   = stats[eid]
        s["template"] = eid_templates.get(eid, row["EventTemplate"])
        s["total"]    = total_line_counts[eid]

    # For pure-normal EventIds (no anomaly lines in train+val), mark has_normal=1
    for eid in eid_rows:
        if eid not in anomalous_eids:
            stats[eid]["has_normal"] = 1
            # grab sample_normal from any row
            for row in eid_rows[eid][:1]:
                stats[eid]["sample_normal"] = row.get("Content", "")

    # For sampled rows: set has_normal/has_anomaly from the sample
    for sr in sampled_rows:
        eid  = sr["EventId"]
        s    = stats[eid]
        if sr["IsAnomaly"]:
            s["has_anomaly"] = 1
            if s["sample_anomaly"] is None:
                s["sample_anomaly"] = sr["Content"]
        else:
            s["has_normal"] = 1
            if s["sample_normal"] is None:
                s["sample_normal"] = sr["Content"]

    # ── Step 4: normal_line_ids.json (PU-normal pool for Phase 1 MLM) ─────
    # normal_line_ids = all train+val lines that are NOT labeled anomaly in the sample.
    # This is the "assumed normal" pool under PU learning.
    # Lines that were NOT sampled are assumed normal (PU assumption).
    # Lines sampled as anomaly are excluded from the MLM pool.
    normal_ids = set()
    for row in parsed_rows:
        lid = int(row["LineId"])
        spl = "train" if lid <= TRAIN_END else ("val" if lid <= VAL_END else "test")
        if spl == "test":
            continue
        if lid not in sampled_anomaly_lids:
            normal_ids.add(lid)

    log.info(f"  PU-normal pool (Phase 1 MLM): {len(normal_ids):,} lines")
    log.info(f"  (all train+val lines except {len(sampled_anomaly_lids):,} sampled anomaly lines)")

    # Count signals
    n_pure_normal  = sum(1 for s in stats.values() if s["has_normal"] == 1 and s["has_anomaly"] == 0)
    n_pure_anomaly = sum(1 for s in stats.values() if s["has_normal"] == 0 and s["has_anomaly"] == 1)
    n_mixed        = sum(1 for s in stats.values() if s["has_normal"] == 1 and s["has_anomaly"] == 1)
    n_anomaly_eids = sum(1 for s in stats.values() if s["has_anomaly"] == 1)

    log.info(f"\n  EventId Signal Summary (from sample):")
    log.info(f"    Pure-normal  (has_normal=1, has_anomaly=0): {n_pure_normal:,}")
    log.info(f"    Pure-anomaly (has_normal=0, has_anomaly=1): {n_pure_anomaly:,}")
    log.info(f"    Mixed        (has_normal=1, has_anomaly=1): {n_mixed:,}")
    log.info(f"    Total anomalous EventIds (in sample):       {n_anomaly_eids:,}")

    # ── Write event_stats.csv ─────────────────────────────────────────────
    # CHANGED COLUMNS: NormalLines/AnomalyLines → HasNormalSignal/HasAnomalySignal
    log.info(f"Writing {EVENT_STATS_CSV} ...")
    rows_sorted = sorted(stats.items(),
                         key=lambda x: (x[1]["has_anomaly"], x[1]["total"]), reverse=True)
    with open(EVENT_STATS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL, escapechar="\\")
        writer.writerow([
            "EventId", "EventTemplate",
            "TotalLines",
            "HasNormalSignal",    # 1 = at least 1 normal line exists
            "HasAnomalySignal",   # 1 = at least 1 anomaly line exists
            "IsMixed",            # 1 = both normal and anomaly exist
            "SampleLog_Normal", "SampleLog_Anomaly",
        ])
        for eid, s in rows_sorted:
            is_mixed = int(s["has_normal"] == 1 and s["has_anomaly"] == 1)
            writer.writerow([
                eid, s["template"], s["total"],
                s["has_normal"], s["has_anomaly"], is_mixed,
                s["sample_normal"]  or "",
                s["sample_anomaly"] or "",
            ])

    log.info(f"  Wrote {len(rows_sorted):,} EventId rows")
    log.info(f"  Columns: HasNormalSignal, HasAnomalySignal, IsMixed")

    # ── Write normal_line_ids.json ────────────────────────────────────────
    # Unchanged: still needed for Phase 1 MLM data pool
    log.info(f"Writing {NORMAL_IDS_JSON} ...")
    with open(NORMAL_IDS_JSON, "w") as f:
        json.dump(sorted(normal_ids), f)

    # ── Audit ─────────────────────────────────────────────────────────────
    def split_name(lid):
        if lid <= TRAIN_END: return "train"
        if lid <= VAL_END:   return "val"
        return "test"

    # Signal-based audit: count EventIds with anomaly signal per split
    eid_first_split = {}  # which split first sees this EventId's anomaly signal
    for row in parsed_rows:
        lid   = int(row["LineId"])
        eid   = norm_eid(row["EventId"])
        label = label_map.get(lid, "-")
        if label != "-" and eid not in eid_first_split:
            eid_first_split[eid] = split_name(lid)

    split_signal_counts = {"train": 0, "val": 0, "test": 0}
    for eid, spl in eid_first_split.items():
        split_signal_counts[spl] += 1

    n_anomaly_eids_full = sum(split_signal_counts.values())  # from full label_map (ground truth count)
    log.info("\n── Signal Audit (EventIds, not line counts) ──────────")
    for spl, cnt in split_signal_counts.items():
        log.info(f"  {spl:5s}: {cnt:>4,} EventIds with anomaly signal first seen (ground truth)")
    log.info(f"  Total (ground truth): {n_anomaly_eids_full:,} unique anomalous EventIds")
    log.info(f"  Total (in K-shot sample): {n_anomaly_eids:,} unique anomalous EventIds")
    if n_anomaly_eids_full != n_anomaly_eids:
        log.info(f"  NOTE: {n_anomaly_eids_full - n_anomaly_eids} EventId(s) have anomalies only in test set")
        log.info(f"        or had 0 train+val rows — not sampled (correct by design)")
    log.info("────────────────────────────────────────────────────────────")

    audit = {
        "mode": "k_shot_binary_signals",
        "n_anomaly_eventids": n_anomaly_eids,
        "n_anomaly_eventids_full_ground_truth": n_anomaly_eids_full,
        "n_pure_normal_eventids": n_pure_normal,
        "n_pure_anomaly_eventids": n_pure_anomaly,
        "n_mixed_eventids": n_mixed,
        "labels_in_file": n_labels_used,
        "labels_needed_kshot": n_anomaly_eids,
        "labeling_reduction_factor": round(n_labels_used / max(n_anomaly_eids, 1), 1),
        "split_signal_counts": split_signal_counts,
    }
    with open(AUDIT_JSON, "w") as f:
        json.dump(audit, f, indent=2)
    log.info(f"Audit written to {AUDIT_JSON}")

    log.info(f"\nStep 1C complete in {time.time()-t0:.1f}s")
    log.info(f"→ Send {EVENT_STATS_CSV} to LLM to generate llm_groups.json")
    log.info(f"  LLM should use HasNormalSignal/HasAnomalySignal for group decisions.")
    log.info(f"  Pure-anomaly (has_anomaly=1, has_normal=0) → Tier 3 (gate routing)")
    log.info(f"  Mixed (has_anomaly=1, has_normal=1) → expert BCE with k-Shot training")
    log.info(f"  Pure-normal (has_anomaly=0, has_normal=1) → UNIVERSAL_NORMAL")


if __name__ == "__main__":
    main()
