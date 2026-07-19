#!/usr/bin/env python3
"""
/step1a_strip_labels.py -- Strip labels from BGL.log, assign split.
Identical to main pipeline step1a. Outputs to /output/.
"""
import os, sys, csv, json, logging, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from configs.pipeline_config import (
    RAW_LOG, OUTPUT_DIR, LABELS_CSV, SPLIT_META,
    TRAIN_RATIO, VAL_RATIO
)
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [STEP1A-FAME] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

def main():
    t0 = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if not os.path.exists(RAW_LOG):
        raise FileNotFoundError(f"Raw log not found: {RAW_LOG}")
    log.info(f"Reading {RAW_LOG} ...")
    labels_map = {}; stripped = {}; line_count = 0
    with open(RAW_LOG, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            raw_line = raw_line.rstrip("\n")
            if not raw_line.strip(): continue
            line_count += 1
            parts = raw_line.split(None, 1)
            labels_map[line_count] = parts[0]
            stripped[line_count]   = parts[1] if len(parts) > 1 else ""
    N = line_count
    TRAIN_END = int(TRAIN_RATIO * N); VAL_END = int(VAL_RATIO * N)
    log.info(f"Total: {N:,} | TRAIN_END={TRAIN_END:,} | VAL_END={VAL_END:,}")
    def split_name(lid):
        if lid <= TRAIN_END: return "train"
        if lid <= VAL_END:   return "val"
        return "test"
    counts = {s: {"total":0,"anomaly":0} for s in ["train","val","test"]}
    for lid, lbl in labels_map.items():
        s = split_name(lid); counts[s]["total"] += 1
        if lbl != "-": counts[s]["anomaly"] += 1
    for s, c in counts.items():
        log.info(f"  {s}: {c['total']:,} lines | {c['anomaly']:,} anomalies ({100*c['anomaly']/max(c['total'],1):.2f}%)")
    log.info(f"Writing {LABELS_CSV} ...")
    with open(LABELS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["LineId", "Label"])
        for lid in sorted(labels_map): w.writerow([lid, labels_map[lid]])
    with open(SPLIT_META, "w") as f:
        json.dump({"N": N, "TRAIN_END": TRAIN_END, "VAL_END": VAL_END, "split_counts": counts}, f, indent=2)
    stripped_path = os.path.join(OUTPUT_DIR, "stripped_lines.json")
    with open(stripped_path, "w", encoding="utf-8") as f: json.dump(stripped, f)
    log.info(f"Step 1A complete in {time.time()-t0:.1f}s")

if __name__ == "__main__": main()
