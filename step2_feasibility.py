#!/usr/bin/env python3
"""
./step2_feasibility.py -- Feasibility check adapted for binary signals.

KEY CHANGE: Uses HasNormalSignal / HasAnomalySignal columns instead of
NormalLines / AnomalyLines. Groups EventIds into three tiers:
  - pure_anomaly (HasAnomalySignal=1, HasNormalSignal=0) → Tier 3
  - mixed (HasAnomalySignal=1, HasNormalSignal=1) → Tier 2 or standard
  - pure_normal (HasAnomalySignal=0, HasNormalSignal=1) → UNIVERSAL_NORMAL

This file generates a feasibility report to guide LLM grouping (llm_groups.json).
"""
import os, sys, csv, json, io, re, logging, time
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from configs.pipeline_config import (
    OUTPUT_DIR, EVENT_STATS_CSV, FINAL_GROUPS, DISTINCTIVENESS_THRESHOLD
)
LLM_GROUPS_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "llm_groups.json")
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [STEP2-FAME] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

def main():
    t0 = time.time()
    if not os.path.exists(EVENT_STATS_CSV):
        raise FileNotFoundError(f"Required: {EVENT_STATS_CSV} — run step1_run.py first")

    with open(EVENT_STATS_CSV, newline="", encoding="utf-8", errors="ignore") as f:
        rows = list(csv.DictReader(io.StringIO(f.read().replace("\x00", ""))))

    log.info(f"Loaded {len(rows):,} EventIds from {EVENT_STATS_CSV}")

    pure_normal  = []  # HasNormalSignal=1, HasAnomalySignal=0
    pure_anomaly = []  # HasNormalSignal=0, HasAnomalySignal=1
    mixed        = []  # HasNormalSignal=1, HasAnomalySignal=1

    for r in rows:
        has_n = int(r.get("HasNormalSignal", 0))
        has_a = int(r.get("HasAnomalySignal", 0))
        eid   = int(r["EventId"])
        total = int(r.get("TotalLines", 0))
        tmpl  = r.get("EventTemplate", "")
        sample_n = r.get("SampleLog_Normal", "")
        sample_a = r.get("SampleLog_Anomaly", "")
        entry = {"eid": eid, "total": total, "template": tmpl,
                 "sample_normal": sample_n, "sample_anomaly": sample_a}
        if has_n == 1 and has_a == 0:
            pure_normal.append(entry)
        elif has_n == 0 and has_a == 1:
            pure_anomaly.append(entry)
        elif has_n == 1 and has_a == 1:
            mixed.append(entry)

    log.info(f"\n  K-Shot EventId Signal Summary:")
    log.info(f"    Pure-normal  (→ UNIVERSAL_NORMAL):  {len(pure_normal):,} EventIds")
    log.info(f"    Pure-anomaly (→ Tier 3, gate route): {len(pure_anomaly):,} EventIds")
    log.info(f"    Mixed        (→ expert BCE K-shot):  {len(mixed):,} EventIds")
    log.info(f"\n    Total labeling cost: {len(pure_anomaly)+len(mixed):,} labels needed")
    log.info(f"    (1 per anomalous EventId — review SampleLog_Anomaly for each)")

    # Show top pure-anomaly EventIds by total lines (highest priority for specialists)
    log.info(f"\n  Top 10 pure-anomaly EventIds (by total lines):")
    for e in sorted(pure_anomaly, key=lambda x: x["total"], reverse=True)[:10]:
        log.info(f"    EventId={e['eid']:>5} | lines={e['total']:>8,} | {e['template'][:70]}")

    # Show mixed EventIds (need expert BCE)
    log.info(f"\n  Mixed EventIds (need K-shot BCE training):")
    for e in sorted(mixed, key=lambda x: x["total"], reverse=True)[:15]:
        log.info(f"    EventId={e['eid']:>5} | lines={e['total']:>8,} | {e['template'][:60]}")
        if e["sample_anomaly"]: log.info(f"      Anomaly sample: {e['sample_anomaly'][:80]}")

    report = {
        "mode": "K_shot_binary_signals",
        "n_pure_normal": len(pure_normal),
        "n_pure_anomaly": len(pure_anomaly),
        "n_mixed": len(mixed),
        "labels_needed": len(pure_anomaly) + len(mixed),
        "pure_anomaly_eventids": [e["eid"] for e in pure_anomaly],
        "mixed_eventids": [e["eid"] for e in mixed],
        "grouping_instructions": {
            "pure_anomaly": "borrow_strategy='pure_anomaly', is_pure_anomaly=true",
            "mixed": "borrow_strategy='borrow' or 'standard', is_pure_anomaly=true/false",
            "pure_normal": "class_id=1 (UNIVERSAL_NORMAL)",
        }
    }
    report_path = os.path.join(OUTPUT_DIR, "step2_feasibility_kshot.json")
    with open(report_path, "w") as f: json.dump(report, f, indent=2)
    log.info(f"\nReport written to {report_path}")
    log.info(f"\n{'='*62}")
    log.info(f"  NEXT: Send output/event_stats.csv to LLM with this prompt:")
    log.info(f"{'='*62}")
    prompt = """
You are a log analysis expert for HPC and distributed systems.

Below is a CSV of log event templates from a system log dataset.
Each row contains:
  - EventId: a unique integer
  - EventTemplate: the Drain3 template (wildcards shown as <*>)
  - TotalLines: total number of log lines matching this template
  - HasNormalSignal: 1 if at least one normal log line exists, else 0
  - HasAnomalySignal: 1 if at least one anomalous log line exists, else 0
  - IsMixed: 1 if both normal and anomalous lines exist
  - SampleLog_Normal: one actual normal log line (if any)
  - SampleLog_Anomaly: one actual anomalous log line (if any)

YOUR TASK:
Read the templates and sample logs. Identify the distinct failure
mechanisms present in this dataset. Group EventIDs by failure mechanism.

RULES:
1. Base groupings on the FAILURE MECHANISM implied by the log content,
   not on template syntax or severity tokens (RAS, KERNEL, INFO, FATAL).
2. One group must be UNIVERSAL_NORMAL — contains EventIDs with HasAnomalySignal=0.
3. All other groups are specialists — each represents one specific failure mechanism.
4. The number of groups is YOUR decision. Use as many as the content warrants.
5. When in doubt, assign to UNIVERSAL_NORMAL.
6. For each specialist group set borrow_strategy:
   - "pure_anomaly": HasNormalSignal=0 for ALL EventIds (gate routing = detection)
   - "borrow":  HasNormalSignal=0 for specialist's own EventIds, but IsMixed exists
   - "standard": any EventId in the group has HasNormalSignal=1

[ATTACH output/event_stats.csv HERE]

OUTPUT: strict JSON only.
{
  "groups": [
    {
      "name": "UPPER_SNAKE_CASE_FAILURE_MECHANISM",
      "event_ids": [<int>, ...],
      "is_pure_anomaly": true|false,
      "borrow_strategy": "pure_anomaly"|"borrow"|"standard",
      "rationale": "<one sentence: what failure mechanism unifies these templates>"
    }
  ]
}
"""
    for line in prompt.strip().split("\n"):
        log.info(f"  {line}")
    log.info(f"\n  Then save LLM output as: llm_groups.json → convert to final_groups.json")
    log.info(f"  Then: python step3_run.py")
    log.info(f"{'='*62}")
    # Phase 2: Validate LLM output and produce final_groups.json
    if os.path.exists(LLM_GROUPS_JSON):
        log.info(f"\n{'='*62}")
        log.info(f"  llm_groups.json found — validating and producing final_groups.json")
        log.info(f"{'='*62}")
        _validate_and_finalize(rows, pure_normal, pure_anomaly, mixed)
    else:
        log.info(f"\nllm_groups.json not found at {LLM_GROUPS_JSON}")
        log.info(f"  Create it from LLM output, then re-run: python step2_feasibility.py")

    log.info(f"\nStep 2 complete in {time.time()-t0:.1f}s")


def _validate_and_finalize(rows, pure_normal, pure_anomaly, mixed):
    """Validate llm_groups.json and produce final_groups.json (k-shot binary signal version)."""
    # Build event_stats dict from rows (using binary signals)
    event_stats = {}
    for r in rows:
        eid = int(r["EventId"])
        event_stats[eid] = {
            "has_normal":     int(r.get("HasNormalSignal", 0)),
            "has_anomaly":    int(r.get("HasAnomalySignal", 0)),
            "total":          int(r.get("TotalLines", 0)),
            "sample_normal":  r.get("SampleLog_Normal", "").strip(),
            "sample_anomaly": r.get("SampleLog_Anomaly", "").strip(),
            "template":       r.get("EventTemplate", "").strip(),
        }
    all_eids = set(event_stats.keys())

    with open(LLM_GROUPS_JSON, "r", encoding="utf-8") as f:
        raw = f.read()
    raw = re.sub(r"/\*.*?\*/", "", raw, flags=re.DOTALL)
    raw = re.sub(r"//[^\n]*", "", raw)
    raw = re.sub(r",\s*([}\]])", r"\1", raw)
    llm_data = json.loads(raw)
    groups   = llm_data["groups"]
    for g in groups:
        g["event_ids"] = [int(e) for e in g["event_ids"]]
    log.info(f"  Loaded {len(groups)} groups from llm_groups.json")

    # Expand UNIVERSAL_NORMAL to include all unassigned EventIds
    specialist_eids  = set(e for g in groups if g["name"] != "UNIVERSAL_NORMAL" for e in g["event_ids"])
    universal_group  = next((g for g in groups if g["name"] == "UNIVERSAL_NORMAL"), None)
    if universal_group is None:
        universal_group = {"name": "UNIVERSAL_NORMAL", "event_ids": [], "rationale": "Auto-constructed"}
        groups.append(universal_group)
    universal_group["event_ids"] = sorted(e for e in all_eids if e not in specialist_eids)

    # Integrity check
    assigned = [e for g in groups for e in g["event_ids"]]
    dupes    = [e for e, c in Counter(assigned).items() if c > 1]
    if dupes: raise RuntimeError(f"Duplicate EventIDs: {dupes[:10]}")
    missing  = all_eids - set(assigned)
    if missing: log.warning(f"  Unassigned EventIDs (added to UNIVERSAL_NORMAL): {sorted(missing)[:10]}")

    # Validate + auto-repair each specialist using binary signals
    specialists = [g for g in groups if g is not universal_group]
    dissolved   = []
    for g in list(specialists):
        eids     = g["event_ids"]
        has_any_anom = any(event_stats.get(e, {}).get("has_anomaly", 0) for e in eids)
        has_any_norm = any(event_stats.get(e, {}).get("has_normal",  0) for e in eids)

        if not has_any_anom:
            log.warning(f"  AUTO-REPAIR: '{g['name']}' has no anomaly signal → dissolving to UNIVERSAL_NORMAL")
            universal_group["event_ids"].extend(g["event_ids"])
            specialists.remove(g); dissolved.append(g["name"]); continue

        # Determine borrow_strategy from binary signals ONLY.
        # The LLM-set borrow_strategy is intentionally ignored here — the code
        # always recomputes it from has_any_norm/has_any_anom to avoid contradictions
        # (e.g. LLM sets "pure_anomaly" for a mixed group).
        if not has_any_norm:
            # Pure-anomaly group: all EventIds have HasNormalSignal=0
            # Check distinctiveness vs UNIVERSAL_NORMAL before accepting
            spec_samples = [event_stats[e]["sample_anomaly"] for e in eids if event_stats.get(e, {}).get("sample_anomaly")]
            univ_samples = [event_stats[e]["sample_normal"]  for e in universal_group["event_ids"][:500] if event_stats.get(e, {}).get("sample_normal")]
            sim = 0.0
            if spec_samples and univ_samples:
                try:
                    from sklearn.feature_extraction.text import TfidfVectorizer
                    from sklearn.metrics.pairwise import cosine_similarity
                    vec   = TfidfVectorizer(analyzer="word", ngram_range=(1,2), min_df=1)
                    tfidf = vec.fit_transform(spec_samples + univ_samples)
                    sim   = float(cosine_similarity(tfidf[:len(spec_samples)], tfidf[len(spec_samples):]).mean())
                except Exception as ex:
                    log.warning(f"  TF-IDF failed ({ex}) — defaulting to pure_anomaly")
            if sim >= DISTINCTIVENESS_THRESHOLD:
                log.warning(f"  AUTO-REPAIR: '{g['name']}' too similar to UNIVERSAL_NORMAL (sim={sim:.4f}) → dissolving")
                universal_group["event_ids"].extend(g["event_ids"])
                specialists.remove(g); dissolved.append(g["name"] + " [low-distinctiveness]"); continue
            # Pure-anomaly: always set strategy=pure_anomaly (gate routing = detection)
            g["borrow_strategy"] = "pure_anomaly"
            g["is_pure_anomaly"]  = True
            log.info(f"  OK: '{g['name']}' [pure-anomaly, pure_anomaly, sim={sim:.4f}]")
        else:
            # Mixed group: at least one EventId has HasNormalSignal=1
            # Always use standard strategy (Phase 1 MLM + Phase 2 BCE)
            g["borrow_strategy"] = "standard"
            g["is_pure_anomaly"]  = False
            log.info(f"  OK: '{g['name']}' [mixed, standard]")

    # Build final_groups.json
    universal_class_id = 1
    u_eids = universal_group["event_ids"]
    final_classes = [{
        "class_id": universal_class_id, "class_name": "UNIVERSAL_NORMAL",
        "event_ids": u_eids, "is_pure_anomaly": False, "borrow_strategy": "standard",
        "rationale": universal_group.get("rationale", "Universal normal baseline"),
    }]
    for i, g in enumerate(specialists, start=2):
        final_classes.append({
            "class_id":        i,
            "class_name":      g["name"],
            "event_ids":       g["event_ids"],
            "is_pure_anomaly": g.get("is_pure_anomaly", False),
            "borrow_strategy": g.get("borrow_strategy", "standard"),
            "rationale":       g.get("rationale", ""),
        })

    output = {
        "num_classes":        len(final_classes),
        "universal_class_id": universal_class_id,
        "classes":            final_classes,
        "auto_repaired":      dissolved,
        "discovery_method":   "llm_kshot_binary_signals",
        "mode":               "k_shot",
    }
    with open(FINAL_GROUPS, "w") as f: json.dump(output, f, indent=2)
    log.info(f"\n  final_groups.json written: {len(final_classes)} classes")
    log.info(f"  UNIVERSAL_NORMAL: {len(u_eids):,} EventIds")
    for cls in final_classes[1:]:
        tag = f" [is_pure={cls['is_pure_anomaly']}, strategy={cls['borrow_strategy']}]"
        log.info(f"  {cls['class_name']:<40}: {len(cls['event_ids']):,} EventIds{tag}")
    if dissolved: log.info(f"  Auto-dissolved: {dissolved}")
    log.info(f"  Next: python step3_run.py")


if __name__ == "__main__": main()
