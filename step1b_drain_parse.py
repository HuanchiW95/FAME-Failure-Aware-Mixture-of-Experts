#!/usr/bin/env python3
"""
step1b_drain_parse.py -- Drain3 parse of TRAIN+VAL logs.

Reads  : output/stripped_lines.json
         output/split_meta.json
Writes : output/log_parsed.csv
         output/drain_state.pkl
"""
import os, sys, csv, json, pickle, logging, time, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from configs.pipeline_config import (
    OUTPUT_DIR, PARSED_CSV, SPLIT_META, DRAIN_STATE,
    DRAIN_SIM_TH, DRAIN_DEPTH
)
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [STEP1B-FAME] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

_METADATA_RE = re.compile(
    r'^(?:'
    r'\d{4}[.\-/]\d{2}[.\-/]\d{2}'
    r'|\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}[\.\d]*'
    r'|\d{2}:\d{2}:\d{2}[\.,\d]*'
    r'|\d{2}/\d{2}/\d{4}'
    r'|\d{10,}'
    r'|\d{13,}'
    r'|\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(?::\d+)?'
    r'|[0-9a-fA-F]{2}(?::[0-9a-fA-F]{2}){5}'
    r'|[A-Za-z]\d{1,3}-[A-Za-z0-9\-:.]+'
    r'|0x[0-9a-fA-F]+'
    r'|\d+'
    r')$'
)


def extract_message(content, drain_input, template):
    """
    Extract the semantic message from a log line using the Drain template as a guide.
    Scans template tokens for the first non-wildcard, non-metadata token and slices
    drain_input from that position onward.
    """
    template_tokens  = template.split()
    drain_tokens     = drain_input.split()
    msg_start = 0
    found = False
    for i, t in enumerate(template_tokens):
        if t == "<*>" or _METADATA_RE.match(t):
            continue
        msg_start = i
        found = True
        break
    if not found:
        return drain_input
    if msg_start > 0 and msg_start < len(drain_tokens):
        return " ".join(drain_tokens[msg_start:])
    return drain_input


def main():
    t0 = time.time()
    try:
        from drain3 import TemplateMiner
        from drain3.template_miner_config import TemplateMinerConfig
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "drain3", "--quiet"])
        from drain3 import TemplateMiner
        from drain3.template_miner_config import TemplateMinerConfig

    stripped_path = os.path.join(OUTPUT_DIR, "stripped_lines.json")
    for p in (stripped_path, SPLIT_META):
        if not os.path.exists(p): raise FileNotFoundError(f"Required: {p}")

    with open(stripped_path, "r", encoding="utf-8") as f: stripped = json.load(f)
    with open(SPLIT_META) as f: meta = json.load(f)
    VAL_END = meta["VAL_END"]

    config = TemplateMinerConfig()
    config.drain_sim_th   = DRAIN_SIM_TH
    config.drain_depth    = DRAIN_DEPTH
    for _attr in ("parametrize_numeric_tokens",
                  "drain_parametrize_numeric_tokens",
                  "parametrize_numeric"):
        try:
            setattr(config, _attr, True)
        except Exception:
            pass
    miner = TemplateMiner(config=config)

    log.info(f"Drain3: sim_th={DRAIN_SIM_TH} depth={DRAIN_DEPTH}")

    def _strip_numeric_prefix(text):
        """Strip leading metadata tokens before Drain."""
        tokens = text.split()
        start = 0
        for j, t in enumerate(tokens):
            if _METADATA_RE.match(t):
                start = j + 1
            else:
                break
        result = " ".join(tokens[start:]) if start > 0 else text
        return result if result.strip() else text

    results = []; skipped = 0; total = len(stripped)
    report_every = max(1, total // 20)

    for i, (lid_str, content) in enumerate(sorted(stripped.items(), key=lambda x: int(x[0]))):
        lid = int(lid_str)
        if lid > VAL_END: skipped += 1; continue

        drain_input = content

        result   = miner.add_log_message(drain_input)
        template = result["template_mined"]
        results.append({
            "LineId":        lid,
            "EventId":       result["cluster_id"],
            "EventTemplate": template,
            "Content":       content,
            "Message":       extract_message(content, drain_input, template),
        })
        if (i + 1) % report_every == 0:
            log.info(f"  Parsed {i+1:,}/{total:,} | {len(miner.drain.id_to_cluster)} templates")

    log.info(f"Parsed {len(results):,} | Skipped {skipped:,} test lines")
    log.info(f"Total Drain templates: {len(miner.drain.id_to_cluster)}")

    if results:
        log.info("\n  Sample (first 3 results):")
        for r in results[:3]:
            log.info(f"  Content : {r['Content'][:80]}")
            log.info(f"  Template: {r['EventTemplate'][:80]}")
            log.info(f"  Message : {r['Message'][:80]}")
            log.info("")

    with open(PARSED_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f,
            fieldnames=["LineId", "EventId", "EventTemplate", "Content", "Message"],
            quoting=csv.QUOTE_ALL, escapechar="\\")
        writer.writeheader(); writer.writerows(results)
    log.info(f"Wrote {PARSED_CSV}")

    with open(DRAIN_STATE, "wb") as f: pickle.dump(miner, f)
    log.info(f"Drain state saved to {DRAIN_STATE}")

    stripped_path_full = os.path.join(OUTPUT_DIR, "stripped_lines.json")
    if os.path.exists(stripped_path_full):
        os.remove(stripped_path_full)
        log.info("Removed temporary stripped_lines.json")

    log.info(f"Step 1B complete in {time.time()-t0:.1f}s")

if __name__ == "__main__": main()
