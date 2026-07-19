#!/usr/bin/env python3
"""
step1_run.py -- Orchestrator for Step 1.
Runs step1a → step1b → step1c.

Step 1c now performs TWO operations:
  1. K-shot sampling: randomly samples up to K=100 lines per anomalous EventId
     → output/sampled_labels.csv  (used for training in steps 3a, 4a)
  2. Binary signal extraction from sample → event_stats.csv (for LLM grouping)
  3. PU-normal pool → normal_line_ids.json (for Phase 1 MLM)

log_labels.csv (full 46K) is ONLY used for test-time evaluation.
sampled_labels.csv is the ONLY label source used in training.

"""
import os, sys, subprocess, logging, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [STEP1-FAME] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

def run(script, desc):
    log.info(f"\n{'='*55}\n  {desc}\n{'='*55}")
    log.info(f"  (output printed directly to terminal)")
    t0 = time.time()
    r = subprocess.run([sys.executable, script], cwd=os.path.dirname(os.path.abspath(__file__)))
    if r.returncode != 0: raise RuntimeError(f"{script} failed")
    log.info(f"  Done in {time.time()-t0:.1f}s")

def main():
    run("step1a_strip_labels.py", "Step 1A: Strip labels + split")
    run("step1b_drain_parse.py",  "Step 1B: Drain3 parse")
    run("step1c_build_stats.py",  "Step 1C: Build binary signals")
    log.info("\nStep 1 complete. Send output/event_stats.csv to LLM → llm_groups.json → final_groups.json")
    log.info("Then run: python step3_run.py")

if __name__ == "__main__": main()
