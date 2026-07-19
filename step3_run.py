#!/usr/bin/env python3
"""
step3_run.py -- Train gate + selector.
"""
import os, sys, subprocess, logging, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from configs.pipeline_config import LOGS_DIR
from pathlib import Path
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [STEP3-1SHOT] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
Path(LOGS_DIR).mkdir(parents=True, exist_ok=True)

def run_script(script, log_name, desc):
    log_path = os.path.join(LOGS_DIR, log_name)
    log.info(f"  {desc}")
    log.info(f"  Progress: tail -f {log_path}")
    t0 = time.time()
    with open(log_path, "w") as lf:
        r = subprocess.run([sys.executable, script],
                           stdout=lf, stderr=subprocess.STDOUT, env=os.environ,
                           cwd=os.path.dirname(os.path.abspath(__file__)))
    if r.returncode != 0: raise RuntimeError(f"{script} failed — see {log_path}")
    log.info(f"  Done in {time.time()-t0:.1f}s")

def run_ddp(script, log_name, desc, n_gpus):
    log_path = os.path.join(LOGS_DIR, log_name)
    log.info(f"  {desc} [{n_gpus} GPUs]")
    log.info(f"  Progress: tail -f {log_path}")
    t0 = time.time()
    with open(log_path, "w") as lf:
        r = subprocess.run(
            [sys.executable, script],
            stdout=lf, stderr=subprocess.STDOUT, env=os.environ,
            cwd=os.path.dirname(os.path.abspath(__file__)))
    if r.returncode != 0: raise RuntimeError(f"{script} failed — see {log_path}")
    log.info(f"  Done in {time.time()-t0:.1f}s")

def main():
    import torch
    n_gpus = 1
    log.info(f"Detected {n_gpus} GPU(s)")
    run_script("step3a_preprocess.py", "step3a.log", "Step 3A: Gate+Selector data prep")
    run_ddp("step3b_train_gate.py", "step3b_gate.log", "Step 3B: Train gate", n_gpus)
    run_ddp("step3c_train_selector.py", "step3c_selector.log", "Step 3C: Train selector", n_gpus)
    log.info("\nStep 3 complete. Next: python step4_run.py")

if __name__ == "__main__": main()
