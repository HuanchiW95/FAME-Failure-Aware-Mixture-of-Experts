#!/usr/bin/env python3
"""step4_run.py -- Train all experts."""
import os, sys, subprocess, logging, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from configs.pipeline_config import LOGS_DIR, FINAL_GROUPS, TRAINING_DATA
from pathlib import Path
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [STEP4-1SHOT] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
Path(LOGS_DIR).mkdir(parents=True, exist_ok=True)

def run_script(script, log_name, desc, args=None):
    log_path = os.path.join(LOGS_DIR, log_name)
    log.info(f"  {desc}")
    log.info(f"  Progress: tail -f {log_path}")
    t0 = time.time()
    cmd = [sys.executable, script] + (args or [])
    with open(log_path, "w") as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=os.environ,
                           cwd=os.path.dirname(os.path.abspath(__file__)))
    if r.returncode != 0: raise RuntimeError(f"{script} failed — see {log_path}")
    log.info(f"  Done in {time.time()-t0:.1f}s")

def run_ddp(script, log_name, desc, n_gpus, args=None):
    log_path = os.path.join(LOGS_DIR, log_name)
    log.info(f"  {desc} [{n_gpus} GPUs]")
    log.info(f"  Progress: tail -f {log_path}")
    t0 = time.time()
    cmd = [sys.executable, script] + (args or [])
    with open(log_path, "w") as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=os.environ,
                           cwd=os.path.dirname(os.path.abspath(__file__)))
    if r.returncode != 0: raise RuntimeError(f"{script} failed — see {log_path}")
    log.info(f"  Done in {time.time()-t0:.1f}s")

def main():
    import torch
    n_gpus = 1
    run_script("step4a_preprocess.py", "step4a.log", "Step 4A: Expert data prep (FAME)")
    with open(FINAL_GROUPS) as f: groups = json.load(f)
    for cls in groups["classes"]:
        cid = cls["class_id"]
        skip_p2 = os.path.exists(os.path.join(TRAINING_DATA, f"expert_{cid}_skip_phase2.flag"))
        has_data = os.path.exists(os.path.join(TRAINING_DATA, f"expert_{cid}_train_labeled.pt"))
        if skip_p2 and not has_data:
            log.info(f"  Expert {cid} ({cls['class_name']}): skip_phase2 + no data -- Tier 3, skipping training")
            continue
        run_ddp("step4b_train_expert.py", f"step4b_expert_{cid}.log",
                f"Step 4B: Expert {cid} ({cls['class_name']})", n_gpus,
                args=["--class_id", str(cid)])
    run_script("step4c_score_val.py", "step4c.log", "Step 4C: Score val sets")
    log.info("\nStep 4 complete. Next: python step5_calibrate.py")

if __name__ == "__main__": main()
