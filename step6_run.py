#!/usr/bin/env python3
"""
step6_run.py -- Inference + Evaluation.
"""
import os, sys, time, argparse, subprocess, logging
from datetime import datetime, timedelta
from pathlib import Path
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from configs.pipeline_config import LOGS_DIR, SCORES_PT, RESULTS_JSON, MULTI_GPU_INFERENCE

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [STEP6-1SHOT] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
Path(LOGS_DIR).mkdir(parents=True, exist_ok=True)

def run_script(script, log_name, desc):
    log_path = os.path.join(LOGS_DIR, log_name)
    log.info(f"  {desc}")
    log.info(f"  Progress: tail -f {log_path}")
    t0 = time.time()
    with open(log_path, "w") as lf:
        r = subprocess.run([sys.executable, script], stdout=lf, stderr=subprocess.STDOUT, env=os.environ,
                           cwd=os.path.dirname(os.path.abspath(__file__)))
    if r.returncode != 0: raise RuntimeError(f"{script} failed -- see {log_path}")
    log.info(f"  Done in {time.time()-t0:.1f}s")

def run_ddp(script, log_name, desc, n_gpus):
    log_path = os.path.join(LOGS_DIR, log_name)
    log.info(f"  {desc} [{n_gpus} GPUs]")
    log.info(f"  Progress: tail -f {log_path}")
    t0 = time.time()
    with open(log_path, "w") as lf:
        r = subprocess.run(
            [sys.executable, script],
            stdout=lf, stderr=subprocess.STDOUT,
            cwd=os.path.dirname(os.path.abspath(__file__)))
    if r.returncode != 0: raise RuntimeError(f"{script} failed -- see {log_path}")
    log.info(f"  Done in {str(timedelta(seconds=int(time.time()-t0)))}")

def main(args):
    t_start = time.time()
    n_gpus = 1
    if n_gpus == 0: raise RuntimeError("No CUDA GPUs detected")
    log.info(f"Step 6 (FAME) | {n_gpus} GPU(s) | {datetime.now().strftime('%Y-%m-%d %H:%M')}")

    if args.skip_infer and os.path.exists(SCORES_PT):
        log.info(f"  --skip_infer: {SCORES_PT} exists, skipping inference.")
    else:
        if MULTI_GPU_INFERENCE and n_gpus > 1:
            run_ddp("step6a_inference.py", "step6a_inference.log",
                    "Inference: gate → selector → expert [DDP]", n_gpus)
        else:
            run_script("step6a_inference.py", "step6a_inference.log",
                       "Inference: gate → selector → expert [single GPU]")

    if args.skip_eval and os.path.exists(RESULTS_JSON):
        log.info(f"  --skip_eval: {RESULTS_JSON} exists, skipping evaluation.")
    else:
        run_script("step6b_evaluate.py", "step6b_evaluate.log", "Evaluate: F1 + per-expert + routing")

    log.info(f"\nStep 6 complete in {str(timedelta(seconds=int(time.time()-t_start)))}")
    log.info(f"Results: {RESULTS_JSON}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip_infer", action="store_true")
    parser.add_argument("--skip_eval",  action="store_true")
    main(parser.parse_args())
