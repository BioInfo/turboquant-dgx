#!/usr/bin/env python3
"""Second batch: edge cases and extra combos to reach 50+ experiments."""

import json
import os
import re
import subprocess
import time

INFER_PY = os.path.join(os.path.dirname(__file__), "infer.py")
RESULTS_TSV = os.path.join(os.path.dirname(__file__), "results.tsv")
PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")

def get_next_id():
    with open(RESULTS_TSV) as f:
        lines = [l for l in f.readlines() if l.strip() and not l.startswith("experiment_id")]
    return len(lines) + 1

def set_config(num_bits, quantize_values, codebook_iterations, use_qjl, qjl_projection_dim):
    with open(INFER_PY) as f:
        code = f.read()
    new_config = f'''CONFIG = {{
    "num_bits": {num_bits},              # 2, 3, or 4
    "quantize_values": {quantize_values},    # True = quantize both K and V
    "codebook_iterations": {codebook_iterations}, # Lloyd-Max iterations
    "use_qjl": {use_qjl},          # QJL error correction
    "qjl_projection_dim": {qjl_projection_dim},  # QJL projection dimensions
}}'''
    pattern = r'CONFIG = \{[^}]+\}'
    code = re.sub(pattern, new_config, code)
    with open(INFER_PY, 'w') as f:
        f.write(code)

def run_experiment(config, exp_id, notes):
    set_config(**config)
    env = os.environ.copy()
    env["TRITON_PTXAS_PATH"] = "/usr/local/cuda/bin/ptxas"
    env["PYTHONPATH"] = PROJECT_ROOT
    print(f"\nExp {exp_id}: {config} | {notes}")
    try:
        result = subprocess.run(["python3", INFER_PY], capture_output=True, text=True, timeout=90, env=env)
        if result.returncode != 0:
            print(f"  CRASH: {result.stderr[-150:]}")
            record(exp_id, config, None, "crash", notes)
            return
        metrics = json.loads(result.stdout.strip().split("\n")[-1])
        print(f"  cos={metrics['cosine_sim']} comp={metrics['compression_ratio']} tput={metrics['throughput_tok_s']} vram={metrics['peak_vram_mb']}")
        record(exp_id, config, metrics, "keep", notes)
    except subprocess.TimeoutExpired:
        print(f"  TIMEOUT")
        record(exp_id, config, None, "timeout", notes)
    except Exception as e:
        print(f"  ERROR: {e}")
        record(exp_id, config, None, "crash", notes)

def record(exp_id, config, metrics, status, notes):
    if metrics:
        line = (f"{exp_id}\t{config['num_bits']}\t{config['quantize_values']}\t"
                f"{config['codebook_iterations']}\t{config['use_qjl']}\t{config['qjl_projection_dim']}\t"
                f"{metrics['cosine_sim']}\t{metrics['compression_ratio']}\t"
                f"{metrics['throughput_tok_s']}\t{metrics['peak_vram_mb']}\t{status}\t{notes}")
    else:
        line = (f"{exp_id}\t{config['num_bits']}\t{config['quantize_values']}\t"
                f"{config['codebook_iterations']}\t{config['use_qjl']}\t{config['qjl_projection_dim']}\t"
                f"N/A\tN/A\tN/A\tN/A\t{status}\t{notes}")
    with open(RESULTS_TSV, "a") as f:
        f.write(line + "\n")

def main():
    experiments = [
        # Low codebook with QJL combos
        ({"num_bits": 2, "quantize_values": True, "codebook_iterations": 50, "use_qjl": True, "qjl_projection_dim": 128},
         "2-bit min iters + QJL 128 (fast+corrected)"),
        ({"num_bits": 3, "quantize_values": True, "codebook_iterations": 50, "use_qjl": True, "qjl_projection_dim": 128},
         "3-bit min iters + QJL 128"),
        ({"num_bits": 4, "quantize_values": True, "codebook_iterations": 50, "use_qjl": True, "qjl_projection_dim": 32},
         "4-bit min iters + QJL 32"),
        # Mixed: qv=False + low codebook + QJL
        ({"num_bits": 2, "quantize_values": False, "codebook_iterations": 50, "use_qjl": True, "qjl_projection_dim": 64},
         "2-bit qv=F min iters QJL 64"),
        ({"num_bits": 3, "quantize_values": False, "codebook_iterations": 100, "use_qjl": True, "qjl_projection_dim": 64},
         "3-bit qv=F cb=100 QJL 64"),
        ({"num_bits": 4, "quantize_values": False, "codebook_iterations": 100, "use_qjl": True, "qjl_projection_dim": 64},
         "4-bit qv=F cb=100 QJL 64"),
        # High codebook no QJL combos we missed
        ({"num_bits": 3, "quantize_values": False, "codebook_iterations": 500, "use_qjl": False, "qjl_projection_dim": 64},
         "3-bit qv=F cb=500 no QJL"),
        ({"num_bits": 3, "quantize_values": False, "codebook_iterations": 100, "use_qjl": False, "qjl_projection_dim": 64},
         "3-bit qv=F cb=100 no QJL"),
    ]

    print(f"Running {len(experiments)} additional experiments")
    exp_id = get_next_id()
    for config, notes in experiments:
        run_experiment(config, exp_id, notes)
        exp_id += 1
    set_config(4, True, 300, False, 64)
    print(f"\nDone! Config restored to baseline.")

if __name__ == "__main__":
    main()
