#!/usr/bin/env python3
"""Batch sweep runner for TurboQuant autoresearch.

Modifies CONFIG in infer.py, runs it, parses JSON output, appends to results.tsv.
"""

import json
import os
import re
import subprocess
import sys
import time

INFER_PY = os.path.join(os.path.dirname(__file__), "infer.py")
RESULTS_TSV = os.path.join(os.path.dirname(__file__), "results.tsv")
PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")

# Read current experiment count from results.tsv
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

    # Replace CONFIG block
    pattern = r'CONFIG = \{[^}]+\}'
    code = re.sub(pattern, new_config, code)

    with open(INFER_PY, 'w') as f:
        f.write(code)

def run_experiment(config, exp_id, notes):
    num_bits = config["num_bits"]
    quantize_values = config["quantize_values"]
    codebook_iters = config["codebook_iterations"]
    use_qjl = config["use_qjl"]
    qjl_dim = config["qjl_projection_dim"]

    set_config(num_bits, quantize_values, codebook_iters, use_qjl, qjl_dim)

    env = os.environ.copy()
    env["TRITON_PTXAS_PATH"] = "/usr/local/cuda/bin/ptxas"
    env["PYTHONPATH"] = PROJECT_ROOT

    print(f"\n{'='*60}")
    print(f"Experiment {exp_id}: bits={num_bits} qv={quantize_values} cb={codebook_iters} qjl={use_qjl} qjl_dim={qjl_dim}")
    print(f"Notes: {notes}")
    print(f"{'='*60}")

    t0 = time.time()
    try:
        result = subprocess.run(
            ["python3", INFER_PY],
            capture_output=True, text=True, timeout=90, env=env
        )
        elapsed = time.time() - t0

        if result.returncode != 0:
            print(f"  CRASHED ({elapsed:.1f}s): {result.stderr[-200:]}")
            record(exp_id, config, None, "crash", notes + f" | stderr: {result.stderr[-100:]}")
            return None

        # Parse last line as JSON
        lines = result.stdout.strip().split("\n")
        metrics = json.loads(lines[-1])
        print(f"  OK ({elapsed:.1f}s): cos={metrics['cosine_sim']} comp={metrics['compression_ratio']} "
              f"tput={metrics['throughput_tok_s']} vram={metrics['peak_vram_mb']}")
        record(exp_id, config, metrics, "keep", notes)
        return metrics

    except subprocess.TimeoutExpired:
        print(f"  TIMEOUT (>90s)")
        record(exp_id, config, None, "timeout", notes)
        return None
    except Exception as e:
        print(f"  ERROR: {e}")
        record(exp_id, config, None, "crash", notes + f" | {e}")
        return None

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
    experiments = []

    # Phase 1: num_bits sweep with quantize_values=False (already have True from manual runs)
    for bits in [4, 3, 2]:
        experiments.append(({"num_bits": bits, "quantize_values": False, "codebook_iterations": 300,
                           "use_qjl": False, "qjl_projection_dim": 64},
                           f"quantize_values=False sweep, {bits}-bit"))

    # Phase 2: codebook_iterations sweep for each bit width
    for bits in [4, 3, 2]:
        for cb in [50, 100, 200, 500]:
            experiments.append(({"num_bits": bits, "quantize_values": True, "codebook_iterations": cb,
                               "use_qjl": False, "qjl_projection_dim": 64},
                               f"codebook sweep, {bits}-bit, iters={cb}"))

    # Phase 3: codebook_iterations sweep with quantize_values=False
    for bits in [4, 2]:
        for cb in [50, 200, 500]:
            experiments.append(({"num_bits": bits, "quantize_values": False, "codebook_iterations": cb,
                               "use_qjl": False, "qjl_projection_dim": 64},
                               f"codebook sweep qv=False, {bits}-bit, iters={cb}"))

    # Phase 4: QJL sweep
    for bits in [4, 3, 2]:
        for qjl_dim in [32, 64, 128]:
            experiments.append(({"num_bits": bits, "quantize_values": True, "codebook_iterations": 300,
                               "use_qjl": True, "qjl_projection_dim": qjl_dim},
                               f"QJL sweep, {bits}-bit, dim={qjl_dim}"))

    # Phase 5: QJL with quantize_values=False
    for bits in [2, 3]:
        for qjl_dim in [32, 128]:
            experiments.append(({"num_bits": bits, "quantize_values": False, "codebook_iterations": 300,
                               "use_qjl": True, "qjl_projection_dim": qjl_dim},
                               f"QJL qv=False, {bits}-bit, dim={qjl_dim}"))

    # Phase 6: QJL + different codebook iterations
    for bits in [2, 3]:
        for cb in [100, 500]:
            experiments.append(({"num_bits": bits, "quantize_values": True, "codebook_iterations": cb,
                               "use_qjl": True, "qjl_projection_dim": 64},
                               f"QJL+codebook, {bits}-bit, iters={cb}"))

    # Phase 7: Best combo candidates
    experiments.append(({"num_bits": 2, "quantize_values": True, "codebook_iterations": 500,
                        "use_qjl": True, "qjl_projection_dim": 128},
                       "best 2-bit candidate: max iters + QJL 128"))
    experiments.append(({"num_bits": 3, "quantize_values": True, "codebook_iterations": 500,
                        "use_qjl": True, "qjl_projection_dim": 128},
                       "best 3-bit candidate: max iters + QJL 128"))
    experiments.append(({"num_bits": 4, "quantize_values": True, "codebook_iterations": 500,
                        "use_qjl": True, "qjl_projection_dim": 128},
                       "best 4-bit candidate: max iters + QJL 128"))
    experiments.append(({"num_bits": 2, "quantize_values": False, "codebook_iterations": 500,
                        "use_qjl": True, "qjl_projection_dim": 128},
                       "2-bit qv=False max iters + QJL 128"))
    experiments.append(({"num_bits": 3, "quantize_values": False, "codebook_iterations": 500,
                        "use_qjl": True, "qjl_projection_dim": 128},
                       "3-bit qv=False max iters + QJL 128"))

    print(f"Total experiments planned: {len(experiments)}")
    exp_id = get_next_id()

    for config, notes in experiments:
        run_experiment(config, exp_id, notes)
        exp_id += 1

    # Restore baseline config
    set_config(4, True, 300, False, 64)
    print(f"\nDone! {len(experiments)} experiments completed. Config restored to baseline.")


if __name__ == "__main__":
    main()
