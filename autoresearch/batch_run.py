#!/usr/bin/env python3
"""Batch experiment runner for autoresearch.
Modifies CONFIG in infer.py, runs it, parses output, appends to results.tsv.
"""
import json
import os
import re
import subprocess
import sys

INFER_PY = os.path.join(os.path.dirname(__file__), "infer.py")
RESULTS_TSV = os.path.join(os.path.dirname(__file__), "results.tsv")
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

def count_experiments():
    with open(RESULTS_TSV) as f:
        return sum(1 for line in f) - 1  # subtract header

def set_config(num_bits, quantize_values, codebook_iterations, use_qjl, qjl_projection_dim, eval_context):
    with open(INFER_PY) as f:
        code = f.read()
    new_config = f'''CONFIG = {{
    "num_bits": {num_bits},              # 1, 2, 3, 4, 5, 6, 8
    "quantize_values": {quantize_values},    # True = quantize both K and V
    "codebook_iterations": {codebook_iterations}, # Lloyd-Max iterations
    "use_qjl": {use_qjl},          # QJL error correction
    "qjl_projection_dim": {qjl_projection_dim},  # QJL projection dimensions
    "eval_context": {eval_context},      # Context length for evaluation
}}'''
    code = re.sub(r'CONFIG = \{[^}]+\}', new_config, code)
    with open(INFER_PY, 'w') as f:
        f.write(code)

def run_experiment(exp_id, num_bits, quantize_values, codebook_iterations, use_qjl, qjl_projection_dim, eval_context, notes):
    set_config(num_bits, quantize_values, codebook_iterations, use_qjl, qjl_projection_dim, eval_context)

    env = os.environ.copy()
    env["TRITON_PTXAS_PATH"] = "/usr/local/cuda/bin/ptxas"
    env["PYTHONPATH"] = PROJECT_ROOT

    try:
        result = subprocess.run(
            ["python3", INFER_PY],
            capture_output=True, text=True, timeout=90, env=env,
            cwd=os.path.dirname(INFER_PY),
        )
        output = result.stdout.strip().split('\n')[-1] if result.stdout.strip() else ""
        if output.startswith('{'):
            data = json.loads(output)
            status = "keep"
            line = f"{exp_id}\t{num_bits}\t{quantize_values}\t{codebook_iterations}\t{use_qjl}\t{qjl_projection_dim}\t{data['cosine_sim']}\t{data['compression_ratio']}\t{data['throughput_tok_s']}\t{data['peak_vram_mb']}\t{status}\t{notes}"
        else:
            status = "crash"
            err_snippet = result.stderr[-200:].replace('\n', ' ').replace('\t', ' ') if result.stderr else "no output"
            line = f"{exp_id}\t{num_bits}\t{quantize_values}\t{codebook_iterations}\t{use_qjl}\t{qjl_projection_dim}\t\t\t\t\t{status}\t{notes}: {err_snippet}"
    except subprocess.TimeoutExpired:
        status = "timeout"
        line = f"{exp_id}\t{num_bits}\t{quantize_values}\t{codebook_iterations}\t{use_qjl}\t{qjl_projection_dim}\t\t\t\t\t{status}\t{notes}: exceeded 90s"
    except Exception as e:
        status = "crash"
        line = f"{exp_id}\t{num_bits}\t{quantize_values}\t{codebook_iterations}\t{use_qjl}\t{qjl_projection_dim}\t\t\t\t\t{status}\t{notes}: {str(e)}"

    with open(RESULTS_TSV, 'a') as f:
        f.write(line + '\n')

    print(f"  [{exp_id}] bits={num_bits} qv={quantize_values} cb={codebook_iterations} qjl={use_qjl} dim={qjl_projection_dim} ctx={eval_context} -> {status}")
    return status

def main():
    start_id = count_experiments() + 1
    exp_id = start_id

    experiments = json.loads(sys.argv[1])

    for exp in experiments:
        run_experiment(
            exp_id,
            exp["num_bits"],
            exp["quantize_values"],
            exp["codebook_iterations"],
            exp["use_qjl"],
            exp["qjl_projection_dim"],
            exp.get("eval_context", 4096),
            exp.get("notes", ""),
        )
        exp_id += 1

    print(f"\nCompleted {exp_id - start_id} experiments (IDs {start_id}-{exp_id-1})")

if __name__ == "__main__":
    main()
