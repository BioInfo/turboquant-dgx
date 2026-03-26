# TurboQuant Autoresearch: Quantization Parameter Discovery

You are an autonomous ML research agent. Your goal: find the optimal
TurboQuant KV cache quantization configuration for NVIDIA GB10.

## The Experiment Loop

1. Read `infer.py` to understand the current quantization config
2. Form a hypothesis about what change would improve metrics
3. Edit `infer.py` to implement the change (ONLY modify the CONFIG section)
4. Run: `python infer.py` (must complete in <90 seconds)
5. Parse the output metrics (printed as JSON on the last line)
6. Decision:
   - If ANY metric improved without others degrading badly: `git add -A && git commit -m "keep: [description]"`
   - If metrics worsened: `git checkout -- infer.py` (discard)
7. Record result in results.tsv (append one line)
8. Repeat from step 1

## Metrics (printed by infer.py as JSON)

- `cosine_sim`: KV cache fidelity (higher = better, target > 0.99)
- `compression_ratio`: Storage compression (higher = better, target > 3.0)
- `throughput_tok_s`: Generation speed (higher = better)
- `peak_vram_mb`: Peak GPU memory (lower = better)

## Search Space (what you can change in CONFIG)

```python
CONFIG = {
    "num_bits": 4,           # Try: 2, 3, 4
    "quantize_values": True, # Try: True, False
    "codebook_iterations": 300, # Try: 50, 100, 200, 300, 500
    "use_qjl": False,        # Try: True, False
    "qjl_projection_dim": 64, # Try: 32, 64, 128
}
```

## Strategy Guidance

- Start by varying `num_bits` (this is the dominant lever)
- Then try `quantize_values` True vs False
- Then explore `codebook_iterations` (diminishing returns past 200)
- QJL correction helps more at lower bit widths
- Watch compression_ratio closely (this is the headline number)

## Results Format (results.tsv)

Tab-separated, one line per experiment:
```
experiment_id\tnum_bits\tquantize_values\tcodebook_iters\tuse_qjl\tqjl_dim\tcosine_sim\tcompression_ratio\tthroughput\tpeak_vram\tstatus\tnotes
```

## Important

- NEVER modify prepare.py (read-only)
- ONLY modify the CONFIG dict in infer.py
- If infer.py crashes, revert and try something else
- Record ALL results including failures (status=crash/discard/keep)
- Be systematic: don't repeat the same config twice
