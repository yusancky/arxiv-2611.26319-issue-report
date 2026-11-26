# Tier 0 CPU probe — result summary

Paired comparison of `is_converged()` reductions on the released pc-dfc code (no training, `learn=False`).

| dataset | condition | n | t median | t p90 | t max | hit max | frac over tol (median) |
|---|---|---:|---:|---:|---:|---:|---:|
| synthetic | baseline | 1 | 212 | 212 | 212 | 0 | 99.9% |
| synthetic | fixed | 1 | 260 | 260 | 260 | 0 | 0.0% |

Paired `t_fixed - t_baseline`: n=1, min=48, median=48.0, max=48.

## Conclusion boundary

This probe only shows whether the reduction operator changes the number of dynamics steps and the per-sample change norms at termination. It does **not** establish any effect on training accuracy or on the paper's empirical conclusions; that requires Tier 2 (seeded full-training reruns).

If `t` is identical for both conditions, that is a valid result and must be reported as-is (do not invent a difference).

See `env.txt`, `records.jsonl`, `summary.json` for full provenance.
