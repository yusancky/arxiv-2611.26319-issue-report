# Tier 0 CPU Probe Record (Apple M5)

Date: 2026-11-26.

"Tier 0" denotes the minimal-cost CPU probe stage: paired, untrained
`learn=False` runs of the released `run()` loop, recording stopping steps and
per-sample activation-change norms. Training and accuracy evaluation belong to
later stages.

Target: the released `run()` / `pc_step()` and `projectlib/dynamics.py`.
The baseline reduction is `jnp.min(dist) < tolerance`; the compared reduction
is `jnp.all(dist < tolerance)` in `dynamics_fixed.py`. These labels follow the
issue report. The probe compares the two reductions; it does not establish
which batch semantics the code authors intended.

## 1. Findings at a glance

- **Platform**: Apple M5 (arm64), 16 GiB RAM, macOS 27.3; CPU backend with `jax.devices()=[CpuDevice(id=0)]`.
- **Official command**: `.venv/bin/python tier0_cpu.py --data mnist,fashionmnist --seeds 0,1 --batches 3` (default `max_timesteps=5000`).
- **Scale**: 2 datasets × 2 seeds × 3 batches × 2 reductions = 24 `run()` calls, 12 paired runs.
- **Stopping steps**: baseline medians are 217 (MNIST) and 218 (FashionMNIST); the all-reduction medians are 269.5 and 274. The paired difference has min 47, median 53, max 65.
- **Terminal state**: at baseline termination a median 99.9% of samples still exceed tolerance; under the all-reduction the median is 0. These values are terminal snapshots, not trajectory evidence.
- **Step cap**: no run reached 5000 steps; the largest observed `t` is 280.

Because `jnp.all` implies `jnp.min` on the same trajectory, `t_fixed ≥ t_baseline`
is structurally guaranteed under paired states. The observed 47–65 step gaps
are empirical; they reflect the spread of per-sample convergence times. This
probe did not record per-sample first-crossing steps, so no distribution or
variance for that spread is available.

## 2. Contents

```
./
├── results/
│   ├── records.jsonl    # per-run records
│   ├── summary.json     # aggregates and paired difference
│   ├── REPORT.md        # generated summary
│   ├── env.txt          # run-time versions, backend, devices, seeds, hashes
│   ├── synthetic/       # synthetic input check
│   └── cap500/          # 500-step cap check
├── dynamics_fixed.py    # all-reduction copy
├── requirements.txt     # dependencies
├── tier0_cpu.py         # probe script
└── README.md
```

## 3. Method

The script requires the released code tree (`projectlib/`, `train-pcn.py`) at
runtime and locates it relative to its own directory.

What `tier0_cpu.py` does:

1. Sets `JAX_PLATFORMS=cpu` before importing jax.
2. Replicates `train-pcn.py:_create_single_model`: `nnx.split_rngs(rngs, splits=B, only="activations")` + `nnx.vmap` + `MLP([784,256,256,10], tanh)`. This construction gives `dist` shape `(B,)`.
3. Calls the released `pc_step(..., loss_fn=mse, learn=False)`. With `learn=False`, parameter updates are disabled; activation gradients are still computed because they are the dynamics update `v ← v − ∇E/τ`. The probe therefore follows the released dynamics path, not a forward-only surrogate.
4. Wraps `is_converged` in each module to record the `dist` vector at each convergence check; the stored value used in the artifacts is the last such vector. No full trajectory is retained.
5. For each `(dataset, seed, batch)`, restores identical initial weights and activities with `nnx.split` / `nnx.merge` before running the two reductions.
6. `run()` arguments: `nmodels=1, batched=True, tau=30, min_timesteps=5, max_timesteps=5000, tolerance=1e-2, tolerance_style="norm", learn=False, rclamp=one_hot(y), disable_tqdm=True`.

Weights were untrained and no nudging was used; each run used one input batch.
The covered path is the single-model batched branch; `nmodels>1`, the scalar
branch, `initialize_to_fp`, and `test_*` were outside the probe.

`dist` is per-sample. `jnp.min(dist)` is an extreme order statistic: one sample
below tolerance ends the baseline run, while `jnp.all(dist < tolerance)` waits
for every sample. The terminal `frac_over_tol` values quantify that difference
at the stopping step only. Without per-sample trajectories, transient crossings
that later reverse cannot be excluded.

## 4. Environment

| Item         | Value                       |
| ------------ | --------------------------- |
| Chip         | Apple M5                    |
| Architecture | arm64                       |
| Memory       | 16.0 GiB                    |
| OS           | macOS-27.3-arm64-arm-64bit  |
| Device       | `[CpuDevice(id=0)]`         |
| Backend      | cpu                         |
| Python       | 3.11.9                      |
| jax          | 0.5.3                       |
| jaxlib       | 0.5.3                       |
| flax         | 0.10.5                      |
| optax        | 0.2.4                       |
| numpy        | 2.2.4                       |
| torch        | 2.15.0 (data download only) |
| torchvision  | 0.29.2 (data download only) |
| tqdm         | 4.70.1                      |

## 5. Runs performed

| #   | Purpose                  | Command                                                                                                                    | Output dir           | Wall time               |
| --- | ------------------------ | -------------------------------------------------------------------------------------------------------------------------- | -------------------- | ----------------------- |
| 1   | synthetic input check    | `.venv/bin/python tier0_cpu.py --data synthetic --seeds 0 --batches 1 --max-timesteps 500 --out results/synthetic`         | `results/synthetic/` | 2.78 s                  |
| 2   | real-data probe, cap 500 | `.venv/bin/python tier0_cpu.py --data mnist,fashionmnist --seeds 0,1 --batches 3 --max-timesteps 500 --out results/cap500` | `results/cap500/`    | 41.7 s (incl. download) |
| 3   | official probe           | `.venv/bin/python tier0_cpu.py --data mnist,fashionmnist --seeds 0,1 --batches 3`                                          | `results/`           | 16.13 s                 |

Wall times are end-to-end per `run()` and include the first JIT-compiled step;
they are not a steady-state performance measurement. The synthetic check gave
baseline t=212 with `frac_over_tol=99.9%` and all-reduction t=260 with
`frac_over_tol=0`. In the cap-500 run, the all-reduction reached at most 280
steps and its step counts matched the official run.

## 6. Official results

From `results/summary.json` (`n=6` per dataset × condition):

| dataset      | condition | t median | t p90 | t max | hit_max | frac_over_tol median |
| ------------ | --------- | -------: | ----: | ----: | ------: | -------------------: |
| mnist        | baseline  |      217 |   218 |   218 |       0 |         0.9990234375 |
| mnist        | fixed     |    269.5 | 272.5 |   274 |       0 |                    0 |
| fashionmnist | baseline  |      218 |   221 |   223 |       0 |         0.9990234375 |
| fashionmnist | fixed     |      274 |   278 |   280 |       0 |                    0 |

Paired difference `_paired_t_diff_fixed_minus_baseline`: `n=12, min=47, median=53.0, max=65`.
All 24 records have `dist.shape=[1024]` and backend `cpu`; all `hit_max_timesteps=false`.

Section 3.1 of the companion report contains the surrogate `t=7 / t=36` with
its "illustrative surrogate, not a rerun" note. The numbers above are from the
released-model probe and are not a replacement for that illustration.

What this record supports: the min-reduction terminates while nearly every
sample still exceeds tolerance; the all-reduction continues until every sample
is below tolerance. What it does not support: a distribution of per-sample
convergence steps, a trajectory-level monotonicity check, any statement about
training updates or accuracy, or a claim about the intended batch semantics.

## 7. Reproduction

```bash
PYTHON=python3.11
$PYTHON -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install "jax==0.5.3" "jaxlib==0.5.3" "flax==0.10.5" \
            "optax==0.2.4" "numpy==2.2.4" tqdm
python tier0_cpu.py --data mnist,fashionmnist --seeds 0,1 --batches 3
```

The first run downloads MNIST / FashionMNIST into `data/`; `JAX_PLATFORMS=cpu`
is set by the script before jax is imported.
