#!/usr/bin/env python3
"""Tier 0 CPU probe for the batch-wise convergence defect.

Runs the RELEASED run()/pc_step() code twice on the same model, same weights,
same input batch:
  - baseline : pc-dfc/projectlib/dynamics.py      (jnp.min reduction)
  - fixed    : ./dynamics_fixed.py                     (jnp.all reduction)

No training, no weight updates (learn=False throughout), no accuracy evaluation.

Quick synthetic check:
    python tier0_cpu.py --data synthetic --seeds 0 --batches 1 --max-timesteps 500
Full probe:
    python tier0_cpu.py --data mnist,fashionmnist --seeds 0,1 --batches 3
"""
from __future__ import annotations

import os

# Force the CPU backend BEFORE jax is imported. This script is intentionally
# backend-independent: results do not depend on which accelerator is present.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import copy
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = (HERE.parent / "pc-dfc").resolve()
if not (REPO / "projectlib" / "dynamics.py").exists():
    sys.exit("Cannot find the released code tree required by this probe.")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import numpy as np
import jax
import jax.nn as jnn
import jax.numpy as jnp
import jax.random as jrandom
from flax import nnx
import optax

import projectlib.dynamics as dyn_orig
import dynamics_fixed as dyn_fixed
from projectlib.models import MLP, Activation
from projectlib.utils import mse

MODULES = {"baseline": dyn_orig, "fixed": dyn_fixed}


# --------------------------------------------------------------------------- #
# dist: identical formula to is_converged() (norm style), used only for logging
# --------------------------------------------------------------------------- #
def compute_dist(activations, nmodels=1, batched=True):
    """Per-sample activation-change norm from the last two stored timepoints."""
    if len(activations[0]) < 2:
        return None
    leading_axes = int(nmodels > 1) + int(batched)
    dvs = jnp.array([
        jnp.sum((act[-1] - act[-2]) ** 2,
                axis=tuple(range(leading_axes, act[-1].ndim)))
        for act in activations])
    return jnp.sqrt(jnp.sum(dvs, axis=0))


def install_dist_probes(store):
    """Wrap each module's is_converged, recording the full dist trajectory."""
    for name, module in MODULES.items():
        original = module.is_converged

        def wrapper(activations, tolerance, tolerance_style,
                    nmodels=1, batched=False, _orig=original, _name=name):
            d = compute_dist(activations, nmodels, batched)
            if d is not None:
                t_check = len(activations[0]) - 1
                store.setdefault(_name, []).append((t_check, d))
            return _orig(activations, tolerance, tolerance_style, nmodels, batched)

        module.is_converged = wrapper


def summarize_trajectory(traj, tolerance):
    """Per-sample first-crossing and transient-recross statistics."""
    if not traj:
        return None
    times = np.asarray([x[0] for x in traj], dtype=int)
    arrs = np.stack([np.asarray(x[1]) for x in traj])
    below = arrs < tolerance
    crossed = below.any(axis=0)
    first_cross = np.full(arrs.shape[1], np.nan)
    if crossed.any():
        first_cross[crossed] = times[below.argmax(axis=0)[crossed]]
    upward_per_sample = (below[:-1] & ~below[1:]).sum(axis=0) if len(times) > 1 \
        else np.zeros(arrs.shape[1], dtype=int)
    return {
        "n_checks": int(len(times)),
        "check_t_min": int(times.min()),
        "check_t_max": int(times.max()),
        "n_crossed_by_end": int(crossed.sum()),
        "first_cross_min": float(np.nanmin(first_cross)) if crossed.any() else None,
        "first_cross_p50": float(np.nanmedian(first_cross)) if crossed.any() else None,
        "first_cross_p90": float(np.nanpercentile(first_cross, 90)) if crossed.any() else None,
        "first_cross_max": float(np.nanmax(first_cross)) if crossed.any() else None,
        "n_upward_recross": int(np.count_nonzero(upward_per_sample)),
        "max_upward_recross_per_sample": int(upward_per_sample.max()),
    }


# --------------------------------------------------------------------------- #
# Model: replicate train-pcn.py:_create_single_model (do NOT simplify the vmap)
# --------------------------------------------------------------------------- #
def build_model(seed, batch_size, lr=1e-5):
    rngs = nnx.Rngs(seed, activations=seed + 1)
    with nnx.split_rngs(rngs, splits=batch_size, only="activations"):
        state_axes = nnx.StateAxes({(Activation, "activations"): 0, ...: None})
        model = nnx.vmap(
            lambda r: MLP([784, 256, 256, 10],
                          activation_fn=nnx.tanh,
                          kernel_init_scale=1.0,
                          use_bias=True,
                          rngs=r),
            in_axes=(state_axes,), out_axes=state_axes)(rngs)
    opt = nnx.Optimizer(model, optax.sgd(lr), wrt=nnx.Param)  # unused when learn=False

    def step_fn(m, x, **kwargs):
        return dyn_orig.pc_step(m, opt, x, loss_fn=mse, **kwargs)

    return model, step_fn


# --------------------------------------------------------------------------- #
# Data: real MNIST/FashionMNIST, or synthetic input for a quick check
# --------------------------------------------------------------------------- #
def iter_batches(kinds, batch_size, n_batches, seed, data_dir):
    for kind in kinds:
        if kind == "synthetic":
            key = jrandom.PRNGKey(seed)
            for i in range(n_batches):
                key, kx, ky = jrandom.split(key, 3)
                x = jrandom.normal(kx, (batch_size, 784)) * 0.1
                y = jnn.one_hot(
                    jrandom.randint(ky, (batch_size,), 0, 10), 10)
                yield kind, i, x, y
            continue

        from torchvision import datasets, transforms
        mean, std = ((0.1307,), (0.3081,)) if kind == "mnist" \
            else ((0.2860,), (0.3530,))
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            transforms.Lambda(lambda t: t.reshape(-1)),
        ])
        cls = datasets.MNIST if kind == "mnist" else datasets.FashionMNIST
        ds = cls(str(data_dir), train=True, download=True, transform=tf)
        for i in range(n_batches):
            lo = i * batch_size
            hi = lo + batch_size
            xs = np.stack([np.asarray(ds[j][0].numpy(), dtype=np.float32)
                           for j in range(lo, hi)])
            ys = np.asarray([ds[j][1] for j in range(lo, hi)], dtype=np.int32)
            yield kind, i, jnp.asarray(xs), jnn.one_hot(jnp.asarray(ys), 10)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="synthetic",
                    help="comma-separated: synthetic,mnist,fashionmnist")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--batches", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--tolerance", type=float, default=1e-2)
    ap.add_argument("--min-timesteps", type=int, default=5)
    ap.add_argument("--max-timesteps", type=int, default=5000)
    ap.add_argument("--tau", type=float, default=30.0)
    ap.add_argument("--data-dir", default=str(HERE / "data"))
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()

    kinds = [k.strip() for k in args.data.split(",") if k.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    Path(args.data_dir).mkdir(parents=True, exist_ok=True)

    if jax.default_backend() != "cpu":
        print(f"WARNING: expected CPU backend, got {jax.default_backend()}",
              file=sys.stderr)

    store = {}
    trajectories = {}
    install_dist_probes(store)
    records = []
    t0 = time.time()

    for seed in seeds:
        model, step_fn = build_model(seed, args.batch_size)
        graphdef, state0 = nnx.split(model)

        for kind, bidx, x, y in iter_batches(kinds, args.batch_size,
                                             args.batches, seed, args.data_dir):
            for name, module in MODULES.items():
                # Restore identical weights AND identical initial activities.
                m = nnx.merge(graphdef, copy.deepcopy(state0))
                store.pop(name, None)
                timing = {"first": None, "total": 0.0, "n": 0}

                def timed_step_fn(mdl, x_in, **kwargs):
                    tic_step = time.perf_counter()
                    out = step_fn(mdl, x_in, **kwargs)
                    dt = time.perf_counter() - tic_step
                    timing["n"] += 1
                    if timing["first"] is None:
                        timing["first"] = dt
                    timing["total"] += dt
                    return out

                tic = time.time()
                _, _, _, t = module.run(
                    m, timed_step_fn, x,
                    nmodels=1, batched=True,
                    tau=args.tau,
                    min_timesteps=args.min_timesteps,
                    max_timesteps=args.max_timesteps,
                    tolerance=args.tolerance,
                    tolerance_style="norm",
                    learn=False,
                    rclamp=y,
                    disable_tqdm=True)
                wall = time.time() - tic

                traj = store.pop(name, [])
                traj_stats = summarize_trajectory(traj, args.tolerance)
                trajectories[f"{kind}_{seed}_{bidx}_{name}"] = (
                    np.stack([np.asarray(item[1]) for item in traj]) if traj
                    else np.empty((0, args.batch_size), dtype=np.float32))
                d = traj[-1][1] if traj else None
                if d is None:
                    dist_stats = None
                else:
                    arr = np.asarray(d)
                    dist_stats = {
                        "shape": list(arr.shape),
                        "min": float(arr.min()),
                        "max": float(arr.max()),
                        "mean": float(arr.mean()),
                        "p50": float(np.percentile(arr, 50)),
                        "p90": float(np.percentile(arr, 90)),
                        "p99": float(np.percentile(arr, 99)),
                        "n_over_tol": int((arr > args.tolerance).sum()),
                        "frac_over_tol": float((arr > args.tolerance).mean()),
                    }
                rec = {
                    "dataset": kind, "seed": seed, "batch": bidx,
                    "condition": name, "t": int(t),
                    "hit_max_timesteps": bool(t >= args.max_timesteps),
                    "dist": dist_stats,
                    "trajectory": traj_stats,
                    "wall_s": round(wall, 3),
                    "first_step_s": round(timing["first"], 4)
                    if timing["first"] is not None else None,
                    "step_time_s_total": round(timing["total"], 3),
                    "n_step_calls": timing["n"],
                    "tolerance": args.tolerance,
                    "min_timesteps": args.min_timesteps,
                    "max_timesteps": args.max_timesteps,
                    "tau": args.tau, "batch_size": args.batch_size,
                    "backend": str(jax.default_backend()),
                }
                records.append(rec)
                line = (f"{kind:<14} seed={seed} b={bidx} {name:<9} "
                        f"t={int(t):>5}{' (HIT MAX)' if rec['hit_max_timesteps'] else '':<10}"
                        f" wall={wall:6.2f}s")
                if dist_stats:
                    line += (f" d: min={dist_stats['min']:.4g} "
                             f"max={dist_stats['max']:.4g} "
                             f"over_tol={dist_stats['frac_over_tol']:.1%}")
                print(line, flush=True)

    with (out / "records.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    np.savez_compressed(out / "trajectories.npz", **trajectories)
    per_sample = {
        f"{r['dataset']}|{r['seed']}|{r['batch']}|{r['condition']}": r["trajectory"]
        for r in records
    }
    (out / "per_sample.json").write_text(json.dumps(per_sample, indent=2) + "\n")

    # ---- aggregate -------------------------------------------------------- #
    summary = {}
    for r in records:
        if r["dist"] is None:
            continue
        key = f"{r['dataset']}|{r['condition']}"
        summary.setdefault(key, {"t": [], "frac_over_tol": [], "hit_max": 0,
                                 "wall_s": [], "first_step_s": [],
                                 "step_time_s_total": []})
        s = summary[key]
        s["t"].append(r["t"])
        s["frac_over_tol"].append(r["dist"]["frac_over_tol"])
        s["hit_max"] += int(r["hit_max_timesteps"])
        s["wall_s"].append(r["wall_s"])
        if r["first_step_s"] is not None:
            s["first_step_s"].append(r["first_step_s"])
        s["step_time_s_total"].append(r["step_time_s_total"])
    for key, s in summary.items():
        t = np.asarray(s["t"], dtype=float)
        s.update({
            "n": len(t), "t_median": float(np.median(t)),
            "t_p90": float(np.percentile(t, 90)), "t_max": int(t.max()),
            "frac_over_tol_median": float(np.median(s["frac_over_tol"])),
            "wall_s_total": round(float(np.sum(s["wall_s"])), 2),
            "first_step_s_median": round(float(np.median(s["first_step_s"])), 4)
            if s["first_step_s"] else None,
            "step_time_s_total_median": round(
                float(np.median(s["step_time_s_total"])), 3),
        })
        del s["t"], s["frac_over_tol"], s["wall_s"], s["first_step_s"], s["step_time_s_total"]
    paired = {}
    for r in records:
        k = (r["dataset"], r["seed"], r["batch"])
        paired.setdefault(k, {})[r["condition"]] = r["t"]
    diffs = [v["fixed"] - v["baseline"] for v in paired.values()
             if "fixed" in v and "baseline" in v]
    summary["_paired_t_diff_fixed_minus_baseline"] = {
        "n": len(diffs),
        "min": int(min(diffs)) if diffs else None,
        "median": float(np.median(diffs)) if diffs else None,
        "max": int(max(diffs)) if diffs else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # ---- environment ------------------------------------------------------ #
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    dyn_hash = hashlib.sha256((REPO / "projectlib" / "dynamics.py").read_bytes()).hexdigest()
    env = [
        f"python          : {sys.version.split()[0]} ({platform.platform()})",
        f"machine         : {platform.machine()}",
        f"jax             : {jax.__version__}",
        f"jaxlib          : {__import__('jaxlib').__version__}",
        f"default_backend : {jax.default_backend()}",
        f"devices         : {jax.devices()}",
        f"flax            : {__import__('flax').__version__}",
        f"numpy           : {np.__version__}",
        f"tier0_cpu.py    : sha256 {script_hash}",
        f"released dynamics.py : sha256 {dyn_hash}",
        f"seeds           : {seeds}",
        f"data            : {kinds}",
        f"JAX_PLATFORMS   : {os.environ.get('JAX_PLATFORMS')}",
        f"total_wall_s    : {round(time.time() - t0, 2)}",
    ]
    (out / "env.txt").write_text("\n".join(env) + "\n")

    # ---- human-readable report ------------------------------------------- #
    lines = [
        "# Tier 0 CPU probe — result summary", "",
        "Paired comparison of `is_converged()` reductions on the released "
        "pc-dfc code (no training, `learn=False`).", "",
        "| dataset | condition | n | t median | t p90 | t max | hit max | "
        "frac over tol (median) |", "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in sorted(k for k in summary if not k.startswith("_")):
        ds, cond = key.split("|")
        s = summary[key]
        lines.append(
            f"| {ds} | {cond} | {s['n']} | {s['t_median']:.0f} | "
            f"{s['t_p90']:.0f} | {s['t_max']} | {s['hit_max']} | "
            f"{s['frac_over_tol_median']:.1%} |")
    pd = summary["_paired_t_diff_fixed_minus_baseline"]
    lines += [
        "", f"Paired `t_fixed - t_baseline`: n={pd['n']}, "
        f"min={pd['min']}, median={pd['median']}, max={pd['max']}.", "",
        "The sign of the paired difference is structural: `jnp.all` implies "
        "`jnp.min` under identical states; its magnitude reflects the spread "
        "of per-sample convergence times.", "",
        "## Conclusion boundary", "",
        "This probe only shows whether the reduction operator changes the "
        "number of dynamics steps and the per-sample change norms at "
        "termination. It does **not** establish any effect on training "
        "accuracy or on the paper's empirical conclusions; that requires "
        "Tier 2 (seeded full-training reruns).", "",
        "If `t` is identical for both conditions, that is a valid result and "
        "must be reported as-is (do not invent a difference).", "",
        "See `env.txt`, `records.jsonl`, `summary.json`, `per_sample.json`, "
        "`trajectories.npz` for full provenance.",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")

    print(f"\nWrote {out/'records.jsonl'}, {out/'summary.json'}, "
          f"{out/'REPORT.md'}, {out/'env.txt'}")
    print(f"Total wall time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
