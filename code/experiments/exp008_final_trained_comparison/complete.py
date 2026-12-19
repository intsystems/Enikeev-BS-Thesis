"""Local completion of M06d on immutable trained Fashion-MNIST references."""

import argparse
import json
import os
import time
import tomllib
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
from baselines import analytical_bound, practical
from protocol import (
    EPS,
    GEOMETRY_INDICES,
    MODES,
    ROOT,
    csv_write,
    dump,
    ledger,
    metrics,
    original_scale,
    prepare,
    select,
    sha,
)
from run import cached, load_model, read_csv

METHODS = ("original", "original_practical", "integral", "empirical_h", "empirical_iso")


def final_ledger(config):
    result = ledger()
    result.update(
        validation_slots=3 * (5 * len(EPS) + 2 * len(GEOMETRY_INDICES)) * 3,
        validation_probes=config["validation_probes"],
        seed_fresh=config["seed"],
        practical_directions=config["practical_directions"],
        practical_steps=config["practical_steps"],
        historical_validation="not used in this completed run",
    )
    result["validation_alpha_scalar"] = 0.03 / result["validation_slots"]
    return result


def evaluate_stream(evaluator, normal, transform, tasks, folder, batch):
    """One projection per probe block; all prespecified scales reuse it."""
    pending = []
    results = {}
    for family, sigma in sorted(set(tasks)):
        path = folder / f"{family}_{float(sigma).hex()}.npz"
        if path.with_suffix(".json").exists():
            results[(family, sigma)] = cached(path, lambda: None)
        else:
            pending.append((family, sigma, path))
    for family in ("iso", "h"):
        group = [r for r in pending if r[0] == family]
        if not group:
            continue
        points = normal if family == "iso" else normal @ transform.T
        buffers = {s: None for _, s, _ in group}
        for start in range(0, len(normal), batch):
            projection = evaluator.project(points[start : start + batch])
            for _, sigma, _ in group:
                result = evaluator.evaluate_projection(projection, sigma)
                if buffers[sigma] is None:
                    buffers[sigma] = {
                        k: np.empty(len(normal), dtype=v.dtype)
                        for k, v in result.items()
                    }
                for k, v in result.items():
                    buffers[sigma][k][start : start + len(v)] = v
        for _, sigma, path in group:
            results[(family, sigma)] = cached(path, lambda s=sigma, b=buffers: b[s])
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument(
        "--reference",
        type=Path,
        default=ROOT / "results/exp008_final_trained_comparison/inputs_v001/reference",
    )
    p.add_argument(
        "--refined", type=Path, default=ROOT / "results/pilot_lite_refined_v001"
    )
    p.add_argument("--data-root", type=Path, default=ROOT / "data/m06d")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    config = tomllib.loads(args.config.read_text())
    torch.set_num_threads(1)
    l = final_ledger(config)
    identity = {
        "config": config,
        "ledger": l,
        "reference_hashes": json.loads((args.refined / "identity.json").read_text())[
            "reference"
        ]["hashes"],
        "sources": {
            str(f.relative_to(ROOT)): sha(f)
            for f in [
                Path(__file__).parent / n
                for n in ("complete.py", "baselines.py", "protocol.py", "run.py")
            ]
            + [ROOT / "src/landscape_mc/objectives/trained_comparison.py"]
        },
    }
    identity = json.loads(json.dumps(identity))
    if not args.resume:
        prepare(args.reference, args.refined, args.output)
        dump(args.output / "execution_identity.json", identity)
    elif json.loads((args.output / "execution_identity.json").read_text()) != identity:
        raise ValueError("Resume identity mismatch")
    dump(args.output / "config.json", config)
    dump(args.output / "confidence_ledger.json", l)
    from importlib.metadata import version

    dump(
        args.output / "execution_environment.json",
        {
            "libraries": {
                k: version(k)
                for k in ["numpy", "scipy", "torch", "torchvision", "mpmath"]
            },
            "torch_cuda": torch.version.cuda,
            "device": "CPU",
            "blas_threads": 1,
            "torch_threads": torch.get_num_threads(),
        },
    )
    selected = read_csv(args.output / "selected.csv")
    grids = read_csv(args.output / "calibration_grid.csv")
    geometries = read_csv(args.output / "geometry.csv")
    hessians = read_csv(args.output / "hessian_summary.csv")
    start_all = time.perf_counter()
    runtimes = []
    for mi, mode in enumerate(MODES):
        started = time.perf_counter()
        print(mode, "loading", flush=True)
        e, transform = load_model(args, mode)
        d = len(e.H)
        hrow = next(h for h in hessians if h["mode"] == mode)
        streams = np.random.SeedSequence([config["seed"], mi]).spawn(3)
        folder = args.output / "raw" / mode
        folder.mkdir(parents=True, exist_ok=True)
        cal = np.random.default_rng(streams[1]).standard_normal(
            (config["calibration_probes"], d)
        )
        val = np.random.default_rng(streams[2]).standard_normal(
            (config["validation_probes"], d)
        )
        cached(
            folder / "normals.npz",
            lambda c=cal, v=val: {"calibration_iso": c, "validation": v},
        )
        practical_data = cached(
            folder / "practical.npz",
            lambda e=e, ss=streams: practical(
                e,
                np.random.default_rng(ss[0]),
                config["practical_directions"],
                config["practical_steps"],
            ),
        )
        legacy = float(hrow.get("L_H_legacy", hrow["L_H"]))
        lh, kind = analytical_bound(e, legacy)
        eig = np.linalg.eigvalsh(e.H)
        hrow.update(
            L_H_legacy=legacy,
            L_H=lh,
            L_H_kind=kind,
            L_H_practical=float(practical_data["L_H"]),
            trace=float(np.trace(e.H)),
        )
        print(
            mode,
            "L_H theoretical/practical",
            lh,
            float(practical_data["L_H"]),
            flush=True,
        )
        modegrid = [r for r in grids if r["mode"] == mode]
        iso_scales = [
            float(np.sqrt(2 * float(r["J"]) / np.trace(e.H))) for r in modegrid
        ]
        tick = time.perf_counter()
        iso = evaluate_stream(
            e,
            cal,
            transform,
            [("iso", s) for s in iso_scales],
            folder / "calibration",
            config["batch"],
        )
        calibration_seconds = time.perf_counter() - tick
        for r, s in zip(modegrid, iso_scales):
            events = iso[("iso", s)]
            r.update(
                sigma_iso=s,
                empirical_iso_ucb=metrics(events, l["iso_calibration_alpha_scalar"])[
                    "joint_ucb"
                ],
                empirical_iso_count=int(events["joint"].sum()),
                iso_n_cal=len(cal),
            )
        mode_rows = []
        for eps in EPS:
            for method in METHODS:
                if method in ("original", "original_practical"):
                    s = original_scale(
                        eig,
                        lh if method == "original" else float(practical_data["L_H"]),
                        eps,
                    )
                    ncal = (
                        config["practical_directions"] * len(config["practical_steps"])
                        if method == "original_practical"
                        else 0
                    )
                    correction = (
                        "sampled maximum, not a uniform certificate"
                        if method == "original_practical"
                        else "uniform analytic bound"
                    )
                elif method == "empirical_iso":
                    s = select(
                        iso_scales, [r["empirical_iso_ucb"] for r in modegrid], eps
                    )
                    ncal = len(cal)
                    correction = l["iso_calibration_alpha_scalar"]
                else:
                    key = "integral_ucb" if method == "integral" else "empirical_h_ucb"
                    s = select(
                        [float(r["sigma_h"]) for r in modegrid],
                        [float(r[key]) for r in modegrid],
                        eps,
                    )
                    ncal = 4096 if method == "integral" else 2048
                    correction = (
                        l["angular_alpha_scalar"]
                        if method == "integral"
                        else l["h_calibration_alpha_scalar"]
                    )
                family = "h" if method in ("integral", "empirical_h") else "iso"
                row = {
                    "mode": mode,
                    "model": "logistic" if mode == "logistic" else "tanh_mlp",
                    "ambient_dimension": 785 if mode == "logistic" else 25153,
                    "active_dimension": e.basis.shape[0],
                    "d": d,
                    "method": method,
                    "family": family,
                    "psi": 0.1,
                    "epsilon": eps,
                    "sigma": s,
                    "J": s * s * (d if family == "h" else np.trace(e.H)) / 2,
                    "calibration_n": ncal,
                    "calibration_confidence_correction": correction,
                    "selection_status": "positive_scale_selected"
                    if s
                    else "no_positive_scale_certified",
                    "artifact_provenance": str(args.refined.resolve())
                    + "; exact reference SHA-256 in artifact_audit.csv",
                    "validation_n": 0,
                    "validation_status": "positive_selected_not_validated"
                    if s
                    else "not_applicable_no_positive_scale",
                    "numerical_reliability": "pending",
                }
                mode_rows.append(row)
        gt = [g for g in geometries if g["mode"] == mode]
        tasks = [
            (r["family"], float(r["sigma"])) for r in mode_rows if r["sigma"] > 0
        ] + [(g["family"], float(g["sigma"])) for g in gt]
        print(mode, "validation unique scales", len(set(tasks)), flush=True)
        tick = time.perf_counter()
        validation = evaluate_stream(
            e, val, transform, tasks, folder / "validation", config["batch"]
        )
        validation_seconds = time.perf_counter() - tick
        for r in mode_rows:
            if not r["sigma"]:
                continue
            data = validation[(r["family"], r["sigma"])]
            r.update(
                metrics(data, l["validation_alpha_scalar"]),
                validation_n=len(val),
                numerical_reliability="stable_float64",
                max_quadratic_discrepancy=float(
                    max(data["quadratic_relative_discrepancy"])
                ),
            )
            r["validation_status"] = (
                "selected_and_validated"
                if r["joint_ucb"] <= r["epsilon"]
                else "selected_validation_criterion_violated"
            )
            r["observed_frequency_exceeds_target"] = r["joint_rate"] > r["epsilon"]
            r["raw_validation"] = str(
                (
                    folder
                    / "validation"
                    / f"{r['family']}_{float(r['sigma']).hex()}.npz"
                ).relative_to(args.output)
            )
        for g in gt:
            data = validation[(g["family"], float(g["sigma"]))]
            g.update(
                metrics(data, l["validation_alpha_scalar"]),
                validation_n=len(val),
                validation_status="fresh_independent",
                raw_validation=str(
                    (
                        folder
                        / "validation"
                        / f"{g['family']}_{float(g['sigma']).hex()}.npz"
                    ).relative_to(args.output)
                ),
            )
        elapsed = time.perf_counter() - started
        for r in mode_rows:
            r["runtime_scenario_seconds"] = elapsed
        selected = [r for r in selected if r["mode"] != mode] + mode_rows
        runtimes.append(
            {
                "mode": mode,
                "total_seconds": elapsed,
                "practical_seconds": float(practical_data["seconds"]),
                "isotropic_calibration_seconds": calibration_seconds,
                "validation_seconds": validation_seconds,
            }
        )
        csv_write(args.output / "selected.csv", selected)
        csv_write(
            args.output / "epsilon_005.csv",
            [r for r in selected if float(r["epsilon"]) == 0.05],
        )
        csv_write(args.output / "calibration_grid.csv", grids)
        csv_write(args.output / "geometry.csv", geometries)
        csv_write(args.output / "hessian_summary.csv", hessians)
        csv_write(args.output / "runtime.csv", runtimes)
        print(mode, "completed seconds", elapsed, flush=True)
    dump(
        args.output / "status.json",
        {
            "state": "numerical_computation_complete_pending_audit",
            "fresh_validation_completed": True,
            "total_execution_seconds": time.perf_counter() - start_all,
            "profile": config["profile"],
        },
    )


if __name__ == "__main__":
    main()
