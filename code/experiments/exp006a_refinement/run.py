"""Remote-only refinement runner. Default invocation performs read-only preflight."""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
import time
import tomllib
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path

from artifacts import (
    cached_npz,
    completed_scenario,
    inspect_reference,
    prepare_output,
    sha256,
)
from planning import DATA_ROOT, confidence_ledger, preflight, selected_methods

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "experiments/exp006_smooth_neural_calibration"


def old_module():
    sys.path.insert(0, str(OLD))
    spec = importlib.util.spec_from_file_location("reference_runner", OLD / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def execute(args, config, provenance):
    import numpy as np
    import torch
    from scipy.stats import chi2

    from landscape_mc.calibration import directional_radius
    from landscape_mc.calibration.continuous_calibration import continuous_scale
    from landscape_mc.calibration.integral_remainder import integral_radius
    from landscape_mc.calibration.neural import joint_events, probability_metrics
    from landscape_mc.calibration.uniform_confidence import paired_radius_curves
    from landscape_mc.models.smooth import ParameterLayout, make_model
    from landscape_mc.objectives.cubic_contractions import (
        linear_cubic_moment,
        restricted_cubic_moment,
    )
    from landscape_mc.objectives.interval_envelopes import IntervalNeuralEnvelopes
    from landscape_mc.objectives.neural import FlatObjective, WhitenedLandscape
    from landscape_mc.objectives.neural_envelopes import NeuralEnvelopes

    if not torch.cuda.is_available() or args.device != "cuda":
        raise RuntimeError("GPU execution required; no implicit expensive CPU fallback")
    old = old_module()
    reference = Path(provenance["reference_root"])
    original = json.loads((reference / "config.json").read_text())
    settings = config["analysis"]
    source_hashes = {
        str(p.relative_to(ROOT)): sha256(p)
        for p in list((ROOT / "src").rglob("*.py"))
        + list(Path(__file__).parent.glob("*.py"))
        + list(OLD.glob("*.py"))
        + [ROOT / "pyproject.toml"]
    }
    from planning import inspect_dataset

    dataset = inspect_dataset(args.data_root, args.download_data)
    if not dataset["files_present"]:
        old.binary_fashion(
            args.data_root, original["dataset"]["classes"], download=args.download_data
        )
        dataset = inspect_dataset(args.data_root, False)
    dataset_path = Path(args.data_root) / "FashionMNIST"
    dataset_files = (
        sorted((dataset_path / "processed").glob("*.pt"))
        if dataset["layout"] == "legacy_processed"
        else sorted((dataset_path / "raw").glob("*-ubyte"))
    )
    identity = {
        "numerical_environment": {
            "python": sys.version.split()[0],
            "dtype": "float64",
            "cuda": torch.version.cuda,
            "packages": {
                name: version(name)
                for name in ("torch", "torchvision", "numpy", "scipy")
            },
        },
        "dataset_files": {
            str(p.relative_to(dataset_path)): sha256(p) for p in dataset_files
        },
        "config": config,
        "reference": provenance,
        "new_source_hashes": source_hashes,
    }
    prepare_output(args.output, args.reference, identity, args.resume)
    args.output.mkdir(parents=True, exist_ok=True)
    old.atomic_json(args.output / "identity.json", identity)
    old.atomic_json(args.output / "config.json", config)
    attempts = args.output / "attempts"
    attempts.mkdir(exist_ok=True)
    old.atomic_json(
        attempts / f"environment_{time.time_ns()}.json", old.runtime_metadata()
    )
    ledger = confidence_ledger(config)
    old.atomic_json(args.output / "confidence_ledger.json", ledger)
    old.atomic_json(
        args.output / "preflight.json",
        preflight(
            config,
            provenance,
            data_root=args.data_root,
            output=args.output,
            allow_download=args.download_data,
        ),
    )
    # Dataset acquisition is explicit, remote only, and uses the original preprocessing.
    data = old.binary_fashion(
        args.data_root, original["dataset"]["classes"], download=args.download_data
    )
    recorded_dataset = json.loads((reference / "dataset.json").read_text())
    if {k: v for k, v in data["metadata"].items() if k != "root"} != {
        k: v for k, v in recorded_dataset.items() if k != "root"
    }:
        raise ValueError("Dataset/preprocessing identity differs from reference")
    subset = json.loads((reference / "subset_42.json").read_text())
    positions = np.asarray(subset["filtered_positions"])
    inputs, targets, indices = data["train"]
    if (
        indices[positions].tolist() != subset["original_dataset_indices"]
        or len(positions) != 256
    ):
        raise ValueError("Original analysis subset identity mismatch")
    x, y = inputs[positions].to(torch.float64), targets[positions].to(torch.float64)
    for mode in settings["modes"]:
        folder = args.output / "scenarios" / mode
        if completed_scenario(folder, args.resume):
            continue
        folder.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        kind = "logistic" if mode == "logistic" else "mlp"
        checkpoint = reference / "training" / f"{kind}_42" / "checkpoint.pt"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        metadata = json.loads((checkpoint.parent / "metadata.json").read_text())
        expected = {
            "kind": kind,
            "seed": 42,
            "width": original["model"]["width"],
            "training": original["training"],
            "dataset": recorded_dataset,
        }
        if saved["identity_hash"] != old.digest(expected) or metadata[
            "checkpoint_sha256"
        ] != sha256(checkpoint):
            raise ValueError("Checkpoint identity mismatch")
        model = make_model(kind, width=32).to(device="cuda", dtype=torch.float64)
        model.load_state_dict(saved["model"])
        model.eval()
        layout = ParameterLayout(
            model, names=("head.weight", "head.bias") if mode == "frozen_head" else None
        )
        w0 = layout.pack(model).detach()
        key = old.digest(
            {
                "checkpoint": sha256(checkpoint),
                "subset": subset,
                "layout": layout.metadata(),
                "config_identity": old.digest(original),
            }
        )[:24]
        geom_path = reference / "cache" / f"geometry_{key}.pt"
        if not geom_path.exists():
            raise FileNotFoundError(
                f"Compatible geometry missing: {geom_path}; no recomputation permitted"
            )
        geometry = old.device_tree(
            torch.load(geom_path, map_location="cpu", weights_only=False), "cuda"
        )
        d = settings["dimension"] if mode == "full_mlp" else layout.size
        if geometry.get("cache_identity") != key:
            raise ValueError("Geometry internal cache identity mismatch")
        geometry = old.crop_geometry(geometry, d)
        transform = geometry["transform"]
        if transform.shape != (layout.size, d) or not torch.isfinite(transform).all():
            raise ValueError("Invalid geometry/parameter ordering")
        basis = geometry["basis"]
        projected = geometry["projected"]
        if basis.shape != (layout.size, d) or projected.shape != (d, d):
            raise ValueError("Restricted geometry shape mismatch")
        if not torch.allclose(projected, projected.T, rtol=1e-8, atol=1e-10):
            raise ValueError("Restricted Hessian is not symmetric")
        if not bool((torch.linalg.eigvalsh(projected) > 0).all()):
            raise ValueError("Restricted Hessian is not positive definite")
        from landscape_mc.geometry.neural import whitened_transform

        expected_transform = whitened_transform(projected, basis)
        if not torch.allclose(transform, expected_transform, rtol=1e-7, atol=1e-9):
            raise ValueError("Whitening identity mismatch")
        error = torch.linalg.matrix_norm(
            basis.T @ basis - torch.eye(d, device=basis.device, dtype=basis.dtype)
        )
        if float(error) > 1e-6:
            raise ValueError("Imported basis is not orthonormal")
        old.atomic_json(
            folder / "reference.json",
            {
                "checkpoint": sha256(checkpoint),
                "geometry": sha256(geom_path),
                "layout": layout.metadata(),
                "reference_parameters_sha256": hashlib.sha256(
                    w0.cpu().numpy().tobytes()
                ).hexdigest(),
                "basis_orthogonality_residual": float(error),
            },
        )
        objective = FlatObjective(
            model, layout, x, y, original["training"]["l2"], settings["data_chunk"]
        )
        local = IntervalNeuralEnvelopes(
            model,
            layout,
            w0,
            x,
            y,
            transform,
            mode,
            settings["data_chunk"],
            cache_bytes=settings["envelope_cache_mb"] * 1024**2,
        )
        local.direction_chunk = settings["direction_chunk"]
        env = local
        landscape = WhitenedLandscape(
            objective, w0, transform, perturbation_batch=settings["perturbation_batch"]
        )
        validation_seconds = [0.0]
        validation_records = []
        validation_events = []
        empirical_events = []

        # Prespecified disjoint streams across profiles/scenarios/cases and
        # between angular, empirical calibration and independent validation.
        stream_key = int(
            old.digest(
                {
                    "profile": config["profile"],
                    "mode": mode,
                    "d": d,
                    "r0": settings["r0"],
                    "psi": settings["psi"],
                }
            )[:16],
            16,
        )
        seeds = np.random.SeedSequence([settings["fresh_seed"], stream_key]).spawn(3)
        rng, calibration_rng, validation_rng = [
            np.random.default_rng(seed) for seed in seeds
        ]
        preprocessing_started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        theta = rng.standard_normal((settings["angular_probes"], d))
        theta /= np.linalg.norm(theta, axis=1)[:, None]
        normal_cal = calibration_rng.standard_normal(
            (settings["calibration_probes"], d)
        )
        normal_val = validation_rng.standard_normal((settings["validation_probes"], d))
        R, psi = settings["r0"], settings["psi"]
        epsilon = settings["epsilon"]
        alpha = ledger["alpha_event"]
        validation_cache = {}

        def validate(
            sigma,
            landscape=landscape,
            normal_val=normal_val,
            psi=psi,
            R=R,
            alpha=alpha,
            validation_seconds=validation_seconds,
            validation_records=validation_records,
            validation_events=validation_events,
            validation_cache=validation_cache,
            folder=folder,
        ):
            if sigma == 0:
                return {}
            if sigma in validation_cache:
                return validation_cache[sigma]
            torch.cuda.synchronize()
            tick = time.perf_counter()
            saved_validation = cached_npz(
                folder / "validation_cache" / f"{float(sigma).hex()}.npz",
                lambda: joint_events(
                    landscape.signed_relative(normal_val * sigma),
                    normal_val * sigma,
                    psi,
                    R,
                ),
                resume=args.resume,
            )
            events = saved_validation
            validation_events.append(
                np.stack([events[k] for k in ("error", "out", "joint")])
            )
            metrics = probability_metrics(events, alpha)
            torch.cuda.synchronize()
            validation_seconds[0] += time.perf_counter() - tick
            validation_records.append({"sigma": sigma, **metrics})
            validation_cache[sigma] = metrics
            return metrics

        # Outer direction chunks reuse reference designs and ray projections over
        # all fixed intervals/prefixes. Each finished chunk persists atomically.
        chunk_results = []
        for start in range(0, len(theta), settings["direction_chunk"]):

            def compute_chunk(
                start=start, theta=theta, local=local, env=env, R=R, psi=psi
            ):
                t = torch.as_tensor(
                    theta[start : start + settings["direction_chunk"]],
                    device="cuda",
                    dtype=torch.float64,
                )
                local.clear_ray_cache()
                third = env.third(t).detach().cpu().numpy()
                a = abs(third) / 3
                fixed = (
                    NeuralEnvelopes.directional(env, t, R)["k4"].detach().cpu().numpy()
                )
                result = {"third": third, "fixed_k4": fixed}
                result["fixed_directional"] = np.asarray(
                    [
                        min(
                            R, directional_radius(abs(float(c)) / 3, float(k) / 12, psi)
                        )
                        for c, k in zip(third, fixed)
                    ]
                )
                for level in settings["interval_levels"]:
                    edges = np.linspace(0, R, level + 1)
                    k = np.stack(
                        [
                            local.interval(t, float(left), float(right))["k4"]
                            .detach()
                            .cpu()
                            .numpy()
                            for left, right in pairwise(edges)
                        ],
                        axis=1,
                    )
                    result[f"k4_{level}"] = k
                    result[f"integral_{level}"] = integral_radius(a, edges, k, psi)
                for method, use_local in [
                    ("radius_global", False),
                    ("radius_interval", True),
                ]:
                    lo = result["fixed_directional"].copy()
                    prefix_bounds = []
                    for endpoint in np.geomspace(R * 1e-8, R, 64):
                        k = np.minimum(
                            local.interval(t, 0.0, float(endpoint), local=use_local)[
                                "k4"
                            ]
                            .detach()
                            .cpu()
                            .numpy(),
                            fixed,
                        )
                        prefix_bounds.append(k)
                        valid = a * endpoint + k * endpoint**2 / 12 <= psi
                        lo = np.where(valid, np.maximum(lo, endpoint), lo)
                    result[method] = lo
                    result[f"prefix_k4_{method}"] = np.stack(prefix_bounds, axis=1)
                local.clear_ray_cache()
                return result

            chunk_results.append(
                cached_npz(
                    folder / "direction_chunks" / f"{start:06d}.npz",
                    compute_chunk,
                    resume=args.resume,
                )
            )
        combined = {
            k: np.concatenate([c[k] for c in chunk_results]) for k in chunk_results[0]
        }
        third, fixed = combined.pop("third"), combined.pop("fixed_k4")
        diagnostics = {
            k: v for k, v in combined.items() if k.startswith(("k4_", "prefix_k4_"))
        }
        radii = {
            k: v for k, v in combined.items() if not k.startswith(("k4_", "prefix_k4_"))
        }

        def compute_cubic(env=env, mode=mode):
            result = (
                restricted_cubic_moment(env, max_dimension=32)
                if mode == "full_mlp"
                else linear_cubic_moment(env, gram_chunk=128)
            )
            return {
                k: v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
                for k, v in result.items()
            }

        ct = cached_npz(folder / "cubic_cache.npz", compute_cubic, resume=args.resume)
        old.atomic_json(
            folder / "cubic.json",
            {k: v.item() for k, v in ct.items() if v.ndim == 0},
        )
        preprocessing_seconds = time.perf_counter() - preprocessing_started
        calibration_started = time.perf_counter()
        upper = R / math.sqrt(chi2.isf(epsilon, d))
        rows = []
        curves = []
        from landscape_mc.calibration import binomial_ucb
        from landscape_mc.calibration.neural import ct_upper, grid_curves, select_scale

        grid = np.geomspace(
            upper * settings["scale_min_factor"], upper, settings["scale_grid_size"]
        )
        coarse_grid = np.geomspace(grid[0], grid[-1], 25)
        for method, L in radii.items():
            dkw, dense, coarse = paired_radius_curves(L, d, alpha, grid, coarse_grid)
            for suffix, scales, bounds, procedure in [
                ("", grid, dense["dkw"], "DKW continuous"),
                ("_dkw_grid", grid, dense["dkw"], "DKW dense grid"),
                ("_dkw_coarse", coarse_grid, coarse["dkw"], "DKW coarse grid"),
                ("_bernstein", grid, dense["bernstein"], "Bernstein dense grid"),
                (
                    "_bernstein_coarse",
                    coarse_grid,
                    coarse["bernstein"],
                    "Bernstein coarse grid",
                ),
            ]:
                sigma = (
                    continuous_scale(dkw, epsilon, d=d, r0=R).sigma
                    if not suffix
                    else select_scale(scales, bounds, epsilon)
                )
                rows.append(
                    {
                        "method": method + suffix,
                        "radius_map": method,
                        "sigma": sigma,
                        "J": sigma**2 * d / 2,
                        "confidence": procedure,
                        "alpha": alpha,
                        "dkw_delta": dkw.delta,
                        **validate(sigma),
                    }
                )
                curves.extend(
                    {"method": method + suffix, "sigma": s, "bound": bound}
                    for s, bound in zip(scales, bounds)
                )
        candidate = 0.0
        for sigma in grid:
            events = cached_npz(
                folder / "empirical_cache" / f"{float(sigma).hex()}.npz",
                lambda sigma=sigma, landscape=landscape, normal_cal=normal_cal, psi=psi, R=R: (
                    joint_events(
                        landscape.signed_relative(normal_cal * sigma),
                        normal_cal * sigma,
                        psi,
                        R,
                    )
                ),
                resume=args.resume,
            )
            empirical_events.append(events["joint"])
            bound = binomial_ucb(
                int(events["joint"].sum()), len(normal_cal), alpha / len(grid)
            )
            curves.append({"method": "empirical_dense", "sigma": sigma, "bound": bound})
            if bound <= epsilon:
                candidate = max(candidate, sigma)
        metrics = validate(candidate)
        rows.append(
            {
                "method": "empirical_dense",
                "sigma": candidate,
                "J": candidate * candidate * d / 2,
                "confidence": "simultaneous grid binomial; selected candidate validation",
                "alpha": alpha,
                **metrics,
            }
        )

        def compute_uniform(env=env, R=R):
            uniform = env.uniform(R)
            return {
                "u3": float(uniform["k3"]),
                "u4": float(uniform["k4"]),
                "origin3": float(env.uniform(0.0)["k3"]),
                "by_radius": np.asarray(
                    [
                        (float(r), float(env.uniform(float(r))["k3"]))
                        for r in np.linspace(R / 64, R, 64)
                    ]
                ),
            }

        uniform = cached_npz(
            folder / "uniform_cache.npz", compute_uniform, resume=args.resume
        )
        u3, u4 = float(uniform["u3"]), float(uniform["u4"])
        estimate, stochastic_upper = ct_upper(
            third, d, float(uniform["origin3"]), alpha
        )
        by_radius = uniform["by_radius"].tolist()
        baseline = grid_curves(
            d=d,
            psi=psi,
            r0=R,
            scales=grid,
            third=third,
            k4_directional=fixed,
            k4_uniform=u4,
            m3_uniform=u3,
            m3_by_radius=by_radius,
            ct_bound=stochastic_upper,
            empirical_joint=None,
            alpha_angular=alpha,
            alpha_empirical=alpha,
            simultaneous_angular=len(grid) * 2,
            simultaneous_empirical=len(grid),
            methods=(
                "m2",
                "m2_radius",
                "moment",
                "conditional",
                "angular_uniform",
                "angular_directional",
            ),
        )
        direct = grid_curves(
            d=d,
            psi=psi,
            r0=R,
            scales=grid,
            third=third,
            k4_directional=fixed,
            k4_uniform=u4,
            m3_uniform=u3,
            m3_by_radius=by_radius,
            ct_bound=float(ct["ct"]),
            empirical_joint=None,
            alpha_angular=alpha,
            alpha_empirical=alpha,
            simultaneous_angular=len(grid),
            simultaneous_empirical=len(grid),
            methods=("moment", "conditional"),
        )
        baseline.update({key + "_direct_float": value for key, value in direct.items()})
        old.atomic_json(
            folder / "cubic_comparison.json",
            {
                "estimate": estimate,
                "stochastic_ucb": stochastic_upper,
                "direct_float": float(ct["ct"]),
                "limitation": "Direct float contractions are not rounding-certified upper bounds.",
            },
        )
        coarse = grid_curves(
            d=d,
            psi=psi,
            r0=R,
            scales=coarse_grid,
            third=third,
            k4_directional=fixed,
            k4_uniform=u4,
            m3_uniform=u3,
            m3_by_radius=by_radius,
            ct_bound=stochastic_upper,
            empirical_joint=None,
            alpha_angular=alpha,
            alpha_empirical=alpha,
            simultaneous_angular=len(coarse_grid) * 2,
            simultaneous_empirical=len(coarse_grid),
            methods=("angular_uniform", "angular_directional"),
        )
        for method, bounds in coarse.items():
            sigma = select_scale(coarse_grid, bounds, epsilon)
            metrics = validate(sigma)
            rows.append(
                {
                    "method": method + "_coarse",
                    "sigma": sigma,
                    "J": sigma * sigma * d / 2,
                    "confidence": "simultaneous empirical Bernstein coarse grid",
                    "alpha": alpha,
                    **metrics,
                }
            )
            curves.extend(
                {"method": method + "_coarse", "sigma": s, "bound": bound}
                for s, bound in zip(coarse_grid, bounds)
            )
        for method, bounds in baseline.items():
            sigma = select_scale(grid, bounds, epsilon)
            metrics = validate(sigma)
            rows.append(
                {
                    "method": method,
                    "sigma": sigma,
                    "J": sigma * sigma * d / 2,
                    "confidence": "grid; derivative numerical error excluded",
                    "alpha": alpha,
                    **metrics,
                }
            )
            curves.extend(
                {"method": method, "sigma": s, "bound": bound}
                for s, bound in zip(grid, bounds)
            )
        # Continuous inversion of deterministic monotone sufficient envelopes.
        # The stochastic Ct input is fixed on its own confidence event.
        for name, ct_value, method in [
            ("m2_continuous", stochastic_upper, "m2"),
            ("m2_radius_continuous", stochastic_upper, "m2_radius"),
            ("moment_direct_continuous", float(ct["ct"]), "moment"),
            ("conditional_direct_continuous", float(ct["ct"]), "conditional"),
        ]:
            options = {
                "d": d,
                "psi": psi,
                "r0": R,
                "third": third,
                "k4_directional": fixed,
                "k4_uniform": u4,
                "m3_uniform": u3,
                "m3_by_radius": by_radius,
                "ct_bound": ct_value,
                "empirical_joint": None,
                "alpha_angular": alpha,
                "alpha_empirical": alpha,
                "simultaneous_angular": 1,
                "simultaneous_empirical": 1,
                "methods": (method,),
            }

            def probability(sigma, method=method, options=options):
                if sigma == 0:
                    return 0.0
                return float(grid_curves(scales=[sigma], **options)[method][0])

            selection = continuous_scale(probability, epsilon, d=d, r0=R)
            metrics = validate(selection.sigma)
            rows.append(
                {
                    "method": name,
                    "sigma": selection.sigma,
                    "J": selection.sigma**2 * d / 2,
                    "confidence": "continuous sufficient envelope; float derivative error excluded",
                    "alpha": alpha,
                    **metrics,
                }
            )
        if {r["method"] for r in rows} != set(selected_methods(settings)):
            raise RuntimeError(
                "Actual selected rows differ from prespecified confidence ledger"
            )
        np.savez_compressed(
            folder / "raw_probes.npz",
            calibration_normal=normal_cal,
            validation_normal=normal_val,
            empirical_joint=np.asarray(empirical_events),
            validation_events=np.asarray(validation_events),
            empirical_scales=grid,
        )
        old.write_csv(folder / "validation.csv", validation_records)
        old.write_csv(folder / "selected.csv", rows)
        old.write_csv(folder / "curves.csv", curves)
        comparison = [
            {
                "source": "refined_fresh_probes",
                "method": row["method"],
                "sigma": row["sigma"],
                "J": row["J"],
            }
            for row in rows
        ]
        for table in sorted((reference / "scenarios").glob("**/selected.csv")):
            if mode in table.parent.name:
                with table.open() as stream:
                    comparison.extend(
                        {
                            "source": "historical_v001_not_fresh_validation",
                            "method": row.get("method", ""),
                            "sigma": row.get("sigma", ""),
                            "J": row.get("J", ""),
                        }
                        for row in csv.DictReader(stream)
                    )
        old.write_csv(folder / "original_vs_refined.csv", comparison)
        np.savez_compressed(
            folder / "directional.npz",
            theta=theta,
            third=third,
            fixed_k4=fixed,
            prefix_endpoints=np.geomspace(R * 1e-8, R, 64),
            **radii,
            **diagnostics,
        )
        old.atomic_json(
            folder / "completed.json",
            {
                "state": "completed",
                "artifact_hashes": {
                    str(p.relative_to(folder)): sha256(p)
                    for p in folder.rglob("*")
                    if p.is_file()
                    and p.name != "completed.json"
                    and not p.name.endswith(".tmp")
                },
                "seconds": time.perf_counter() - started,
                "preprocessing_seconds": preprocessing_seconds,
                "calibration_seconds_excluding_validation": time.perf_counter()
                - calibration_started
                - validation_seconds[0],
                "validation_seconds": validation_seconds[0],
                "timing_limitation": "Inclusive shared timings, not matched-quality benchmarks; resumed timings exclude previous interrupted sessions.",
                "interval_direction_evaluations": len(theta)
                * (sum(settings["interval_levels"]) + 128),
                "third_direction_evaluations": len(theta),
                "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                "objective_counters": objective.counters,
                "note": "Numerical float64 evaluations of real-arithmetic bounds, not outward-rounded certificates",
            },
        )


def execute_with_oom_message(args, config, provenance):
    import torch

    try:
        execute(args, config, provenance)
    except torch.cuda.OutOfMemoryError as exc:
        raise RuntimeError(
            "CUDA OOM: completed chunks/scenarios are preserved. Free GPU memory and "
            "resume the identical configuration. If needed, lower direction_chunk, "
            "data_chunk, perturbation_batch or envelope_cache_mb in a NEW versioned "
            "run (changed configuration cannot reuse old caches). Float64 is retained."
        ) from exc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--download-data", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    config = tomllib.loads(args.config.read_text())
    provenance = inspect_reference(args.reference)

    def report(child, output):
        print(
            json.dumps(
                preflight(
                    child,
                    provenance,
                    data_root=args.data_root,
                    output=output,
                    allow_download=args.download_data,
                ),
                indent=2,
            )
        )

    if not config.get("cases"):
        report(config, args.output)
    if config.get("cases"):
        import copy

        for case in config["cases"]:
            child = copy.deepcopy(config)
            child.pop("cases")
            child["analysis"].update({k: v for k, v in case.items() if k != "name"})
            child["analysis"]["alpha"] /= len(config["cases"])
            options = copy.copy(args)
            options.output = args.output / case["name"]
            report(child, options.output)
            if args.execute:
                execute_with_oom_message(options, child, provenance)
    elif args.execute:
        execute_with_oom_message(args, config, provenance)


if __name__ == "__main__":
    main()
