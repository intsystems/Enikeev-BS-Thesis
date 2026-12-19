"""Prepare from saved data, or explicitly execute missing queries on exact models."""

import argparse
import csv
import json
import os
import time
from functools import partial
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from protocol import (
    MODES,
    NVAL,
    ROOT,
    SEED,
    csv_write,
    dump,
    ledger,
    metrics,
    prepare,
    select,
    sha,
)


def read_csv(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def cached(path, compute):
    """Atomic numeric stage, verified on explicit compatible resume."""
    marker = path.with_suffix(".json")
    if marker.exists():
        if sha(path) != json.loads(marker.read_text())["sha256"]:
            raise ValueError(f"Stage integrity mismatch: {path}")
        return dict(np.load(path))
    result = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **result)
    temp.replace(path)
    dump(marker, {"sha256": sha(path)})
    return result


def probes(evaluator, transform, normal, sigma, family):
    points = normal * sigma
    if family == "h":
        points = points @ transform.T
    results = [
        evaluator.evaluate(points[i : i + 32]) for i in range(0, len(points), 32)
    ]
    return {k: np.concatenate([r[k] for r in results]) for k in results[0]}


def load_model(args, mode):
    import torch

    from landscape_mc.geometry.neural import whitened_transform
    from landscape_mc.objectives.trained_comparison import RestrictedRemainder

    identity = json.loads((args.refined / "identity.json").read_text())
    # Exact IDX byte hashes are checked before preprocessing, with no downloader.
    rawroot = args.data_root / "FashionMNIST/raw"
    for name, expected in identity["dataset_files"].items():
        path = args.data_root / "FashionMNIST" / name
        if not path.exists() or sha(path) != expected:
            raise ValueError(f"Missing or different original dataset file: {path}")
    labels = np.frombuffer(
        (rawroot / "train-labels-idx1-ubyte").read_bytes(), dtype=np.uint8, offset=8
    )
    pixels = np.frombuffer(
        (rawroot / "train-images-idx3-ubyte").read_bytes(), dtype=np.uint8, offset=16
    ).reshape(-1, 784)
    positions = np.flatnonzero((labels == 0) | (labels == 6))
    subset = json.loads((args.reference / "subset_42.json").read_text())
    indices = positions[np.asarray(subset["filtered_positions"])]
    if indices.tolist() != subset["original_dataset_indices"]:
        raise ValueError("Fixed analysis subset mismatch")
    x = (
        (pixels[indices].astype(np.float32) / np.float32(255) - np.float32(0.5))
        / np.float32(0.5)
    ).astype(np.float64)
    y = (labels[indices] == 6).astype(np.float64)
    kind = "logistic" if mode == "logistic" else "mlp"
    checkpoint = args.reference / f"training/{kind}_42/checkpoint.pt"
    hashes = identity["reference"]["hashes"]
    expected_checkpoint = hashes[str(checkpoint.relative_to(args.reference))]
    ref = json.loads((args.refined / "scenarios" / mode / "reference.json").read_text())
    if (
        sha(checkpoint) != expected_checkpoint
        or ref["checkpoint"] != expected_checkpoint
    ):
        raise ValueError("Checkpoint hash differs")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    parameters = {k: v.double().numpy() for k, v in saved["model"].items()}
    geometry_name = next(n for n, h in hashes.items() if h == ref["geometry"])
    geometry_path = args.reference / geometry_name
    if sha(geometry_path) != ref["geometry"]:
        raise ValueError("Geometry hash differs")
    geom = torch.load(geometry_path, map_location="cpu", weights_only=False)
    d = 10 if mode == "full_mlp" else (785 if mode == "logistic" else 33)
    u = geom["basis"][:, :d].double()
    h = geom["projected"][:d, :d].double()
    transform = whitened_transform(h, u).numpy()
    if not np.allclose(u.T @ u, np.eye(d), atol=1e-8, rtol=0):
        raise ValueError("Basis is not orthonormal")
    vector = np.concatenate([parameters[n].ravel() for n in ref["layout"]["names"]])
    import hashlib

    if (
        hashlib.sha256(vector.tobytes()).hexdigest()
        != ref["reference_parameters_sha256"]
    ):
        raise ValueError("Reference parameter vector differs")
    coordinate_transform = u.numpy().T @ transform
    if not np.allclose(
        coordinate_transform.T @ h.numpy() @ coordinate_transform, np.eye(d), atol=1e-7
    ):
        raise ValueError("Whitening differs")
    return RestrictedRemainder(
        x, y, parameters, u.numpy(), h.numpy(), mode
    ), coordinate_transform


def execute(args):
    from importlib.metadata import version

    invocation = {
        "protocol": ledger(),
        "reference": str(args.reference.resolve()),
        "refined": str(args.refined.resolve()),
        "data_root": str(args.data_root.resolve()),
        "sources": {
            str(p.relative_to(ROOT)): sha(p)
            for p in list(Path(__file__).parent.glob("*.py"))
            + [ROOT / "src/landscape_mc/objectives/trained_comparison.py"]
        },
    }
    invocation["libraries"] = {p: version(p) for p in ("torch", "numpy", "scipy")}
    invocation["saved_inputs"] = {
        str(p): sha(p)
        for p in [args.refined / "identity.json"]
        + [args.refined / "scenarios" / m / "completed.json" for m in MODES]
    }
    invocation = json.loads(json.dumps(invocation))
    ident = args.output / "execution_identity.json"
    if ident.exists() and json.loads(ident.read_text()) != invocation:
        raise ValueError("Resume identity differs; choose new output")
    dump(ident, invocation)
    dump(
        args.output / "execution_environment.json",
        {
            "torch": version("torch"),
            "numpy": version("numpy"),
            "device": "CPU NumPy float64; PyTorch only loads saved tensors",
        },
    )
    selected = read_csv(args.output / "selected.csv")
    grids = read_csv(args.output / "calibration_grid.csv")
    geometry = read_csv(args.output / "geometry.csv")
    runtimes = []
    for mi, mode in enumerate(MODES):
        start = time.perf_counter()
        evaluator, transform = load_model(args, mode)
        d = evaluator.H.shape[0]
        stream = np.random.SeedSequence([SEED, mi]).spawn(2)
        iso_normal = np.random.default_rng(stream[0]).standard_normal((2048, d))
        val_normal = np.random.default_rng(stream[1]).standard_normal((NVAL, d))
        folder = args.output / "raw" / mode
        folder.mkdir(parents=True, exist_ok=True)
        cached(
            folder / "normals.npz",
            partial(dict, isotropic_calibration=iso_normal, validation=val_normal),
        )

        modegrid = [r for r in grids if r["mode"] == mode]
        sigmas, bounds = [], []
        for r in modegrid:
            sigma = np.sqrt(2 * float(r["J"]) / np.trace(evaluator.H))
            events = cached(
                folder / f"cal_iso_{int(r['index']):03d}.npz",
                partial(probes, evaluator, transform, iso_normal, sigma, "iso"),
            )
            bound = metrics(events, ledger()["iso_calibration_alpha_scalar"])[
                "joint_ucb"
            ]
            r.update(
                sigma_iso=sigma,
                empirical_iso_ucb=bound,
                empirical_iso_count=int(events["joint"].sum()),
            )
            sigmas.append(sigma)
            bounds.append(bound)
        for row in selected:
            if row["mode"] != mode:
                continue
            if row["method"] == "empirical_iso":
                s = select(sigmas, bounds, float(row["epsilon"]))
                old_j = float(
                    next(
                        r["J"]
                        for r in selected
                        if r["mode"] == mode
                        and r["method"] == "original"
                        and r["epsilon"] == row["epsilon"]
                    )
                )
                row.update(
                    sigma=s,
                    J=s * s * np.trace(evaluator.H) / 2,
                    gain_original=s * s * np.trace(evaluator.H) / 2 / old_j,
                    status="selected" if s else "no_certified_positive_scale",
                )
            sigma = float(row["sigma"])
            # Zero is the absent positive selection, not a fabricated success.
            if sigma == 0:
                row.update(
                    validation_status="not_applicable_no_positive_scale", validation_n=0
                )
                continue
            family = "iso" if row["method"] in ("original", "empirical_iso") else "h"
            events = cached(
                folder / f"val_{family}_{sigma.hex()}.npz",
                partial(probes, evaluator, transform, val_normal, sigma, family),
            )
            row.update(metrics(events, ledger()["validation_alpha_scalar"]))
            row.update(
                validation_status="fresh_8192",
                validation_n=NVAL,
                max_quadratic_discrepancy=float(
                    max(events["quadratic_relative_discrepancy"])
                ),
            )
        for row in geometry:
            if row["mode"] != mode:
                continue
            sigma, family = float(row["sigma"]), row["family"]
            events = cached(
                folder / f"val_{family}_{sigma.hex()}.npz",
                partial(probes, evaluator, transform, val_normal, sigma, family),
            )
            row.update(
                metrics(events, ledger()["validation_alpha_scalar"]),
                validation_status="fresh_8192",
                validation_n=NVAL,
            )
        runtimes.append(
            {"mode": mode, "seconds_this_attempt": time.perf_counter() - start}
        )
        # Tables are checkpointed per completed scenario; stages are individually atomic.
        csv_write(args.output / "selected.csv", selected)
        csv_write(
            args.output / "epsilon_005.csv",
            [r for r in selected if float(r["epsilon"]) == 0.05],
        )
        csv_write(args.output / "calibration_grid.csv", grids)
        csv_write(args.output / "geometry.csv", geometry)
    csv_write(args.output / f"runtime_{time.time_ns()}.csv", runtimes)
    dump(
        args.output / "status.json",
        {"state": "completed_final_comparison", "fresh_validation_completed": True},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, default=ROOT / "results/pilot_lite_v001")
    p.add_argument(
        "--refined", type=Path, default=ROOT / "results/pilot_lite_refined_v001"
    )
    p.add_argument("--archive", type=Path)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.resume and not args.execute:
        p.error("Resume requires explicit execution")
    if args.execute and args.data_root is None:
        p.error(
            "Execution needs existing --data-root; there is no download or training fallback"
        )
    if not args.resume:
        prepare(args.reference, args.refined, args.output, args.archive)
    elif not (args.output / "execution_identity.json").exists():
        p.error("Resume requires an identified execution directory")
    if args.execute:
        execute(args)
    print(args.output)


if __name__ == "__main__":
    main()
