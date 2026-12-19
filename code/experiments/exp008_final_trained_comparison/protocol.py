"""M06d fixed protocol: reuse radius/calibration data, never train or fit geometry."""

import csv
import hashlib
import json
import platform
import subprocess
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.stats import chi2

from landscape_mc.calibration import binomial_ucb, bounded_ucb
from landscape_mc.calibration.uniform_confidence import radius_survival

ROOT = Path(__file__).resolve().parents[2]
MODES = ("logistic", "frozen_head", "full_mlp")
EPS = (0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20)
METHODS = ("original", "integral", "empirical_h", "empirical_iso")
SEED = 620261217
NVAL = 8192
GRID_SIZE = 121
GEOMETRY_INDICES = tuple(range(0, 121, 5))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def csv_write(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def ledger():
    # One event covers the whole fixed scale grid and every target epsilon.
    return {
        "alpha_total": 0.05,
        "angular_alpha_scalar": 0.01 / (3 * GRID_SIZE),
        "h_calibration_alpha_scalar": 0.005 / (3 * GRID_SIZE),
        "iso_calibration_alpha_scalar": 0.005 / (3 * GRID_SIZE),
        "validation_alpha_scalar": 0.03
        / (3 * (4 * len(EPS) + 2 * len(GEOMETRY_INDICES)) * 3),
        "validation_slots": 3 * (4 * len(EPS) + 2 * len(GEOMETRY_INDICES)) * 3,
        "epsilons": EPS,
        "psi": 0.1,
        "R0": 1.0,
        "seed_fresh": SEED,
        "validation_probes": NVAL,
        "geometry_grid_indices": GEOMETRY_INDICES,
        "scope": "all modes, methods, epsilon values and three validation events; CRN dependence allowed",
        "historical_validation": "optional inherited 2048 masks at identical scales; no validation-driven selection",
    }


def audit(reference, refined, archive=None):
    """Verify ALL hashed refined artifacts and exact archived reference payloads."""
    identity = json.loads((refined / "identity.json").read_text())
    hashes = identity["reference"]["hashes"]
    rows = []
    z = zipfile.ZipFile(archive) if archive else None
    try:
        for name, expected in hashes.items():
            path = reference / name
            data = path.read_bytes() if path.exists() else None
            location = str(path)
            member = "pilot_lite_v001/" + name
            if data is None and z and member in z.namelist():
                data = z.read(member)
                location = str(archive) + "!" + member
            actual = hashlib.sha256(data).hexdigest() if data is not None else None
            if actual is not None and actual != expected:
                raise ValueError(f"Reference hash mismatch: {location}")
            rows.append(
                {
                    "artifact": name,
                    "location": location,
                    "sha256": expected,
                    "status": "verified" if actual else "missing",
                }
            )
    finally:
        if z:
            z.close()
    for mode in MODES:
        folder = refined / "scenarios" / mode
        completion = json.loads((folder / "completed.json").read_text())
        for name, expected in completion["artifact_hashes"].items():
            if sha(folder / name) != expected:
                raise ValueError(f"Refined payload hash mismatch: {folder / name}")
        saved = np.load(folder / "directional.npz")
        raw = np.load(folder / "raw_probes.npz")
        radii = saved["integral_16"]
        if (
            radii.shape != (4096,)
            or np.any(~np.isfinite(radii))
            or np.any((radii < 0) | (radii > 1))
        ):
            raise ValueError("Invalid integral16 radii")
        if not np.allclose(np.linalg.norm(saved["theta"], axis=1), 1, atol=1e-12):
            raise ValueError("Invalid saved sphere directions")
        for i, sigma in enumerate(raw["empirical_scales"]):
            p = folder / "empirical_cache" / f"{float(sigma).hex()}.npz"
            events = np.load(p)
            if not np.array_equal(events["joint"], events["error"] | events["out"]):
                raise ValueError("Joint masks disagree")
            if not np.array_equal(events["joint"], raw["empirical_joint"][i]):
                raise ValueError("Raw calibration differs from hashed stage")
        rows.append(
            {
                "artifact": f"{mode}/all_refined_payloads",
                "status": "verified",
                "sha256": sha(folder / "completed.json"),
                "files": len(completion["artifact_hashes"]),
            }
        )
    relevant = [
        "src/landscape_mc/objectives/neural_envelopes.py",
        "src/landscape_mc/objectives/interval_envelopes.py",
        "src/landscape_mc/calibration/integral_remainder.py",
        "experiments/exp006a_refinement/run.py",
    ]
    for name in relevant:
        expected = identity["new_source_hashes"][name]
        if sha(ROOT / name) != expected:
            raise ValueError(f"Certificate source differs from refined run: {name}")
        rows.append(
            {
                "artifact": name,
                "location": str(ROOT / name),
                "sha256": expected,
                "status": "source_matches_run",
            }
        )
    config = json.loads((refined / "config.json").read_text())["analysis"]
    if (
        config["psi"] != 0.1
        or config["r0"] != 1
        or config["interval_levels"] != [1, 4, 8, 16]
    ):
        raise ValueError("Saved radius target differs")
    return rows


def source_review(out):
    source = ROOT / "docs/references/base_paper.docx"
    with zipfile.ZipFile(source) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    ns = {
        "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
        "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
    }
    paragraphs = root.findall(".//w:p", ns)
    texts = [
        "".join(t.text or "" for t in p.iter() if t.tag.rsplit("}", 1)[-1] == "t")
        for p in paragraphs
    ]
    (out / "original_source_extract.txt").write_text(
        "\n".join(f"{i}: {s}" for i, s in enumerate(texts[53:82], 53))
    )
    radical = any(p.findall(".//m:rad", ns) for p in paragraphs[68:75])
    if not radical or "Combining this" not in texts[65]:
        raise ValueError("Original formula structural check failed")
    dump(
        out / "original_source_review.json",
        {
            "source": str(source.relative_to(ROOT)),
            "sha256": sha(source),
            "theorem_radical_present": radical,
            "radius": "min(r, 3 psi lambda_min / L_H)",
            "scale": "radius / sqrt(chi2.ppf(1-epsilon,d))",
            "isotropic_original_coordinates": True,
            "source_limitation": "Proposition display omits min; proof imposes both constraints. Section4.4 omits aggregation, M and t.",
            "practical_estimator": "||H(tv)-H(0)||op/t; exact reproduction unavailable from source; excluded",
            "stationarity": "Article assumes g=0. Here subtract g^T z consistently; same Hessian-Lipschitz remainder argument applies.",
        },
    )


def original_scale(eig, lh, epsilon):
    radius = min(1 / np.sqrt(max(eig)), 0.3 * min(eig) / lh)
    return radius / np.sqrt(chi2.isf(epsilon, len(eig)))


def lh_bound(mode, eig, folder):
    # Sharp global scalar logistic third derivative; bounded augmented features.
    if mode != "full_mlp":
        p = 785 if mode == "logistic" else 33
        return p**1.5 / (6 * np.sqrt(3)), "global augmented-feature norm cap"
    # Saved uniform norm-product bound on |D3 F| in the whitened unit ball.
    # Mixed arguments obey the same product-of-row-norms bound, hence a
    # restricted Hessian-Lipschitz bound after H^(1/2) coordinate transport.
    value = float(np.load(folder / "uniform_cache.npz")["u3"])
    return (
        value * max(eig) ** 1.5,
        "saved uniform k3 times lambda_max^(3/2), physical ball r=1/sqrt(lambda_max)",
    )


def select(grid, bounds, epsilon):
    good = np.asarray(grid)[np.asarray(bounds) <= epsilon]
    return float(max(good)) if len(good) else 0.0


def metrics(events, alpha):
    return {
        f"{kind}_{suffix}": value
        for kind in ("error", "out", "joint")
        for suffix, value in (
            ("count", int(np.sum(events[kind]))),
            ("rate", float(np.mean(events[kind]))),
            ("ucb", binomial_ucb(int(np.sum(events[kind])), len(events[kind]), alpha)),
        )
    }


def prepare(reference, refined, out, archive=None):
    if out.exists():
        raise FileExistsError("Choose a new results directory")
    out.mkdir(parents=True)
    rows = audit(reference, refined, archive)
    csv_write(out / "artifact_audit.csv", rows)
    source_review(out)
    dump(out / "confidence_ledger.json", ledger())
    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "libraries": {p: version(p) for p in ("numpy", "scipy", "matplotlib")},
        "reference": str(reference.resolve()),
        "refined": str(refined.resolve()),
    }
    result = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True, check=False
    )
    environment["git_status"] = (
        result.stdout if result.returncode == 0 else result.stderr.strip()
    )
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    environment["git_revision"] = (
        result.stdout.strip() if result.returncode == 0 else None
    )
    environment["source_hashes"] = {
        str(p.relative_to(ROOT)): sha(p) for p in Path(__file__).parent.glob("*.py")
    }
    dump(out / "environment.json", environment)
    selections, curves, geometry, spectra = [], [], [], []
    for mode in MODES:
        folder = refined / "scenarios" / mode
        raw = np.load(folder / "raw_probes.npz")
        radius = np.load(folder / "directional.npz")["integral_16"]
        old_folder = next((reference / "scenarios").glob(mode + "_seed*"))
        geom = json.loads((old_folder / "geometry.json").read_text())
        eig = np.asarray(geom["eigenvalues"])
        d = len(eig)
        grid = raw["empirical_scales"]
        expected = np.geomspace(
            chi2.isf(0.05, d) ** -0.5 * 1e-5, chi2.isf(0.05, d) ** -0.5, 121
        )
        if not np.array_equal(grid, expected) and not np.allclose(
            grid, expected, rtol=2e-15, atol=0
        ):
            raise ValueError("Grid differs from prescribed historical grid")
        if raw["empirical_joint"].shape != (121, 2048):
            raise ValueError("Unexpected calibration budget")
        eb = np.array(
            [
                bounded_ucb(
                    radius_survival(radius, s, d), ledger()["angular_alpha_scalar"]
                )
                for s in grid
            ]
        )
        cp = np.array(
            [
                binomial_ucb(int(k.sum()), 2048, ledger()["h_calibration_alpha_scalar"])
                for k in raw["empirical_joint"]
            ]
        )
        lh, kind = lh_bound(mode, eig, folder)
        spectra.append(
            {
                "mode": mode,
                "d": d,
                "lambda_min": min(eig),
                "lambda_max": max(eig),
                "trace": sum(eig),
                "gradient_norm": geom["gradient_norm"],
                "L_H": lh,
                "L_H_kind": kind,
            }
        )
        for i, s in enumerate(grid):
            curves.append(
                {
                    "mode": mode,
                    "index": i,
                    "sigma_h": s,
                    "J": d * s * s / 2,
                    "integral_ucb": eb[i],
                    "empirical_h_ucb": cp[i],
                    "empirical_h_count": int(raw["empirical_joint"][i].sum()),
                    "n_cal": 2048,
                }
            )
        for eps in EPS:
            base = original_scale(eig, lh, eps)
            jold = base * base * sum(eig) / 2
            for method in METHODS:
                sigma = (
                    base
                    if method == "original"
                    else select(grid, eb if method == "integral" else cp, eps)
                )
                if method == "empirical_iso":
                    selections.append(
                        {
                            "mode": mode,
                            "method": method,
                            "epsilon": eps,
                            "status": "pending_isotropic_calibration",
                        }
                    )
                    continue
                energy = sigma * sigma * (sum(eig) if method == "original" else d) / 2
                row = {
                    "mode": mode,
                    "method": method,
                    "epsilon": eps,
                    "sigma": sigma,
                    "J": energy,
                    "gain_original": energy / jold,
                    "status": "selected" if sigma else "no_certified_positive_scale",
                    "validation_status": "pending_fresh_8192",
                    "validation_n": 0,
                }
                # These old validation masks are optional descriptive evidence at
                # identical scales only. Selection above never inspects them.
                cached = folder / "validation_cache" / f"{float(sigma).hex()}.npz"
                if method != "original" and sigma > 0 and cached.exists():
                    events = np.load(cached)
                    row.update(metrics(events, ledger()["validation_alpha_scalar"]))
                    row.update(validation_status="inherited_2048", validation_n=2048)
                selections.append(row)
        for index in GEOMETRY_INDICES:
            j = d * grid[index] ** 2 / 2
            for family in ("h", "iso"):
                geometry.append(
                    {
                        "mode": mode,
                        "family": family,
                        "index": index,
                        "J": j,
                        "sigma": np.sqrt(2 * j / (d if family == "h" else sum(eig))),
                        "validation_status": "pending_fresh_8192",
                    }
                )
    csv_write(out / "calibration_grid.csv", curves)
    csv_write(out / "selected.csv", selections)
    csv_write(out / "epsilon_005.csv", [r for r in selections if r["epsilon"] == 0.05])
    csv_write(out / "geometry.csv", geometry)
    csv_write(out / "hessian_summary.csv", spectra)
    dump(
        out / "status.json",
        {
            "state": "partial_saved_data_reanalysis",
            "fresh_validation_completed": False,
            "missing": [
                "FashionMNIST IDX payload locally",
                "PyTorch locally",
                "isotropic calibration",
                "fresh validation",
            ],
            "reference_weights_and_geometry": "verified in original ZIP or reference directory",
        },
    )
    return selections
