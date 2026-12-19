"""Independent numerical audit from raw radii/masks, without scale reselection."""

import argparse
import json
from pathlib import Path

import numpy as np
from protocol import MODES, ROOT, csv_write, dump
from run import read_csv
from scipy.stats import beta, chi2


def cp(k, n, alpha):
    return 1.0 if k == n else float(beta.ppf(1 - alpha, k + 1, n - k))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument(
        "--statistics-only",
        action="store_true",
        help="Use included review inputs; no original data or Torch required",
    )
    args = p.parse_args()
    run = args.run
    rows = read_csv(run / "selected.csv")
    grids = read_csv(run / "calibration_grid.csv")
    geo = read_csv(run / "geometry.csv")
    l = json.loads((run / "confidence_ledger.json").read_text())
    config = json.loads((run / "config.json").read_text())
    assert len(rows) == 105 and len(geo) == 150
    assert l["validation_slots"] == 765 and config["validation_probes"] == 8192
    assert (
        abs(
            363
            * (
                l["angular_alpha_scalar"]
                + l["h_calibration_alpha_scalar"]
                + l["iso_calibration_alpha_scalar"]
            )
            + 765 * l["validation_alpha_scalar"]
            - 0.05
        )
        < 1e-16
    )
    review = run / "review_inputs"
    review.mkdir(exist_ok=True)
    raw_checked = set()
    cal_checks = 0
    spectra = read_csv(run / "hessian_summary.csv")
    if not args.statistics_only:
        import torch

        source_record = run / "original_source_review.json"
        source = json.loads(source_record.read_text())
        source.update(
            practical_estimator="Recovered original-project algorithm:100 normalized Gaussian directions, paired steps1e-4/5e-4, strict maximum of200 spectral-norm estimates; fresh declared float64 streams.",
            uniform_certification_of_practical=False,
        )
        metadata = (
            ROOT
            / "results/exp008_final_trained_comparison/continuation_setup_v001/original_practical_source.json"
        )
        if metadata.exists():
            source["practical_source"] = json.loads(metadata.read_text())
        dump(source_record, source)

        identities = json.loads(
            (ROOT / "results/pilot_lite_refined_v001/identity.json").read_text()
        )
    for mode in MODES:
        folder = ROOT / "results/pilot_lite_refined_v001/scenarios" / mode
        if args.statistics_only:
            data = np.load(review / f"{mode}_calibration_reused.npz")
            radius = data["integral16_radii"]
            raw = {
                "empirical_joint": data["empirical_h_joint"],
                "empirical_scales": data["sigma_h"],
            }
        else:
            radius = np.load(folder / "directional.npz")["integral_16"]
            raw = np.load(folder / "raw_probes.npz")
            np.savez_compressed(
                review / f"{mode}_calibration_reused.npz",
                integral16_radii=radius,
                empirical_h_joint=raw["empirical_joint"],
                sigma_h=raw["empirical_scales"],
            )
        hrow = next(r for r in spectra if r["mode"] == mode)
        d = int(hrow["d"])
        if args.statistics_only:
            h = np.load(review / f"{mode}_restricted_hessian.npz")["hessian"]
        else:
            ref = json.loads((folder / "reference.json").read_text())
            geometry_name = next(
                n
                for n, v in identities["reference"]["hashes"].items()
                if v == ref["geometry"]
            )
            geom = torch.load(
                ROOT
                / "results/exp008_final_trained_comparison/inputs_v001/reference"
                / geometry_name,
                map_location="cpu",
                weights_only=False,
            )
            h = geom["projected"][:d, :d].numpy()
            np.savez_compressed(review / f"{mode}_restricted_hessian.npz", hessian=h)
        eig = np.linalg.eigvalsh(h)
        for i, r in enumerate(g for g in grids if g["mode"] == mode):
            s = float(r["sigma_h"])
            x = chi2.sf((radius / s) ** 2, d)
            mean = x.mean()
            variance = np.sum((x - mean) ** 2) / (len(x) - 1)
            eb = min(
                1.0,
                mean
                + np.sqrt(2 * variance * np.log(2 / l["angular_alpha_scalar"]) / len(x))
                + 7 * np.log(2 / l["angular_alpha_scalar"]) / (3 * (len(x) - 1)),
            )
            assert abs(float(r["integral_ucb"]) - eb) < 1e-13
            assert (
                abs(
                    float(r["empirical_h_ucb"])
                    - cp(
                        int(raw["empirical_joint"][i].sum()),
                        2048,
                        l["h_calibration_alpha_scalar"],
                    )
                )
                < 2e-12
            )
            stage = (
                run
                / "raw"
                / mode
                / "calibration"
                / f"iso_{float(r['sigma_iso']).hex()}.npz"
            )
            a = np.load(stage)
            assert np.array_equal(a["error"] | a["out"], a["joint"])
            assert int(a["joint"].sum()) == int(r["empirical_iso_count"])
            assert (
                abs(
                    float(r["empirical_iso_ucb"])
                    - cp(int(a["joint"].sum()), 2048, l["iso_calibration_alpha_scalar"])
                )
                < 2e-12
            )
            cal_checks += 3
        practical = np.load(run / "raw" / mode / "practical.npz")
        assert practical["estimates"].shape == (100, 2)
        assert float(practical["L_H"]) == practical["estimates"].max()
        np.testing.assert_allclose(
            np.linalg.norm(practical["directions"], axis=1), 1, atol=1e-14
        )
        for row in (r for r in rows if r["mode"] == mode):
            method = row["method"]
            eps = float(row["epsilon"])
            sigma = float(row["sigma"])
            if method in ("original", "original_practical"):
                lh = (
                    float(hrow["L_H"])
                    if method == "original"
                    else float(practical["L_H"])
                )
                expected = min(1 / np.sqrt(max(eig)), 0.3 * min(eig) / lh) / np.sqrt(
                    chi2.ppf(1 - eps, d)
                )
                assert np.isclose(sigma, expected, rtol=3e-15, atol=0)
            else:
                key = {
                    "integral": "integral_ucb",
                    "empirical_h": "empirical_h_ucb",
                    "empirical_iso": "empirical_iso_ucb",
                }[method]
                scales = "sigma_iso" if method == "empirical_iso" else "sigma_h"
                good = [
                    float(g[scales])
                    for g in grids
                    if g["mode"] == mode and float(g[key]) <= eps
                ]
                assert sigma == max(good, default=0)
            j = sigma * sigma * (d if row["family"] == "h" else np.trace(h)) / 2
            assert np.isclose(j, float(row["J"]), rtol=3e-15, atol=0)
    for row in rows + geo:
        if not row.get("raw_validation"):
            continue
        path = run / row["raw_validation"]
        a = np.load(path)
        n = len(a["joint"])
        assert n == 8192
        assert np.array_equal(a["error"], a["relative"] > 0.1)
        assert np.array_equal(a["out"], 2 * a["q"] > 1)
        assert np.array_equal(a["joint"], a["error"] | a["out"])
        for event in ("error", "out", "joint"):
            k = int(a[event].sum())
            assert k == int(row[event + "_count"])
            assert float(row[event + "_rate"]) == k / n
            assert (
                abs(float(row[event + "_ucb"]) - cp(k, n, l["validation_alpha_scalar"]))
                < 2e-12
            )
        raw_checked.add(str(path))
        if row.get("epsilon"):
            expected = (
                "selected_and_validated"
                if float(row["joint_ucb"]) <= float(row["epsilon"])
                else "selected_validation_criterion_violated"
            )
            assert row["validation_status"] == expected
    ratios = []
    for mode in MODES:
        for eps in [0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2]:
            r = {
                x["method"]: x
                for x in rows
                if x["mode"] == mode and float(x["epsilon"]) == eps
            }
            ratios.append(
                {
                    "mode": mode,
                    "epsilon": eps,
                    "integral_over_practical": float(r["integral"]["J"])
                    / float(r["original_practical"]["J"]),
                    "integral_over_theoretical": float(r["integral"]["J"])
                    / float(r["original"]["J"]),
                    "integral_over_empirical_h": float(r["integral"]["J"])
                    / float(r["empirical_h"]["J"]),
                    "empirical_h_over_isotropic": float(r["empirical_h"]["J"])
                    / float(r["empirical_iso"]["J"]),
                    "interpretation": "validated selection ratios"
                    if all(
                        x["validation_status"] == "selected_and_validated"
                        for x in r.values()
                    )
                    else "selection ratios; inspect failed validation",
                }
            )
    csv_write(run / "energy_ratios.csv", ratios)
    stability = json.loads((run / "numerical_stability_summary.json").read_text())
    assert stability["all_sampled_classifications_agree"]
    assert stability["max_stable_mp_absolute_difference"] < 1e-8
    probes = read_csv(run / "numerical_stability.csv")
    mismatches = [
        {
            k: float(r[k])
            if k in ("sigma", "quadratic_energy", "direct_relative", "stable_relative")
            else r[k]
            for k in (
                "mode",
                "method",
                "sigma",
                "quadratic_energy",
                "direct_relative",
                "stable_relative",
            )
        }
        for r in probes
        if (float(r["direct_relative"]) > 0.1) != (float(r["mp70_relative"]) > 0.1)
    ]
    dump(
        run / "numerical_resolution.json",
        {
            "naive_classification_mismatches_on24_probes": len(mismatches),
            "mismatching_probes": mismatches,
            "minimum_tested_quadratic_energy": min(
                float(r["quadratic_energy"]) for r in probes
            ),
            "minimum_tested_sigma": min(float(r["sigma"]) for r in probes),
            "stable_classification_mismatches": sum(
                (float(r["stable_relative"]) > 0.1) != (float(r["mp70_relative"]) > 0.1)
                for r in probes
            ),
            "interpretation": "Empirical numerical resolution at tested probes, not a global rounding bound. Stable increments resolve decisions that naive logistic loss subtraction cannot.",
        },
    )
    receipt = {
        "passed": True,
        "selected_rows": len(rows),
        "calibration_bounds_recomputed": cal_checks,
        "validation_rows_checked": len(rows) + len(geo),
        "unique_validation_payloads": len(raw_checked),
        "ratio_rows": len(ratios),
        "confidence_slots": 765,
        "no_validation_reselection": True,
        "stability": stability,
        "frequency_violations": sum(
            float(r.get("joint_rate", 0)) > float(r["epsilon"]) for r in rows
        ),
        "upper_bound_violations": sum(
            r["validation_status"] == "selected_validation_criterion_violated"
            for r in rows
        ),
    }
    dump(run / "independent_audit.json", receipt)
    state = json.loads((run / "status.json").read_text())
    state.update(state="completed_locally_audited", independent_audit_passed=True)
    dump(run / "status.json", state)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
