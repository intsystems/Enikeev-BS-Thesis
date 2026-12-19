"""Direct/stable/70-digit diagnostics on actual selected trained-model probes."""

import argparse
from pathlib import Path

import mpmath as mp
import numpy as np
from protocol import MODES, csv_write, dump
from run import load_model, read_csv


def direct(e, z):
    names = (
        ["linear.weight", "linear.bias"]
        if e.mode == "logistic"
        else (
            ["head.weight", "head.bias"]
            if e.mode == "frozen_head"
            else ["hidden.weight", "hidden.bias", "head.weight", "head.bias"]
        )
    )
    active = np.concatenate([e.p[n].ravel() for n in names])
    if e.mode != "full_mlp":
        logits = e.s + e.design @ z
        jac = e.design
    else:
        h = e.hidden @ z
        da = e.head @ z
        logits = (
            np.tanh(e.a + h) @ (e.p["head.weight"][0] + da)
            + e.p["head.bias"][0]
            + e.bias @ z
        )
        tanh = np.tanh(e.a)
        jac = (
            np.sum(
                e.p["head.weight"][0][None, :, None]
                * (1 - tanh * tanh)[:, :, None]
                * e.hidden,
                axis=1,
            )
            + tanh @ e.head
            + e.bias
        )
    total_norm = sum(np.sum(p * p) for p in e.p.values())
    loss0 = np.mean(np.logaddexp(0, e.s) - e.y * e.s) + e.l2 * total_norm / 2
    norm = total_norm + 2 * active @ (e.basis @ z) + z @ e.basis_gram @ z
    loss = np.mean(np.logaddexp(0, logits) - e.y * logits) + e.l2 * norm / 2
    gradient = (e.p0 - e.y) @ jac / len(e.y) + e.l2 * (active @ e.basis)
    q = z @ e.H @ z / 2
    return abs(loss - loss0 - gradient @ z - q) / q


def high_precision(e, z):
    mp.mp.dps = 70
    proj = e.project(z[None])
    q = mp.mpf(float(proj["q"][0]))
    penalty = mp.mpf(float(proj["penalty_q"][0]))
    value = mp.mpf(0)
    for i in range(len(e.x)):
        if e.mode != "full_mlp":
            s = mp.mpf(float(e.s[i]))
            ds = mp.mpf(float(proj["ds"][i, 0]))
            first = ds
        else:
            s = mp.mpf(float(e.p["head.bias"][0]))
            new = s + mp.mpf(float(proj["dc"][0]))
            first = mp.mpf(float(proj["dc"][0]))
            for j in range(32):
                a = mp.mpf(float(e.a[i, j]))
                w = mp.mpf(float(e.p["head.weight"][0, j]))
                h = mp.mpf(float(proj["h"][i, j, 0]))
                da = mp.mpf(float(proj["da"][j, 0]))
                t = mp.tanh(a)
                s += w * t
                new += (w + da) * mp.tanh(a + h)
                first += w * (1 - t * t) * h + da * t
            ds = new - s
        y = mp.mpf(float(e.y[i]))
        p = 1 / (1 + mp.exp(-s))
        value += (
            mp.log(1 + mp.exp(s + ds))
            - mp.log(1 + mp.exp(s))
            - y * ds
            - (p - y) * first
        )
    return float(abs(value / len(e.x) + penalty - q) / q)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    context = argparse.Namespace(
        reference=root
        / "results/exp008_final_trained_comparison/inputs_v001/reference",
        refined=root / "results/pilot_lite_refined_v001",
        data_root=root / "data/m06d",
    )
    rows = []
    selected = read_csv(args.run / "selected.csv")
    for mode in MODES:
        e, transform = load_model(context, mode)
        normals = np.load(args.run / "raw" / mode / "normals.npz")["validation"]
        for method in ["original", "original_practical", "integral", "empirical_h"]:
            row = next(
                r
                for r in selected
                if r["mode"] == mode
                and r["method"] == method
                and float(r["epsilon"]) == 0.05
            )
            points = normals[:2] * float(row["sigma"])
            if row["family"] == "h":
                points = points @ transform.T
            for i, z in enumerate(points):
                stable = e.evaluate(z[None])["relative"][0]
                naive = direct(e, z)
                precise = high_precision(e, z)
                rows.append(
                    {
                        "mode": mode,
                        "method": method,
                        "epsilon": 0.05,
                        "probe": i,
                        "sigma": float(row["sigma"]),
                        "quadratic_energy": float(z @ e.H @ z / 2),
                        "direct_relative": naive,
                        "stable_relative": stable,
                        "mp70_relative": precise,
                        "stable_mp_absolute_difference": abs(stable - precise),
                        "naive_mp_absolute_difference": abs(naive - precise),
                        "stable_classification_agrees": (stable > 0.1)
                        == (precise > 0.1),
                    }
                )
        print(mode, "stability complete", flush=True)
    csv_write(args.run / "numerical_stability.csv", rows)
    dump(
        args.run / "numerical_stability_summary.json",
        {
            "precision": "float64 primary;70 decimal digit diagnostics",
            "probes_per_mode": 8,
            "max_stable_mp_absolute_difference": max(
                r["stable_mp_absolute_difference"] for r in rows
            ),
            "all_sampled_classifications_agree": all(
                r["stable_classification_agrees"] for r in rows
            ),
            "scope": "limited actual trained-model probes; not interval certification; high precision uses fixed computed restricted designs",
        },
    )


if __name__ == "__main__":
    main()
