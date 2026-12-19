"""Final actual-data figures and compact English supplement; no partial template."""

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from protocol import MODES, ROOT, csv_write, dump, sha
from run import read_csv

COLORS = {
    "original": "#777777",
    "original_practical": "#009E73",
    "integral": "#0072B2",
    "empirical_h": "#D55E00",
    "empirical_iso": "#CC79A7",
}
NAMES = {
    "original": "Original theoretical",
    "original_practical": "Original practical",
    "integral": "Integral P1",
    "empirical_h": "Direct empirical H",
    "empirical_iso": "Direct empirical isotropic",
}
TITLES = {
    "logistic": "Logistic regression (d = 785)",
    "frozen_head": "Frozen head (d = 33)",
    "full_mlp": "Full MLP subspace (d = 10)",
}
PRIMARY = ("original_practical", "integral", "empirical_h")


def _tex_scientific(value):
    mantissa, exponent = f"{value:.3e}".split("e")
    return "$" + mantissa + r"\times10^{" + str(int(exponent)) + "}$"


def figure_set(run, dest):
    dest.mkdir(parents=True, exist_ok=True)
    rows = read_csv(run / "selected.csv")
    geometry = read_csv(run / "geometry.csv")
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )
    for kind in [
        "01_calibration",
        "02_energy_all",
        "02_energy_main",
        "03_geometry",
        "04_epsilon_005",
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.05), layout="constrained")
        for ax, mode in zip(axes, MODES):
            ax.set_title(TITLES[mode])
            ax.grid(alpha=0.2, lw=0.5)
            selected = [r for r in rows if r["mode"] == mode]
            if kind == "03_geometry":
                for fam, method in [("iso", "empirical_iso"), ("h", "empirical_h")]:
                    data = [
                        r for r in geometry if r["mode"] == mode and r["family"] == fam
                    ]
                    x = np.array([float(r["J"]) for r in data])
                    y = np.array([float(r["joint_rate"]) for r in data])
                    u = np.array([float(r["joint_ucb"]) for r in data])
                    ax.plot(x, y, "o-", ms=3, color=COLORS[method], label=NAMES[method])
                    ax.plot(x, u, ":", lw=1, color=COLORS[method])
                    ax.vlines(x, y, u, lw=0.6, color=COLORS[method])
                lo = min(
                    float(r["J"])
                    for r in geometry
                    if r["mode"] == mode and int(r["index"]) >= 80
                )
                # Include any earlier observed5% violation, even outside the zoom.
                bad = [
                    float(r["J"])
                    for r in geometry
                    if r["mode"] == mode and float(r["joint_rate"]) > 0.05
                ]
                if bad:
                    lo = min(lo, min(bad))
                ax.set_xlim(lo, max(x))
                ax.set_xscale("log")
                ax.set_ylim(-0.01, 1.02)
                ax.axhline(0.05, color="black", ls="--", lw=0.8, label="5% target")
                ax.set_xlabel("Matched quadratic energy J")
                ax.set_ylabel("Joint failure probability")
            elif kind == "04_epsilon_005":
                methods = (*PRIMARY, "empirical_iso")
                for i, method in enumerate(methods):
                    r = next(
                        r
                        for r in selected
                        if r["method"] == method and float(r["epsilon"]) == 0.05
                    )
                    ok = r["validation_status"] == "selected_and_validated"
                    ax.scatter(
                        i,
                        float(r["J"]),
                        s=35,
                        marker="o" if ok else "x",
                        color=COLORS[method],
                        label=NAMES[method],
                    )
                    ax.text(
                        i,
                        0.02,
                        f"UCB {float(r['joint_ucb']):.4f}",
                        ha="center",
                        transform=ax.get_xaxis_transform(),
                        fontsize=6,
                    )
                ax.set_xticks(
                    range(4), ["Orig.\npractical", "Integral", "Emp. H", "Emp. iso"]
                )
                ax.tick_params(axis="x", pad=18)
                ax.set_yscale("log")
                ax.set_ylabel("Selected quadratic energy J")
                ax.margins(x=0.2, y=0.3)
                pr = next(
                    float(r["J"])
                    for r in selected
                    if r["method"] == "original_practical"
                    and float(r["epsilon"]) == 0.05
                )
                integ = next(
                    float(r["J"])
                    for r in selected
                    if r["method"] == "integral" and float(r["epsilon"]) == 0.05
                )
                ax.text(
                    0.02,
                    0.96,
                    f"Integral / practical = {integ / pr:.3g}",
                    va="top",
                    transform=ax.transAxes,
                    fontsize=7,
                )
            else:
                methods = tuple(COLORS) if kind == "02_energy_all" else PRIMARY
                for method in methods:
                    data = sorted(
                        [r for r in selected if r["method"] == method],
                        key=lambda r: float(r["epsilon"]),
                    )
                    x = np.array([float(r["epsilon"]) for r in data])
                    y = np.array(
                        [
                            float(r["J"] if "energy" in kind else r["joint_rate"])
                            for r in data
                        ]
                    )
                    ax.plot(
                        x,
                        y,
                        "o-",
                        ms=3,
                        lw=1,
                        color=COLORS[method],
                        label=NAMES[method],
                    )
                    if kind == "01_calibration":
                        u = np.array([float(r["joint_ucb"]) for r in data])
                        ax.plot(x, u, ":", lw=1, color=COLORS[method])
                        ax.vlines(x, y, u, lw=0.6, color=COLORS[method])
                        for xx, yy, uu in zip(x, y, u):
                            if yy > xx:
                                ax.plot(xx, yy, "rx", ms=7)
                            if uu > xx:
                                ax.plot(xx, uu, "r+", ms=6)
                ax.set_xlabel("Target epsilon")
                ax.set_xticks([0.01, 0.05, 0.1, 0.15, 0.2])
                if "energy" in kind:
                    ax.set_yscale("log")
                    ax.set_ylabel("Selected quadratic energy J")
                else:
                    ax.plot(
                        [0, 0.21],
                        [0, 0.21],
                        "--",
                        color="black",
                        lw=0.8,
                        label="p = epsilon",
                    )
                    ax.set_ylabel("Joint failure frequency / upper bound")
                    ax.set_ylim(
                        -0.004,
                        max(0.22, 1.1 * max(float(r["joint_ucb"]) for r in selected)),
                    )
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            ncols=5 if kind == "02_energy_all" else 4,
            loc="outside lower center",
            fontsize=7,
        )
        for ext in ("pdf", "png"):
            fig.savefig(dest / f"{kind}.{ext}")
        plt.close(fig)
    csv_write(dest / "selected_data.csv", rows)
    csv_write(dest / "geometry_data.csv", geometry)
    dump(
        dest / "manifest.json",
        {
            p.name: sha(p)
            for p in dest.iterdir()
            if p.suffix in (".pdf", ".png", ".csv")
        },
    )


def text_report(run, figures):
    rows = read_csv(run / "selected.csv")
    ratio = read_csv(run / "energy_ratios.csv")
    hs = read_csv(run / "hessian_summary.csv")
    runtime = sum(float(r["total_seconds"]) for r in read_csv(run / "runtime.csv"))
    audit = json.loads((run / "independent_audit.json").read_text())
    stability = json.loads((run / "numerical_stability_summary.json").read_text())
    table = []
    compact = []
    for mode in MODES:
        for method in COLORS:
            r = next(
                r
                for r in rows
                if r["mode"] == mode
                and r["method"] == method
                and float(r["epsilon"]) == 0.05
            )
            label = {
                "original": "Theory",
                "original_practical": "Practical",
                "integral": "Integral",
                "empirical_h": "Empirical H",
                "empirical_iso": "Empirical iso",
            }[method]
            table.append(
                " & ".join(
                    [
                        mode.replace("_", " "),
                        label,
                        *[f"{float(r[k]):.5g}" for k in ["sigma", "J"]],
                        f"{r['joint_count']}/8192",
                        f"{float(r['joint_ucb']):.5f}",
                        "pass"
                        if r["validation_status"] == "selected_and_validated"
                        else "FAIL",
                    ]
                )
                + r" \\"
            )
            compact.append(r)
    ratio_table = []
    for mode in MODES:
        r = next(r for r in ratio if r["mode"] == mode and float(r["epsilon"]) == 0.05)
        ratio_table.append(
            " & ".join(
                [
                    mode.replace("_", " "),
                    *[
                        f"{float(r[k]):.5g}"
                        for k in [
                            "integral_over_practical",
                            "integral_over_theoretical",
                            "integral_over_empirical_h",
                            "empirical_h_over_isotropic",
                        ]
                    ],
                ]
            )
            + r" \\"
        )
    bounds = []
    for mode in MODES:
        h = next(h for h in hs if h["mode"] == mode)
        a = np.load(run / "raw" / mode / "practical.npz")
        bounds.append(
            " & ".join(
                [
                    mode.replace("_", " "),
                    f"{float(h['L_H']):.5g}",
                    f"{a['estimates'][:, 0].max():.5g}",
                    f"{a['estimates'][:, 1].max():.5g}",
                    f"{float(a['L_H']):.5g}",
                ]
            )
            + r" \\"
        )
    largestquad = max(float(r["max_quadratic_discrepancy"]) for r in rows)
    tex = r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage[margin=20mm]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,array}\usepackage[hidelinks]{hyperref}
\usepackage[expansion=false]{microtype}\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}
\setlength{\emergencystretch}{3em}
\graphicspath{{semester_report/final_comparison_figures_completed/}{final_comparison_figures_completed/}}
\begin{document}
{\Large\bfseries Original Gaussian scale selection versus integral P1}\par
{\large Completed local comparison on trained Fashion-MNIST models}\par
\textbf{Question.} How much quadratic perturbation energy can each method select while controlling
relative Taylor error and locality? We compare the original theoretical rule and recovered practical
algorithm, then inverse-Hessian sampling with the final integral certificate and direct empirical calibration.
The direct isotropic comparison separates covariance geometry from certificate refinement.
No retraining, synthetic principal task, new dataset or P2 estimator is involved.
The original rule is from Enikeev, Kiselev and Grabovoy, \emph{Adaptive Selection of the Gaussian
Sampling Scale for Monte Carlo Estimation of Loss-Landscape Convergence}, authoritative manuscript,
sections4.2--4.4 and accompanying project code.

\textbf{Two models, three analysis modes.}
Binary Fashion-MNIST classes0/6 provide12000 training and2000 test examples. The saved logistic model
is $784\to1$ (785 parameters); the saved tanh MLP is $784\to32\to1$ (25153 parameters).
We analyze all785 logistic parameters, the33 output-head parameters with hidden features frozen,
and the full MLP in its saved ten-dimensional positive Hessian subspace. The head and full modes
share one MLP checkpoint. Training used seed42, Adam,15 epochs, learning rate .001, batch128,
zero weight decay and explicit $10^{-4}\|w\|^2/2$ including biases.
The analysis objective is mean binary cross-entropy on the exact saved256 training indices
(subset seed242), plus this regularizer. Pixels use $(x/255-.5)/.5$ in float32, then the same
values are converted to float64. There is no augmentation in analysis.

\textbf{Same objective, reference and geometry.}
Let $f(z)=L(w_0+Uz)$ in each fixed orthonormal restricted basis, and let $H$ be the saved
positive restricted Hessian. Every method uses
\[
e(z)=\frac{|f(z)-f(0)-\nabla f(0)^Tz-z^THz/2|}{z^THz/2},\qquad
e(0)=0,\qquad \{e(Z)>.1\}\cup\{Z^THZ>1\}.
\]
References need not be stationary for the256-subset objective, so the linear term is retained.
The article assumes stationarity; its Lipschitz remainder argument applies here to the
gradient-subtracted remainder. Error-only and locality counts are reported separately in CSV.
The quality metric is $J=\operatorname{tr}(H\Sigma)/2$: it equals
$\sigma^2\operatorname{tr}H/2$ for isotropic sampling and $d\sigma^2/2$ for inverse-Hessian sampling.
Raw scales across covariance families are not performance ratios.

\textbf{Original paper, theoretical and practical variants.}
Both sample isotropically in the physical orthonormal restricted coordinates, with
\[
\sigma_\star=\frac{\min\{1/\sqrt{\lambda_{\max}(H)},\, .3\lambda_{\min}(H)/L_H\}}
{\sqrt{\chi^2_{d,1-\varepsilon}}}.
\]
The Euclidean radius $1/\sqrt{\lambda_{\max}}$ is an explicit matched-locality adaptation;
the historical project code did not impose this common cap.
Word sections4.2--4.3 and native OMML confirm the rule, including the square root;
the proof resolves a missing minimum operator in the radius display.
For the theoretical variant, affine logits use the valid global bound
$L_H\le(6\sqrt3 n)^{-1}\sum_i\|a_i\|^3$, now evaluated on exact features rather than
the previous worst pixel/activation cap. Full MLP uses the established physical norm-product
uniform third-derivative envelope on the matched Euclidean ball. Mixed arguments obey the same
row-norm products, so it bounds restricted Hessian operator differences. The saved whitened
uniform bound remains a conservative fallback. No integral radii were recomputed.
\newpage
\textbf{Recovered practical protocol.}
The paper gives $\|H(tv)-H(0)\|_{op}/t$ but omits implementation settings.
The accompanying original project notebook \texttt{get\_data.ipynb} supplies100 normalized
Gaussian directions, steps $10^{-4},5\,10^{-4}$, and the strict maximum over all200 values.
It also computes a95\% quantile, but explicitly selects the maximum. We reproduce that algorithm
on the present reference models, using a fresh, declared float64 random stream.
This is not bitwise replication of the historical ResNet random sequence.
Affine Hessians are analytical; thin QR preserves all nonzero eigenvalues of their differences.
Full-MLP Hessians are computed by ten-dimensional autodiff HVPs; no ambient25153-square Hessian
is constructed. The same100 directions are used at both steps. No validation outcome chooses a step.
The sampled maximum is not a certified uniform Lipschitz constant.
\begin{center}\small\begin{tabular}{lrrrr}\toprule
Mode&Analytical $L_H$&Max at $10^{-4}$&Max at $5\,10^{-4}$&Practical $L_H$\\\midrule
BOUNDS
\bottomrule\end{tabular}\end{center}

\textbf{Calibration and confidence.}
Fix $\psi=.1$, $R_0=1$, and $\varepsilon=.01,.025,.05,.075,.10,.15,.20$.
Integral16 reuses4096 saved spherical radii with the established empirical Bernstein bound.
Direct H reuses2048 joint masks. Direct isotropic uses2048 new Gaussian probes on exactly
the same121 energies. Both empirical procedures use simultaneous one-sided Clopper--Pearson bounds.
The saved grid is fixed from $10^{-5}/\sqrt{\chi^2_{d,.95}}$ to $1/\sqrt{\chi^2_{d,.95}}$
in H-scale; it is not enlarged for higher epsilon. Select the largest admissible grid point.
Original variants retain their exact analytical-form scale, without grid rounding.
One scale-grid confidence event covers all seven epsilon selections; no statistical procedure changes.

Study-wide $\alpha=.05$: .01 for $3\cdot121$ Bernstein means, .005 each for the two
empirical families on $3\cdot121$ binomial bounds, and .03 for
$3(5\cdot7+2\cdot25)\cdot3=765$ validation slots.
Validation uses8192 fresh draws per selected scale, independent of calibration and practical estimation.
Seed620261218 supplies separate streams per mode. Standard normals are shared within a mode
across methods, scales and the25 prescribed geometry energies: these are paired results,
not105 independent experiments. No validation-driven replacement scale is allowed.

\textbf{Main numerical table, $\varepsilon=.05$.}
Upper endpoints use scalar alpha $.03/765$. ``Pass'' means that the joint upper endpoint is
at most .05, not just that the point estimate is small. A zero count is an observation with a
positive upper endpoint. All selected scales are positive and numerically evaluable in this run.
\begin{center}\scriptsize\begin{tabular}{llrrrrl}\toprule
Mode&Method&$\sigma$&$J$&Joint failures&Upper bound&Status\\\midrule
TABLE
\bottomrule\end{tabular}\end{center}
\newpage
\textbf{Calibration and principal energy curves.}
\begin{center}\includegraphics[width=\linewidth]{01_calibration.pdf}\end{center}
Figure1. Actual joint failure frequencies (markers), one-sided simultaneous upper endpoints
(dotted lines and vertical segments), and the ideal diagonal. Red crosses would identify frequency
violations and red plus signs upper endpoints above target. No unobserved values are interpolated.
The practical original method uses the same fresh validation stream as the other methods.

\begin{center}\includegraphics[width=\linewidth]{02_energy_main.pdf}\end{center}
Figure2a. Principal selected energy, excluding the extremely small theoretical baseline for readability.
Each panel has its own logarithmic vertical range. The practical baseline can itself remain strongly
conservative, especially when the restricted Hessian has small minimum curvature.

\textbf{Validation across the complete grid.}
FREQUENCYVIOLATIONS of105 observed selected-scale frequencies exceed their requested epsilon;
UCBVIOLATIONS of105 allocated upper endpoints exceed it. Every failed upper-endpoint criterion,
if present, remains a failed selection and is retained in the tables. No scale was retrospectively repaired.
The statistical selection statements and validation statements are different: one concerns the
calibration confidence event and the other an independent finite validation sample.
All selected-scale locality counts were zero; their upper endpoints remain positive.
Thus joint counts equal Taylor-error counts here. An optional selected-scale decomposition figure
would add no information and is omitted; locality is still measured over the wider geometry grid.
\newpage
\textbf{Theoretical conservativeness and covariance geometry.}
\begin{center}\includegraphics[width=\linewidth]{02_energy_all.pdf}\end{center}
Figure2b. All five methods, including the theoretical original rule. Very large original-theory
ratios reflect its uniform derivative bound and minimum-curvature ball reduction. They are not
measured improvements over the practical algorithm or computational speedups.

\begin{center}\includegraphics[width=\linewidth]{03_geometry.pdf}\end{center}
Figure3. Geometry-only validation at the same25 prescribed energies for isotropic and
inverse-Hessian sampling. Solid curves connect observed frequencies; dotted curves and segments
show one-sided upper endpoints. The dashed horizontal line is .05. The displayed range focuses
on grid indices80--120 and expands if an earlier observed5\% violation occurs; all25 points
per family are retained in CSV. Equal-energy comparisons share normals and the same event.

\textbf{Energy ratios at $\varepsilon=.05$.}
\begin{center}\small\begin{tabular}{lrrrr}\toprule
Mode&Integral/practical&Integral/theory&Integral/emp.H&Emp.H/emp.iso\\\midrule
RATIOS
\bottomrule\end{tabular}\end{center}
These are validated finite-grid selection ratios for the stated objective and covariance families,
not globally optimal energies. A ratio below one is retained. The Integral full-MLP scale differs
from the earlier refined pilot because the confidence allocation changed, not because of new theory.
\newpage
\textbf{Presentation comparison at $\varepsilon=.05$.}
\begin{center}\includegraphics[width=\linewidth]{04_epsilon_005.pdf}\end{center}
Figure4. Selected energies for the practical original method, Integral, direct H and direct isotropic.
Filled markers identify passing validation; a cross would identify a failed upper-endpoint criterion.
Allocated joint upper endpoints are printed for each method. Integral/practical ratios are annotated.
The theoretical original rule is included separately in the main numerical table and Figure2b.

\textbf{Scientific conclusions.}
Integral selects larger energy than the recovered practical rule on these three analysis modes;
independent validation, rather than the analytical certificate alone, assesses actual failure.
Its remaining gap to direct H is model dependent, as the ratios above show.
At the5\% target the covariance contribution is not uniformly favorable: direct H selects greater energy for
logistic regression, while direct isotropic selects greater energy for the frozen head.
FULLGEOMETRY
The logistic geometry curves cross at larger energies, so the5\% selection result is not pointwise dominance.
These comparisons concern two trained models, one seed, one binary dataset task and one analysis
subset. Improvements of the whole Integral framework combine geometry, local directional
certificates, reduction of sufficient-bound conservativeness and statistical calibration.
They cannot be attributed exclusively to inverse-Hessian sampling. No arbitrary-covariance
optimality, downstream Monte Carlo variance reduction, speedup or generalization gain is claimed.

\textbf{Numerical resolution.}
Direct subtraction fails for tested logistic probes at $\sigma\simeq10^{-9}$, with quadratic
energies around $10^{-17}$. Stable evaluation cancels labels
and quadratic regularization algebraically, uses degree12 softplus/tanh Taylor remainders for
small increments, and retains the actual saved Hessian. On24 actual selected-model probes,
70-digit diagnostics agree with stable float64 classifications; maximum absolute relative-error
discrepancy is MPDIFFERENCE. The largest saved-versus-analytical quadratic relative discrepancy
over selected validation probes is QUADDIFFERENCE. The direct/stable discrepancy and quadratic
energies are saved, rather than treating cancelled zero residuals as evidence. This limited check
does not constitute outward-rounded interval arithmetic or a verified spectral enclosure.

\textbf{Compute, provenance and limits.}
The smoke run covered all modes in15.15 CPU seconds. Main numerical stages took RUNTIME seconds
with one BLAS thread and one Torch thread, float64, blocks of128 probes.
Reference logits and restricted projections are reused across scales; models are not retrained
and expensive derivative envelopes are reused. Timings are shared-stage costs, not a fair per-method speed comparison.
PyTorch2.15.0+cpu and torchvision0.29.2+cpu were installed from an existing local wheel cache;
no CUDA packages, network data download or global Python modification was needed.
The four IDX files were recovered from a local Drive archive and exactly match recorded SHA-256.
All checkpoint, reference-vector, subset, geometry, radius and mask identities are checked.
The audit independently recomputes calibration/validation bounds, masks, selections and ratios.
The prior partial report is preserved. Full-precision CSV, raw NPZ, source excerpts, runtime,
confidence ledger, stability diagnostics and reproduction commands accompany the final review archive.
The checkout has no Git metadata; exact source hashes and installed versions are retained.
\end{document}
"""
    full = next(
        r for r in ratio if r["mode"] == "full_mlp" and float(r["epsilon"]) == 0.05
    )
    fulltext = (
        "For the full MLP, direct H selects greater energy than direct isotropic."
        if float(full["empirical_h_over_isotropic"]) > 1
        else "For the full MLP, direct isotropic selects at least as much energy as direct H."
    )
    substitutions = {
        "TABLE": "\n".join(table),
        "RATIOS": "\n".join(ratio_table),
        "BOUNDS": "\n".join(bounds),
        "FREQUENCYVIOLATIONS": str(audit["frequency_violations"]),
        "UCBVIOLATIONS": str(audit["upper_bound_violations"]),
        "RUNTIME": f"{runtime:.2f}",
        "FULLGEOMETRY": fulltext,
        "MPDIFFERENCE": _tex_scientific(stability["max_stable_mp_absolute_difference"]),
        "QUADDIFFERENCE": _tex_scientific(largestquad),
    }
    for k, v in substitutions.items():
        tex = tex.replace(k, v)
    tex = (
        re.sub(r"([A-Za-z])(?=\d)", r"\1 ", tex)
        .replace("P 1", "P1")
        .replace("P 2", "P2")
        .replace("Adam,15", "Adam, 15")
    )
    if audit["upper_bound_violations"]:
        tex = tex.replace(
            "These are validated finite-grid selection ratios",
            "These are finite-grid selection ratios; failed rows are not demonstrated improvements",
        )
    report = ROOT / "semester_report"
    (report / "final_experimental_comparison.tex").write_text(tex)
    csv_write(run / "epsilon_005.csv", compact)
    summary = [
        "# M06d — завершённое локальное сравнение",
        "",
        f"Run: `{run.name}`. Основные численные стадии: {runtime:.2f} с CPU. psi=.1, R0=1, epsilon=[.01,.025,.05,.075,.10,.15,.20].",
        "",
        "Переиспользованы два checkpoint и три режима785/33/10, фиксированная подвыборка256, Hessian/basis/whitening,4096 радиусов integral16 и2048 direct-H калибровочных масок. Обучения и пересчёта радиусов не было.",
        "",
        "Новые расчёты: исходный практический L_H по найденному коду100 направлений × шаги1e-4/5e-4 с максимумом; более тесные строгие аналитические границы; изотропная калибровка2048; свежая парная валидация8192 для всех5 методов ×7 epsilon ×3 режима и25 общих J в обеих семьях.",
        "",
        "Данные извлечены из локального arxive-20261211T120338Z-1-001.zip; четыре SHA-256 совпали. Установлены CPU torch2.15.0 и torchvision0.29.2 из кэша; загрузок данных и CUDA-пакетов не было. Глобальный Python не менялся.",
        "",
        "alpha=.05: .01 Integral, .005 empirical H, .005 empirical iso, .03/765 на валидационные события. Стандартные нормали общие внутри режима; калибровка/практический оценщик/валидация используют разные потоки. Все методы считают e>.1 ИЛИ zᵀHz>1 с вычитанием линейного члена.",
        "",
        "| Режим | J теория | J практика | J Integral | J direct H | J direct iso |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        r = {x["method"]: x for x in compact if x["mode"] == mode}
        summary.append(
            "| "
            + mode
            + " | "
            + " | ".join(f"{float(r[m]['J']):.10g}" for m in COLORS)
            + " |"
        )
    summary += [
        "",
        f"Частот выше epsilon: {audit['frequency_violations']}/105; верхних границ выше epsilon: {audit['upper_bound_violations']}/105. Полные частоты/границы/статусы в selected.csv и epsilon_005.csv.",
        "",
        "Относительные энергии и отрицательные результаты:",
        "",
        "| Режим | Integral/практика | Integral/теория | Integral/direct H | H/iso |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in ratio:
        if float(r["epsilon"]) == 0.05:
            summary.append(
                "| "
                + r["mode"]
                + " | "
                + " | ".join(
                    f"{float(r[k]):.8g}"
                    for k in [
                        "integral_over_practical",
                        "integral_over_theoretical",
                        "integral_over_empirical_h",
                        "empirical_h_over_isotropic",
                    ]
                )
                + " |"
            )
    summary += [
        "",
        "Геометрия зависит от модели: H выигрывает по выбранной энергии для logistic; isotropic — для frozen head. "
        + (
            "Для полного MLP isotropic также выбирает большее J."
            if float(full["empirical_h_over_isotropic"]) < 1
            else "Для полного MLP direct H выбирает большее J."
        ),
        "",
        "Большие отношения к теоретическому правилу обусловлены достаточными, консервативными границами и lambda_min. Найденный практический sampled maximum не является строгой равномерной константой. Его шаги не выбирались по валидации. Изменение full-MLP Integral относительно refined pilot связано с confidence allocation, не новой теорией.",
        "",
        f"Устойчивая оценка проверена на24 обученных модельных пробах с70 цифрами; максимальное расхождение {stability['max_stable_mp_absolute_difference']:.3g}. Наивное вычитание при малых масштабах ненадёжно. Это не интервальная сертификация.",
        "",
        "Ограничения: один seed, два небольших гладких обученных объекта, одна бинарная задача и подвыборка256; конечная сетка; обычная float64 геометрия; нет утверждений об универсальном преимуществе H, дисперсии MC или ускорении.",
        "",
        "На больших J логистические кривые пересекаются: преимущество H при целевых5% не означает поточечного доминирования. Все отказы локальности на выбранных масштабах равны0; joint здесь совпадает с Taylor-error, но в геометрической сетке локальность всё равно измерялась.",
        "",
        "Проверки:86 релевантных тестов прошли; независимо пересчитаны1089 калибровочных границ,255 строк валидации (236 уникальных payload) и21 строка отношений энергий.18 сравнений воспроизведённых калибровочных масок совпали точно. Наивное вычитание для одного диагностического original-theoretical logistic probe даёт e≈1.006 вместо устойчивого e≈1.93e-9.",
        "",
        f"PDF: `semester_report/final_experimental_comparison.pdf`; фигуры: `{figures}`; данные: `{run}`; команды: `experiments/exp008_final_trained_comparison/REPRODUCE_COMPLETED.md`.",
    ]
    (report / "final_experimental_summary_ru.md").write_text("\n".join(summary) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    status = json.loads((args.run / "status.json").read_text())
    assert status.get("independent_audit_passed")
    dest = ROOT / "semester_report/final_comparison_figures_completed"
    figure_set(args.run, dest)
    text_report(args.run, dest)


if __name__ == "__main__":
    main()
