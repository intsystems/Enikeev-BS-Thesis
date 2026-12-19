"""Render actual completed data; retain explicit blanks for unexecuted comparisons."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from protocol import MODES, ROOT, csv_write, dump, sha

LABELS = {
    "logistic": "Logistic regression (d = 785)",
    "frozen_head": "Frozen head (d = 33)",
    "full_mlp": "Full MLP subspace (d = 10)",
}
NAMES = {
    "original": "Original paper",
    "integral": "Integral16",
    "empirical_h": "Direct empirical",
    "empirical_iso": "Empirical isotropic",
}
COLORS = {"original": "#6e6e6e", "integral": "#0072b2", "empirical_h": "#d55e00"}


def read(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def num(row, key):
    return float(row[key]) if row.get(key) else np.nan


def fmt(value):
    if value is None or not np.isfinite(value):
        return "--"
    return f"{value:.4g}"


def figures(run, dest):
    dest.mkdir(parents=True, exist_ok=True)
    rows = read(run / "selected.csv")
    geometry = read(run / "geometry.csv")
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 220,
        }
    )
    for kind in ("01_calibration", "02_energy", "03_geometry"):
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.85), layout="constrained")
        for ax, mode in zip(axes, MODES):
            ax.set_title(LABELS[mode])
            ax.grid(alpha=0.2, linewidth=0.5)
            if kind == "03_geometry":
                for fam, color in [("iso", "#009e73"), ("h", "#d55e00")]:
                    r = [
                        r for r in geometry if r["mode"] == mode and r["family"] == fam
                    ]
                    x = [num(v, "J") for v in r]
                    y = [num(v, "joint_rate") for v in r]
                    upper = [num(v, "joint_ucb") for v in r]
                    ax.plot(
                        x,
                        y,
                        "o-",
                        ms=3,
                        color=color,
                        label="Empirical isotropic"
                        if fam == "iso"
                        else "Empirical inverse-Hessian",
                    )
                    ax.plot(x, upper, ":", color=color)
                if not any(r.get("joint_rate") for r in geometry if r["mode"] == mode):
                    ax.text(
                        0.5,
                        0.5,
                        "Isotropic observations unavailable\nPaired validation pending",
                        ha="center",
                        va="center",
                        transform=ax.transAxes,
                    )
                ax.set_xscale("log")
                energies = [num(v, "J") for v in geometry if v["mode"] == mode]
                ax.set_xlim(min(energies), max(energies))
                ax.set_xlabel("Matched quadratic energy J")
                ax.set_ylabel("Joint failure probability")
                ax.set_ylim(-0.02, 1.02)
            else:
                for method, color in COLORS.items():
                    r = [v for v in rows if v["mode"] == mode and v["method"] == method]
                    x = [num(v, "epsilon") for v in r]
                    if kind == "02_energy":
                        y = [num(v, "J") if num(v, "sigma") > 0 else np.nan for v in r]
                        ax.plot(x, y, "o-", color=color, ms=3, label=NAMES[method])
                    else:
                        y = [num(v, "joint_rate") for v in r]
                        upper = [num(v, "joint_ucb") for v in r]
                        inherited = any(
                            v.get("validation_status") == "inherited_2048" for v in r
                        )
                        ax.plot(
                            x,
                            y,
                            "o-",
                            color=color,
                            ms=3,
                            mfc="white" if inherited else color,
                            label=NAMES[method],
                        )
                        ax.plot(x, upper, ":", color=color, linewidth=1)
                        for xx, yy, uu in zip(x, y, upper):
                            if np.isfinite(yy):
                                ax.vlines(xx, yy, uu, color=color, lw=0.7)
                                if yy > xx:
                                    ax.plot(xx, yy, "rx", ms=6)
                ax.set_xlabel("Target epsilon")
                ax.set_xticks([0.01, 0.05, 0.1, 0.15, 0.2])
                if kind == "02_energy":
                    ax.set_yscale("log")
                    ax.set_ylabel("Selected quadratic energy J")
                else:
                    ax.plot(
                        [0, 0.21],
                        [0, 0.21],
                        "--",
                        color="black",
                        lw=0.7,
                        label="p = epsilon",
                    )
                    ax.set_ylabel("Observed joint failure / upper bound")
                    upper_values = [
                        num(v, "joint_ucb") for v in rows if v["mode"] == mode
                    ]
                    finite_upper = [v for v in upper_values if np.isfinite(v)]
                    ax.set_ylim(-0.005, max(0.25, 1.08 * max(finite_upper, default=0)))
                    if any(
                        v.get("validation_status") == "pending_fresh_8192"
                        for v in rows
                        if v["mode"] == mode
                    ):
                        ax.text(
                            0.03,
                            0.95,
                            "Partial: inherited n = 2048\nOriginal / missing scales pending",
                            va="top",
                            transform=ax.transAxes,
                            fontsize=7,
                        )
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, fontsize=6, loc="outside lower center", ncols=4)
        for ext in ("pdf", "png"):
            fig.savefig(dest / f"{kind}.{ext}")
        plt.close(fig)
    csv_write(dest / "01_calibration_data.csv", rows)
    csv_write(dest / "02_energy_data.csv", rows)
    csv_write(dest / "03_geometry_data.csv", geometry)
    dump(
        dest / "manifest.json",
        {
            p.name: sha(p)
            for p in dest.iterdir()
            if p.suffix in (".pdf", ".png", ".csv")
        },
    )


def report(run, figures_dir, report_dir):
    report_dir.mkdir(parents=True, exist_ok=True)
    rows = read(run / "selected.csv")
    state = json.loads((run / "status.json").read_text())
    complete = state["fresh_validation_completed"]
    status = (
        "Completed final comparison"
        if complete
        else "Partial saved-data comparison; final validation pending"
    )
    table = []
    for mode in MODES:
        for method in ("original", "integral", "empirical_h"):
            row = next(
                r
                for r in rows
                if r["mode"] == mode
                and r["method"] == method
                and float(r["epsilon"]) == 0.05
            )
            table.append(
                " & ".join(
                    [mode.replace("_", " "), NAMES[method]]
                    + [
                        fmt(num(row, k))
                        for k in (
                            "sigma",
                            "J",
                            "gain_original",
                            "joint_rate",
                            "joint_ucb",
                        )
                    ]
                )
                + r" \\"
            )
    table_text = "\n".join(table)
    # Absolute figure paths make the standalone TeX build independent of cwd.
    fig = lambda n: str((figures_dir / n).resolve())
    tex = r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}\usepackage{lmodern}
\usepackage[margin=20mm]{geometry}\usepackage{amsmath,amssymb,booktabs,graphicx,array}
\usepackage[hidelinks]{hyperref}\usepackage[expansion=false]{microtype}
\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}\setlength{\emergencystretch}{3em}
\begin{document}
{\Large\bfseries Controlled comparison on trained models}\par
{\large M06d experimental supplement}\par
\textbf{STATUS}\par
This supplement contains actual saved-data reanalysis and a fixed protocol for missing observations.
Unexecuted entries are blank, never zero. No model was retrained, no derivative envelope was recomputed,
and no synthetic task enters these results. The final three-method comparison is complete only when
fresh validation and isotropic calibration have actually run.

\textbf{Two trained models, three analysis modes.}
Binary Fashion-MNIST classes 0 (T-shirt/top) and 6 (Shirt) supply 12,000 training and 2,000 test examples.
The saved models are a linear $784\to1$ logistic regressor (785 parameters) and a
$784\to32\to1$ tanh MLP (25,153 parameters).
The analysis modes are all 785 logistic parameters, the 33 output-head parameters with hidden
features frozen, and the full MLP in its saved ten-dimensional positive Hessian subspace.
The last two modes share one trained checkpoint; they are not separately trained models.
Training: seed 42, Adam, 15 epochs, learning rate .001, batch size 128,
weight decay zero, explicit $10^{-4}\|w\|^2/2$ including biases.
The fixed analysis objective is mean binary cross-entropy on the saved 256 training indices
(subset seed 242), plus this regularizer. Training and analysis objectives differ.
Pixels use $(x/255-.5)/.5$ in float32; these fixed values are then converted to float64.
No augmentation or new data is used.

\textbf{Common event and energy.}
Within each mode the reference, orthonormal basis $U$, Hessian $H$ and objective are identical.
Write $f(z)=L(w_0+Uz)$, $q(z)=z^THz/2$. We use
\[
 e(z)=\frac{|f(z)-f(0)-\nabla f(0)^Tz-q(z)|}{q(z)},\qquad
 \mathcal F=\{e(Z)>.1\}\cup\{Z^THZ>1\}.
\]
At zero displacement $e(0)=0$; no selected positive scale is replaced by a zero-scale success.
Error-only, locality-only and joint counts are separately retained in CSV and NPZ.
The reference is not assumed stationary: saved gradient norms are .87084, .32964 and .10332.
The original paper assumes stationarity; retaining the linear term allows its remainder argument
to be used at these references without pretending that the assumption holds.

\textbf{Three principal methods.}
Original paper samples $Z\sim N(0,\sigma^2I)$ in original orthonormal restricted coordinates:
\[
 \sigma_{\rm old}=\frac{\min\{r,\,3\psi\lambda_{\min}(H)/L_H\}}
 {\sqrt{\chi^2_{d,1-\varepsilon}}},\qquad r=1/\sqrt{\lambda_{\max}(H)},\quad\psi=.1.
\]
This Euclidean cap is a \emph{matched-locality adaptation} of the original theoretical rule.
Integral16 uses the saved 16-cell directional integral certificate and empirical Bernstein
calibration. Direct empirical uses observed joint masks with one-sided binomial calibration.
Both sample $Z\sim N(0,\sigma^2H^{-1})$. Direct isotropic calibration is a supporting baseline.
Compare $J=\operatorname{tr}(H\Sigma)/2$: $J=\sigma^2\operatorname{tr}H/2$ for isotropic
and $J=d\sigma^2/2$ for inverse-Hessian sampling. Raw scales across families are not performance ratios.
\newpage
\textbf{Confidence and fixed calibration design.}
The target grid is $.01,.025,.05,.075,.10,.15,.20$, with $\psi=.1,R_0=1$ throughout.
Reuse the original refined 121-point logarithmic scale grid from
$10^{-5}/\sqrt{\chi^2_{d,.95}}$ to $1/\sqrt{\chi^2_{d,.95}}$.
Its endpoints remain fixed across every target epsilon. Integral16 reuses 4096 IID spherical directions;
direct inverse-Hessian calibration reuses 2048 IID Gaussian probes. Reuse recomputes confidence bounds,
not derivatives. New direct isotropic calibration uses 2048 fresh Gaussian probes at the same
121 energies, with $\sigma_{\rm iso}=\sqrt{2J/\operatorname{tr}H}$.
All methods select the largest admissible candidate. No extra scale is inserted after examining outcomes.

One experiment-wide $\alpha=.05$ is allocated as follows: .01 to the $3\cdot121$ Bernstein
bounds; .005 each to the $3\cdot121$ inverse-Hessian and isotropic binomial bounds;
.03 to $3(4\cdot7+2\cdot25)\cdot3=702$ validation event slots.
The scalar levels are $2.75482\,10^{-5}$, $1.37741\,10^{-5}$ and $4.27350\,10^{-5}$.
Bernstein uses $\bar x+\sqrt{2s^2\log(2/\alpha_s)/N}+7\log(2/\alpha_s)/(3(N-1))$,
clipped at one, with contributions $x_i=P(\chi_d>L_i/\sigma)$.
The same simultaneous scale-grid event covers selection at all seven epsilon values.
No epsilon-dependent switch to DKW is made. Clopper--Pearson upper bounds use
the corresponding scalar alpha. Union bounds do not require independence between methods or scales.

Validation uses 8192 fresh probes, seed 620261217, independent of calibration and angular observations.
Within each mode the same standard normals are shared across methods and scales; these are paired
observations, not independent experiments. Geometry curves evaluate 25 prescribed energies
(every fifth saved grid point) in both covariance families. Validation never changes selections.
The current partial release additionally shows inherited 2048-probe validation only at identical
saved scales, using the new allocated upper bound. These observations are not fresh or pooled with
future validation. Missing scales are visibly absent.

\textbf{Selected scales at $\varepsilon=.05$.}
Gain means energy relative to the theoretical rule instantiated with the conservative bounds below.
Missing validation is ``--''. Inherited validation uses $n=2048$ in this partial release.
\begin{center}\scriptsize
\begin{tabular}{llrrrrr}\toprule
Mode&Method&$\sigma$&$J$&Gain&Frequency&Upper bound\\\midrule
TABLE
\bottomrule\end{tabular}\end{center}
The inverse-Hessian integral/direct energy ratios are approximately .6813, .8254 and .3162
under this allocation. They are grid selections, not certified estimates of globally optimal energies.
The full-MLP selection differs from the earlier manuscript because the simultaneous confidence
allocation is different. This is not a newly improved directional radius.
\newpage
\textbf{Calibration curves and admissible energy.}
\begin{center}\includegraphics[width=\linewidth]{FIG1}\end{center}
Figure 1. Actual joint failure frequency (markers), one-sided simultaneous upper bounds
(dotted lines and vertical segments), and the diagonal. Hollow markers denote inherited validation.
Missing validation is not drawn. A crossing above the diagonal is not concealed or repaired by reselection.
The original-paper validation curve is unavailable in the partial release.

\begin{center}\includegraphics[width=\linewidth]{FIG2}\end{center}
Figure 2. Selected quadratic energy for the three principal methods. All displayed energy selections
were actually calculated. Logarithmic vertical scales expose the conservative original-rule realization.
Each panel has its own vertical range. Very large gains reflect both analytical bounds and sampling
geometry; they are not computational acceleration factors.

No fresh model evaluation has been completed in the local partial release. Old validation points
provide limited evidence at a subset of selected scales only. Consequently these plots cannot yet
support a final three-method calibration conclusion across the whole epsilon grid.
\newpage
\textbf{Geometry comparison at matched energy.}
\begin{center}\includegraphics[width=\linewidth]{FIG3}\end{center}
Figure 3. Prespecified comparison of direct isotropic and inverse-Hessian families, with point
estimates and dotted one-sided upper bounds where evaluated. Empty panels are an explicit
execution blocker, not evidence of zero failure. The accompanying CSV retains every prescribed
energy and scale even when observations are missing.

\textbf{What the comparison can establish.}
Original-to-integral gain combines covariance choice, ball/minimum-eigenvalue reduction,
derivative-bound conservativeness and directional averaging. Isolating the covariance effect
requires the two empirical curves at matched $J$. Their missing isotropic observations preclude
that conclusion here. There is no claim of universal superiority of inverse-Hessian sampling.
Within the same inverse-Hessian family the observed gap between integral and direct calibration
quantifies remaining sufficient-certificate and statistical conservativeness on a finite grid.
It does not alone identify which derivative inequality causes the gap.

\textbf{Original-rule upper bounds.}
For affine logits, $|\ell'''|\le1/(6\sqrt3)$ and
$L_H\le(6\sqrt3 n)^{-1}\sum_i\|a_i\|^3$.
Bounded pixels imply $\|a_i\|\le\sqrt{785}$; bounded frozen tanh features imply
$\|a_i\|\le\sqrt{33}$. We instantiate their conservative global caps, yielding
$L_H=2116.3749252$ and $18.24143635$. These use analytical derivatives, not sampled maxima.
Exact feature norms could give smaller bounds, but are not substituted after observing results.
For the full MLP, the saved uniform third bound $M_3$ on the whitened unit ball gives
$L_H\le M_3\lambda_{\max}^{3/2}=1.67718156\,10^6$ on $\|z\|\le r$.
The saved norm-product composition argument also bounds mixed arguments: each derivative
product is bounded by the same row norms and then summed. Thus the bound controls restricted
Hessian operator differences; it is not a maximum over sampled rays. The Euclidean ball maps
into the whitened unit ball. These valid real-arithmetic bounds can be very loose.

\textbf{Interpretation limits.}
One seed, one binary dataset task, one subset and one narrow architecture family cannot establish
universality. No runtime, downstream Monte Carlo variance reduction, speedup or generalization gain
is claimed. Historical run times are not used as a matched cost comparison.
\newpage
\textbf{Source verification and numerical resolution.}
The authoritative local source is the archived Word paper, sections 4.2--4.4.
Native Word OMML confirms the radical in the scale formula. The radius display lacks an explicit
minimum; its proof requires both inequalities and resolves the intended intersection.
Section 4.4 gives $\|H(tv)-H(0)\|_{op}/t$ along unit directions but omits $M$, $t$ and
the aggregation operator. Its exact experimental estimator cannot be reproduced from that source.
It is therefore not silently replaced by an invented protocol and is excluded separately.
A sampled maximum would in any case not certify a uniform Hessian-Lipschitz constant.

The smallest original logistic scale is around $10^{-10}$. Subtracting separately evaluated
losses would be dominated by cancellation relative to $q$. The new evaluator cancels labels and
quadratic regularization algebraically. It uses stable softplus and tanh increments, degree-12
Taylor evaluation for small logit/hidden increments, and retains the actual saved Hessian in
the denominator and remainder. Analytical-versus-saved quadratic discrepancy is recorded.
High-precision tests include full tanh remainders at $10^{-10}$; these test arithmetic code,
not unexecuted trained-model validation. Float64 geometry, derivative bounds and confidence
computations are not outward-rounded interval proofs. Whitening residuals are diagnostics.

\textbf{Reuse audit and reproducibility.}
All hashed refined artifacts (direction chunks, radii, raw masks, grids and validation stages)
are verified against completion manifests. The original ZIP contains the exact two checkpoints
and three geometry payloads matching the refined reference ledger. Historical directories are
read-only. Their local extracted copy lacks the binary tensors; the ZIP contains them.
Fashion-MNIST IDX payloads and PyTorch are absent locally. Dataset hashes, subset indices,
reference-vector hashes and whitening are mandatory execution gates. There is no retraining,
dataset download or geometry recomputation fallback. Separate completed runs are never overwritten.
The refined run records source hashes but lacks its own complete archived source snapshot;
hash checks cannot reconstruct an absent snapshot or certify floating-point mathematics.

Local CPU reanalysis, figure generation and tests use the existing Python 3.12 environment;
\texttt{uv} and Git metadata are unavailable here. Git failure and source hashes are recorded.
The companion Colab notebook loads existing Drive artifacts and performs only missing queries.
Although compatible with a T4 runtime, restricted logit-increment evaluation is implemented in
NumPy on CPU after tensor import; no expensive derivative or full-network autodiff is needed.
The 121 isotropic calibration scales and at most 78 validation slots per mode cost at most
$121\cdot2048+78\cdot8192=886784$ perturbations per mode before duplicate-scale reuse.
This is a budget count, not a measured runtime. Working batches contain 32 perturbations.

\textbf{Artifacts.} Full-precision CSV, raw stage NPZ, confidence allocation, source review,
hash audit and execution status reside in the versioned results directory. The three vector PDFs,
PNG previews and exact plotted data reside in the separate conference-figure directory.
The Russian summary and experiment README contain exact local and Colab commands.
\end{document}
"""
    for token, value in [
        ("STATUS", status),
        ("TABLE", table_text),
        ("FIG1", fig("01_calibration.pdf")),
        ("FIG2", fig("02_energy.pdf")),
        ("FIG3", fig("03_geometry.pdf")),
    ]:
        tex = tex.replace(token, value)
    if complete:
        tex = tex.replace(
            "This supplement contains actual saved-data reanalysis and a fixed protocol for missing observations.",
            "This supplement contains saved-data reanalysis and newly executed calibration and validation.",
        )
        tex = tex.replace(
            "The final three-method comparison is complete only when\nfresh validation and isotropic calibration have actually run.",
            "Fresh validation and isotropic calibration have completed on the exact saved models.",
        )
        tex = tex.replace(
            "The current partial release additionally shows inherited 2048-probe validation only at identical\nsaved scales, using the new allocated upper bound. These observations are not fresh or pooled with\nfuture validation. Missing scales are visibly absent.",
            "Fresh validation replaces the partial release's inherited masks. Old and new validation are not pooled.",
        )
        tex = tex.replace(
            "Inherited validation uses $n=2048$ in this partial release.",
            "Validation uses 8192 fresh probes.",
        )
        tex = tex.replace(
            "The original-paper validation curve is unavailable in the partial release.",
            "The original-paper curve uses the same fresh validation stream within each mode.",
        )
        tex = tex.replace(
            "No fresh model evaluation has been completed in the local partial release. Old validation points\nprovide limited evidence at a subset of selected scales only. Consequently these plots cannot yet\nsupport a final three-method calibration conclusion across the whole epsilon grid.",
            "Fresh validation is independent of all scale selections; outcomes are retained even when a target is exceeded.",
        )
        tex = tex.replace(
            "Their missing isotropic observations preclude\nthat conclusion here.",
            "Both empirical geometry curves are now evaluated on the prescribed energy grid.",
        )
        tex = tex.replace(
            "Fashion-MNIST IDX payloads and PyTorch are absent locally.",
            "The execution environment loaded the existing Fashion-MNIST IDX files and PyTorch tensors.",
        )
        completed_rows = [r for r in rows if r.get("validation_status") == "fresh_8192"]
        violations = sum(
            num(r, "joint_rate") > num(r, "epsilon") for r in completed_rows
        )
        ucb_exceeds = sum(
            num(r, "joint_ucb") > num(r, "epsilon") for r in completed_rows
        )
        tex = tex.replace(
            "\\textbf{Interpretation limits.}",
            f"Fresh selected-scale validation: {violations} frequencies and {ucb_exceeds} upper endpoints exceed their target epsilon. "
            "No reselection was performed.\\par\n\\textbf{Interpretation limits.}",
        )
    target = report_dir / "final_experimental_comparison.tex"
    target.write_text(tex)
    summary = [
        "# M06d: итоговое контролируемое сравнение",
        "",
        "Статус: "
        + (
            "численные вычисления завершены; текст требует проверки после запуска."
            if complete
            else "частичный локальный пересчёт; полное сравнение ещё не выполнено."
        ),
        "",
        (
            "Переиспользованы два обученных checkpoint (в исходном ZIP), три геометрии, подвыборка из 256 наблюдений, "
            "4096 радиусов integral16 на режим, сетка из 121 масштаба и 2048 калибровочных масок на режим. "
            "Проверены SHA-256 всех файлов в refined completion manifests и 11 исходных ссылок. "
            "Обучения и пересчёта производных не было."
        ),
        "",
        (
            "Новые вычисления: одновременные границы Bernstein/Clopper–Pearson и выборы для семи epsilon; "
            "исходное изотропное правило с консервативными аналитическими L_H; повторный расчёт границ "
            "для доступных старых валидационных масок. Подготовлен устойчивый вычислитель остатка и Colab-путь."
        ),
        "",
        (
            "Протокол: psi=0.1, R0=1; событие e>psi ИЛИ zᵀHz>1; линейный член вычитается у всех методов. "
            "epsilon=[.01,.025,.05,.075,.10,.15,.20]. Сравнивается J=tr(HΣ)/2. "
            "alpha=.05 делится .01/.005/.005/.03 между integral, empirical H, empirical iso и валидацией. "
            "Одно событие на всю сетку покрывает все epsilon. Новая валидация: 8192, общий normal внутри режима, "
            "независимый от калибровки seed 620261217; без довыбора по валидации."
        ),
        "",
        "Результаты при epsilon=.05 (I — integral, D — empirical H):",
        "",
        "| Режим | J old | J I | J D | I/D |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        r = {
            v["method"]: v
            for v in rows
            if v["mode"] == mode and float(v["epsilon"]) == 0.05
        }
        summary.append(
            f"| {mode} | {num(r['original'], 'J'):.12g} | {num(r['integral'], 'J'):.12g} | "
            f"{num(r['empirical_h'], 'J'):.12g} | {num(r['integral'], 'J') / num(r['empirical_h'], 'J'):.8f} |"
        )
    summary += [
        "",
        (
            "При тех же масштабах сохранённые валидационные частоты/новые UCB приведены в epsilon_005.csv. "
            "Пустые поля означают отсутствие наблюдений. Это не нулевые отказы. Старые маски n=2048 не выдаются за свежие."
        ),
        "",
        (
            "Главный предел интерпретации: большие gains относительно old зависят от строгих, но очень грубых L_H. "
            "Без эмпирической изотропной кривой отделить эффект ковариации нельзя. Integral остаётся ниже direct H; "
            "универсальное превосходство, ускорение и уменьшение дисперсии MC не установлены."
        ),
        "",
        (
            "Формула сверена с Word §4.2–4.3 и OMML: min радиусов / sqrt(chi-square quantile). "
            "В §4.4 отсутствуют M, t и агрегация практического оценщика; точное воспроизведение невозможно. "
            "Выборочный максимум не считается сертифицированной константой."
        ),
        "",
        (
            "Блокер локального завершения: нет исходных IDX Fashion-MNIST и PyTorch. Весовые файлы/геометрия "
            "найдены в ZIP, новые модели не генерировались. Изотропная калибровка и свежая валидация остаются для Colab. "
            "Рисунок 1 частичный, рисунок 3 явно помечен как ожидающий вычислений."
        ),
        "",
        (
            f"CSV и аудит: `{run}`. Фигуры PDF/PNG и данные: `{figures_dir}`. "
            "PDF/TeX: `semester_report/final_experimental_comparison.*`. "
            "Команды: `experiments/exp008_final_trained_comparison/README.md`. "
            "Colab: `notebooks/M06d_final_comparison_colab.ipynb`."
        ),
    ]
    summary_text = "\n".join(summary) + "\n"
    if complete:
        summary_text = summary_text.replace(
            "численные вычисления завершены; текст требует проверки после запуска.",
            "численные вычисления завершены; свежая валидация выполнена.",
        )
        summary_text = summary_text.replace(
            "Без эмпирической изотропной кривой отделить эффект ковариации нельзя.",
            "Эффект ковариации оценивается по двум эмпирическим кривым при общем J.",
        )
        summary_text = summary_text.replace(
            "Блокер локального завершения: нет исходных IDX Fashion-MNIST и PyTorch. Весовые файлы/геометрия "
            "найдены в ZIP, новые модели не генерировались. Изотропная калибровка и свежая валидация остаются для Colab. "
            "Рисунок 1 частичный, рисунок 3 явно помечен как ожидающий вычислений.",
            "Изотропная калибровка и свежая валидация выполнены на существующих данных и моделях; "
            "полные результаты — в CSV/NPZ. Новые модели не генерировались.",
        )
        summary_text = summary_text.replace(
            "При тех же масштабах сохранённые валидационные частоты/новые UCB приведены в epsilon_005.csv. "
            "Пустые поля означают отсутствие наблюдений. Это не нулевые отказы. Старые маски n=2048 не выдаются за свежие.",
            "Свежие валидационные частоты/UCB приведены в epsilon_005.csv; n=8192, без объединения со старыми масками.",
        )
    (report_dir / "final_experimental_summary_ru.md").write_text(summary_text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--figures", type=Path)
    p.add_argument("--report-dir", type=Path, default=ROOT / "semester_report")
    args = p.parse_args()
    dest = args.figures or args.run / "figures"
    figures(args.run, dest)
    report(args.run, dest, args.report_dir)


if __name__ == "__main__":
    main()
