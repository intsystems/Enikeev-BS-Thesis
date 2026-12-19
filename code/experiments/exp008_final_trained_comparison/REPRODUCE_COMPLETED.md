# Reproduce the completed local M06d comparison

Principal run: `results/exp008_final_trained_comparison/final_cpu_v001`.
The earlier `local_v001`–`local_v004` and smoke run are historical, not pooled.
The previous report/sources are preserved in
`continuation_setup_v001/previous_report_and_sources.zip`.

## Environment and inputs actually used

Python3.12; existing project `.venv`. `uv` was unavailable. Pip24.0 was bootstrapped
with `python -m ensurepip`; CPU Torch2.15.0+cpu and torchvision0.29.2+cpu were
installed offline from existing pip HTTP-cache wheels. Compatible local
typing_extensions/Jinja2/MarkupSafe packages were reused; installed dependency
versions and wheel hashes are recorded in the setup receipts. No global Python,
sudo, CUDA packages or network dataset download was used.

The original dataset was found in the preexisting local archive
`/home/kibredo/Downloads/arxive-20261211T120338Z-1-001.zip`, members
`arxive/datasets/FashionMNIST/raw/{train,t10k}-{images,labels}-idx*-ubyte`.
It was extracted into `data/m06d/FashionMNIST/raw/`. All four SHA-256 values
match refined `identity.json`; subset indices, class filtering, ordering,
float32 normalization and reference-vector identity are checked again by the loader.
The differently hashed MNIST/KMNIST files found elsewhere were rejected.

Checkpoints and three geometry payloads were copied, with hash verification,
from the existing original Pilot Lite ZIP into the new isolated directory
`results/exp008_final_trained_comparison/inputs_v001/reference/`.
Neither historical pilot directory was modified. Exact filenames and hashes
are in `artifact_audit.csv` and the reference identity ledger.

The practical settings were recovered from the original project's
`code/Sigma_star_experiments/get_data.ipynb`. The original notebook hash and
the restricted-Hessian/finite-difference excerpt are saved with the run.
Algorithm:100 normalized Gaussian directions, paired t=(1e-4,5e-4), strict
maximum of200 operator-norm estimates. The95% quantile is diagnostic and is
not used for selection. This transfers the recovered algorithm to the saved
Fashion models, using declared fresh float64 streams, not the historical
ResNet RNG state. No step or directional count was chosen from validation.

## Fixed configuration

`configs/final_cpu.toml`:2048 isotropic calibration probes,8192 independent
validation probes,100 practical directions, block128, seed620261218.
One BLAS/Torch thread. Reuse4096 integral16 radii,2048 H calibration masks,
and the121 prescribed scales. All seven epsilon values, all three modes,
all five methods remain. No training or expensive derivative envelopes.
Theoretical A1 uses tighter existing analytical mean-feature/norm-product
inequalities on exact data; previous loose cap values remain in Hessian summaries.

Alpha=.05: .01 Integral, .005 each direct family, .03 for765 validation slots.
The same grid confidence event covers all epsilon selections. The practical
sampled maximum has no claimed uniform analytical guarantee. Fresh normals
are shared across methods/scales inside a mode, but independent of calibration
and practical estimation. All curves use the same gradient-subtracted joint event.

## Full replay (existing exact data/reference artifacts required)

Use a NEW output name. Do not overwrite final_cpu_v001.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python experiments/exp008_final_trained_comparison/complete.py --config experiments/exp008_final_trained_comparison/configs/smoke_cpu.toml --output results/exp008_final_trained_comparison/smoke_cpu_v002
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python experiments/exp008_final_trained_comparison/complete.py --config experiments/exp008_final_trained_comparison/configs/final_cpu.toml --output results/exp008_final_trained_comparison/final_cpu_v002
OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/exp008_final_trained_comparison/stability.py results/exp008_final_trained_comparison/final_cpu_v002
OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/exp008_final_trained_comparison/audit_completed.py results/exp008_final_trained_comparison/final_cpu_v002
MPLCONFIGDIR=/tmp/mpl-m06d-final .venv/bin/python experiments/exp008_final_trained_comparison/report_completed.py results/exp008_final_trained_comparison/final_cpu_v002
pdflatex -halt-on-error -interaction=nonstopmode -output-directory semester_report semester_report/final_experimental_comparison.tex
pdflatex -halt-on-error -interaction=nonstopmode -output-directory semester_report semester_report/final_experimental_comparison.tex
```

The runner accepts explicit `--reference`, `--refined`, `--data-root` paths.
For interruption use the identical command/output plus `--resume`.
Source/config identity and atomic hashed stages are checked. A partially evaluated
stream repeats; completed stream/scale payloads are reused. Single writer only.
Timings after resume concern the current attempt; principal run was uninterrupted.

## Statistical review from the review ZIP alone

No dataset, checkpoints, training or Torch is needed for this audit. NumPy/SciPy
plus included src-layout package are sufficient. All reused radius/calibration
inputs are compactly included under `review_inputs/` rather than duplicating
historical runs. New raw masks, relative errors, q and normals are included.

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python3 experiments/exp008_final_trained_comparison/audit_completed.py results/exp008_final_trained_comparison/final_cpu_v001 --statistics-only
```

This independently recomputes all selection confidence bounds, maxima, exact
original scales, all validation counts/upper endpoints, joint masks and energy
ratios from full-precision values. The archive excludes the dataset and full
historical runs, so a fresh forward-loss replay still needs the exact external
dataset/reference payloads identified by SHA-256.

## Verification

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest tests/test_m06d_completion.py tests/test_trained_comparison.py tests/test_final_comparison_protocol.py tests/test_logistic_cpu.py tests/test_calibration.py tests/test_refinement_certificates.py tests/test_hvp.py tests/test_neural_checkpoints.py tests/test_directional_derivatives.py tests/test_derivative_envelopes.py tests/test_neural_calibration.py -q
.venv/bin/python -m ruff check experiments/exp008_final_trained_comparison src/landscape_mc/objectives/trained_comparison.py tests/test_m06d_completion.py
```

Actual results, stability checks, independently checked ratios and retained
negative findings are in the English PDF/Russian summary. Large ratios to the
theoretical rule are not substituted for measured ratios to the practical rule.
No claim of universal H geometry dominance, arbitrary covariance optimality,
downstream MC variance reduction or fair computational speedup is made.
