"""Check confidence accounting and original-rule locality without neural inputs."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chi2

from landscape_mc.calibration import bounded_ucb

spec = importlib.util.spec_from_file_location(
    "m06d_protocol",
    Path(__file__).resolve().parents[1]
    / "experiments/exp008_final_trained_comparison/protocol.py",
)
protocol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(protocol)


def test_study_wide_confidence_ledger():
    l = protocol.ledger()
    total = (
        3
        * 121
        * (
            l["angular_alpha_scalar"]
            + l["h_calibration_alpha_scalar"]
            + l["iso_calibration_alpha_scalar"]
        )
    )
    total += l["validation_slots"] * l["validation_alpha_scalar"]
    assert total == pytest.approx(0.05, abs=1e-16)
    assert l["validation_slots"] == 702


def test_original_isotropic_scale_respects_both_physical_constraints():
    eig = np.array([0.01, 2.0, 30.0])
    for epsilon in protocol.EPS:
        s = protocol.original_scale(eig, 3.2, epsilon)
        radius = s * np.sqrt(chi2.isf(epsilon, len(eig)))
        assert radius <= 1 / np.sqrt(max(eig))
        assert radius <= 0.3 * min(eig) / 3.2 + 1e-18
        assert s * s * sum(eig) / 2 != pytest.approx(s * s * len(eig) / 2, abs=1e-15)


def test_no_fabricated_positive_selection_below_bernstein_floor():
    b = bounded_ucb(np.zeros(64), protocol.ledger()["angular_alpha_scalar"])
    assert protocol.select([0.01, 0.1], [b, b], 0.01) == 0
    assert protocol.select([0.01, 0.1, 1.0], [0.009, 0.02, 0.2], 0.025) == 0.1
