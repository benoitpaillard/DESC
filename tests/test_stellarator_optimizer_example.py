"""Tests for the high-level stellarator optimizer example."""

import pytest

from desc.examples import get
from desc.examples.stellarator_optimizer import (
    _drop_boundary_constraints,
    build_fusion_viability_objective,
    compute_fusion_metrics,
    format_metric_comparison,
)
from desc.objectives.getters import get_fixed_boundary_constraints
from desc.objectives.linear_objectives import FixBoundaryR, FixBoundaryZ


@pytest.mark.unit
def test_fusion_viability_problem_builder():
    """Helper should build expected objective terms and editable constraints."""
    eq = get("SOLOVEV")
    objective = build_fusion_viability_objective(eq, min_volume=20)
    constraints = get_fixed_boundary_constraints(eq=eq)
    relaxed_constraints = _drop_boundary_constraints(constraints)

    objective_names = [obj.name for obj in objective.objectives]
    assert len(objective_names) >= 3
    assert "Mercier Stability" in objective_names
    assert "Magnetic Well" in objective_names
    assert "volume" in objective_names
    assert not any(
        isinstance(con, (FixBoundaryR, FixBoundaryZ)) for con in relaxed_constraints
    )


@pytest.mark.unit
def test_metric_comparison_formatter():
    """Formatter should include baseline and optimized metrics in CSV rows."""
    eq = get("SOLOVEV")
    baseline = compute_fusion_metrics(eq)
    optimized = baseline.copy()
    optimized["objective"] *= 0.95
    report = format_metric_comparison(baseline, optimized)
    assert report.startswith("metric,baseline,optimized,delta,relative_delta_percent")
    assert "objective" in report
    assert "aspect_ratio" in report
    assert "volume" in report
