"""High-level stellarator optimizer aimed at reactor-relevant equilibria.

This script builds a practical multi-objective optimization problem using DESC's
native equilibrium and objective stack. The default setup starts from the
``reactor_QA`` equilibrium and improves force balance, quasi-symmetry quality,
and proxy stability metrics while keeping profile physics fixed.
"""

from __future__ import annotations

import argparse

import numpy as np

from desc.examples import get
from desc.grid import LinearGrid
from desc.objectives._equilibrium import ForceBalance
from desc.objectives._geometry import AspectRatio, Volume
from desc.objectives._omnigenity import QuasisymmetryBoozer
from desc.objectives._stability import MagneticWell, MercierStability
from desc.objectives.getters import get_fixed_boundary_constraints
from desc.objectives.linear_objectives import FixBoundaryR, FixBoundaryZ
from desc.objectives.objective_funs import ObjectiveFunction


def _drop_boundary_constraints(constraints):
    """Remove boundary-fixing constraints for shape optimization studies."""
    return tuple(
        con
        for con in constraints
        if not isinstance(con, (FixBoundaryR, FixBoundaryZ))
    )


def build_fusion_viability_objective(
    eq,
    helicity=(1, 0),
    aspect_ratio_target=6.0,
    min_volume=None,
):
    """Build a weighted objective for reactor-oriented stellarator optimization."""
    grid = LinearGrid(
        rho=np.linspace(1 / eq.L_grid, 1, eq.L_grid) - 1 / (2 * eq.L_grid),
        M=eq.M_grid,
        N=eq.N_grid,
        NFP=eq.NFP,
        sym=False,
    )
    candidates = [
        QuasisymmetryBoozer(eq=eq, helicity=helicity, grid=grid, weight=2),
        AspectRatio(eq=eq, target=aspect_ratio_target, weight=0.5),
        MagneticWell(eq=eq, bounds=(0, np.inf), grid=grid, weight=0.5),
        MercierStability(eq=eq, bounds=(0, np.inf), grid=grid, weight=0.5),
    ]
    if min_volume is not None:
        candidates.append(Volume(eq=eq, bounds=(min_volume, np.inf), weight=0.25))
    objectives = []
    for candidate in candidates:
        trial = ObjectiveFunction(candidate)
        trial.build(verbose=0)
        if candidate.dim_f > 0:
            objectives.append(candidate)
    return ObjectiveFunction(tuple(objectives))


def compute_fusion_metrics(eq):
    """Compute scalar baseline/optimized metrics for side-by-side comparison."""
    objective = build_fusion_viability_objective(eq)
    objective.build(verbose=0)
    return {
        "objective": float(objective.compute_scalar(objective.x(eq))),
        "aspect_ratio": float(eq.compute("R0/a")["R0/a"]),
        "volume": float(eq.compute("V")["V"]),
    }


def format_metric_comparison(baseline_metrics, optimized_metrics):
    """Format baseline vs optimized metrics for CLI/post output."""
    lines = ["metric,baseline,optimized,delta,relative_delta_percent"]
    for metric, baseline in baseline_metrics.items():
        optimized = optimized_metrics[metric]
        delta = optimized - baseline
        rel_delta = 100 * delta / baseline if baseline != 0 else float("nan")
        lines.append(
            f"{metric},{baseline:.8e},{optimized:.8e},{delta:.8e},{rel_delta:.3f}"
        )
    return "\n".join(lines)


def optimize_stellarator(
    start="reactor_QA",
    output_path="fusion_viable_stellarator_output.h5",
    optimizer="proximal-lsq-exact",
    maxiter=50,
    gtol=1e-8,
    optimize_boundary=False,
    verbose=3,
):
    """Optimize an example stellarator toward fusion-relevant metrics.

    Parameters
    ----------
    start : str
        Example equilibrium from ``desc.examples.listall`` to start from.
    output_path : str
        File path where the optimized equilibrium is saved.
    optimizer : str
        DESC optimizer backend name.
    maxiter : int
        Maximum optimization iterations.
    gtol : float
        Gradient-norm termination tolerance.
    optimize_boundary : bool
        If True, unfreezes boundary Fourier coefficients.
    verbose : int
        Verbosity level for DESC optimization output.
    """
    eq = get(start)
    baseline_metrics = compute_fusion_metrics(eq)

    objective = build_fusion_viability_objective(eq)
    constraints = get_fixed_boundary_constraints(eq=eq, profiles=True)
    constraints += (ForceBalance(eq=eq),)
    if optimize_boundary:
        constraints = _drop_boundary_constraints(constraints)

    eq_opt, result = eq.optimize(
        objective=objective,
        constraints=constraints,
        optimizer=optimizer,
        maxiter=maxiter,
        gtol=gtol,
        copy=True,
        verbose=verbose,
    )
    eq_opt.save(output_path)
    optimized_metrics = compute_fusion_metrics(eq_opt)
    comparison = format_metric_comparison(baseline_metrics, optimized_metrics)
    if verbose > 0:
        print("\nBaseline vs optimized metrics")
        print(comparison)
    return eq_opt, result, comparison


def main():
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="reactor_QA")
    parser.add_argument("--output", default="fusion_viable_stellarator_output.h5")
    parser.add_argument("--optimizer", default="proximal-lsq-exact")
    parser.add_argument("--maxiter", type=int, default=50)
    parser.add_argument("--gtol", type=float, default=1e-8)
    parser.add_argument("--optimize-boundary", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    _, _, comparison = optimize_stellarator(
        start=args.start,
        output_path=args.output,
        optimizer=args.optimizer,
        maxiter=args.maxiter,
        gtol=args.gtol,
        optimize_boundary=args.optimize_boundary,
        verbose=0 if args.quiet else 3,
    )
    if args.quiet:
        print(comparison)


if __name__ == "__main__":
    main()
