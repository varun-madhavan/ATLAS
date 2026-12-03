# VASP/ASE dimer

Use ASE's `DimerControl`, `MinModeAtoms`, and `MinModeTranslate` with an
agent-authored `run_calculation.py`; use the `vasp-ase-references` factory for
the force calculator. Preserve the starting constraints. Seed a normalized,
constraint-compatible mode from credible neighboring NEB images when
available; do not substitute random displacement for a meaningful band tangent
without a scientific reason.

`dimer_template.py` is an editable end-to-end starting point. Copy it and the
calculator factory into the attempt, then adapt the inputs and scientific
settings. The normalized NEB tangent is a direction: multiply it by a separate,
small initialization displacement before passing it to `MinModeAtoms.displace`
rather than moving the structure by the unit-normalized vector itself. For a
periodic system, form the neighboring-image displacement with the minimum-image
convention. Use the dimer mask to initialize only the intended active atoms;
the constraints retained on the seed govern motion during optimization.

The ASE dimer wrapper inverts force along its estimated lowest mode. Record the
optimizer return value, maximum physical force, final curvature, final mode,
candidate geometry, trajectory, and dimer logs. Convergence requires the force
criterion and negative curvature; it still requires VFA and connectivity
evidence. The calculator family does not alter those scientific requirements.

For VASP, keep one dedicated calculator directory. For MLIP, load UMA once.
Tune dimer rotation and translation settings from observed behavior rather than
copying VTST INCAR tags into ASE—they are different implementations.
