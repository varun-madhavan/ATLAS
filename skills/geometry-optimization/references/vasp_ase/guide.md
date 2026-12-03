# VASP/ASE geometry optimization

Create `run_calculation.py` in the attempt directory and copy/adapt the
calculator factory from `vasp-ase-references`. Read an ASE-supported input,
preserve its cell, PBC, atom ordering, and constraints, attach a calculation-
specific calculator, and run an ASE optimizer. Choose the optimizer, force
threshold, step bound, and calculator settings from the actual system and
target theory.

Write a restartable trajectory, optimizer log, final ASE-readable geometry,
and a small JSON summary containing the optimizer return value, final energy,
maximum unconstrained force, settings, and artifact paths. An exit code of zero
does not by itself establish force convergence.

`endpoint_optimization_template.py` is a compact editable starting point, not a
required workflow.
