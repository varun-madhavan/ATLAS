# VASP GO — backend-specific details

## Input files

- `POSCAR` — The geometry you want to optimize. Make sure it is formatted correctly as VASP expects.
- `INCAR` — Use `references/vasp/INCAR_go` as a reference. See the `vasp-references` skill for more details on common INCAR parameters.
- `KPOINTS` — Use `references/vasp/KPOINTS_go` as a reference.
- `POTCAR` — See the `vasp-references` skill for POTCAR generation rules.

## Analyzing outputs

- `references/vasp/go_analysis.py` contains several composable functions for typical GO output analysis. These are intended as references only — use them if helpful, modify them, or write your own logic as needed. Note that `OUTCAR` files can be very long; reading the entire file may cause context overflow or degraded performance. Use the reference functions or extract relevant sections (e.g. last X line tails) as needed. Exercise your judgement intelligently.
- Convergence corresponds to `|EDIFFG|`, `EDIFF`, and the relevant `OUTCAR` markers such as `reached required accuracy`.
- The `CONTCAR` file contains the converged geometry.
