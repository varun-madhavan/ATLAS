# VASP transition-state connectivity

Use native VASP IRC (`IBRION=40`), not VTST, to follow a VFA-confirmed saddle.
VTST remains applicable to the existing NEB and `ICHAIN=2` dimer stages.

Official references:

- <https://vasp.at/wiki/index.php/IRC_calculations>
- <https://vasp.at/wiki/How_to_handle_imaginary_phonon_modes>
- <https://vasp.at/wiki/Practical_considerations_for_transition_state_finding_calculations>

## Preconditions

Start from a very well-relaxed saddle. Do not start native IRC when the maximum
force exceeds 0.025 eV/Å; target 0.005–0.01 eV/Å, with 0.005 eV/Å the
documented conservative target. Use the unstable eigenvector from the VFA that
validated this exact geometry, not an older NEB tangent or dimer seed.

Use the same active degrees of freedom as the VFA. Include reactive surface
atoms when they participate in the mode. Preserve fixed-cell and
Selective-Dynamics constraints.

## POSCAR mode block

Append the unstable eigenvector after the ordinary POSCAR coordinate block:

1. Remove any existing velocity or predictor-corrector block.
2. Add one blank line after the last atomic coordinate.
3. Add exactly one Cartesian `dx dy dz` row per atom.
4. Set every constrained component to zero and normalize the remaining vector.
5. Reject NaN, infinite, empty, or incorrectly sized vectors.

`references/vasp/connectivity_analysis.py` parses the actual VASP 6.x
`X Y Z dx dy dz` eigenvector format and writes a clean IRC POSCAR. The sign of
the vector is arbitrary; use the same POSCAR for both directions and change
only `IRC_DIRECTION`.

## INCAR

Refer to `references/vasp/INCAR_irc`, replacing the electronic-structure
placeholders with the final TS settings. Submit two independent jobs in one
batch with `calculation_type="irc"` and `IRC_DIRECTION=-1` / `+1`.

Keep the exchange-correlation treatment, ENCUT, KPOINTS, smearing, spin, charge,
dispersion, dipole correction, and other PES-defining settings identical to
the final TS and endpoint calculations. IRC is fixed-cell only (`ISIF=2`).

## Analyze and relax the branches

Require `IRC (A):` records in each OUTCAR. Their absence normally means VASP
did not read the mode block. Parse both profiles with
`parse_irc_profile()` and write a compact structured summary instead of reading
the full OUTCAR repeatedly.

Do not assume `CONTCAR` is the minimum: `IRC_STOP` deliberately continues
through several increasing-energy steps. Select the lowest-energy recorded
frame from XDATCAR, then run a normal endpoint GO from that frame with the
production endpoint constraints. Classify only those relaxed structures.

If a branch is walltime-limited but has a smooth decreasing profile, continue
it when a scientifically valid restart can preserve the IRC state. Otherwise
restart that branch from the original saddle with a justified speed
adjustment; do not relabel an incomplete path as verified.

Step size per ionic step is `IRC_VNORM0 × dt`, with `dt` adapted between
`IRC_MINSTEP` and `IRC_MAXSTEP` to hold the trajectory within `IRC_DELTA0` of
the true path. Before adjusting, establish which limit binds: compare the
median `coordinate_A` increment from `parse_irc_profile()` against
`IRC_VNORM0 × IRC_MAXSTEP`. Near that ceiling, `dt` is saturated and raising
`IRC_VNORM0` alone shortens the path roughly proportionally. Well below it,
`IRC_DELTA0` is throttling `dt` and must be raised together with `IRC_VNORM0`;
moving the velocity alone returns much less than proportionally. Treat that
coupled pair as a single adjustment. Coarsen only as far as the budget
requires — apart from the terminal `IRC_STOP` window the profile should still
descend near-monotonically, and the frames should stay chemically reasonable.
