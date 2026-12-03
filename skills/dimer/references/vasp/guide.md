# VASP/VTST dimer — backend-specific setup

A dimer run uses the VTST-patched VASP file-based setup below, selected with
`ICHAIN=2` and `IBRION=3`. See the skill body for the backend-agnostic
principles (seed quality / force threshold, and choosing the initial mode
direction).

## Starting geometry (POSCAR)

Set `POSCAR` to the final geometry of the CI-NEB climbing image, extracted from
`images/0N/CONTCAR` where N is the climbing image index.

## MODECAR

MODECAR defines the initial dimer axis. It has the same format as POSCAR velocities: one line per atom with three Cartesian displacement components, and the full displacement vector must be normalized to unit length. Compute it from the displacement between the climbing image's two neighboring images in the final NEB ionic step:

```
mode = (R_{N+1} - R_{N-1}) / |R_{N+1} - R_{N-1}|
```

where R_N is the climbing image and R_{N±1} are its neighbors. This is straightforward with ASE: read the two neighbor POSCAR files with `ase.io.read`, subtract the position arrays, apply minimum-image convention for periodic systems, and normalize.

## INCAR, KPOINTS, POTCAR

Use `references/vasp/INCAR_dimer` as a reference template for the INCAR. For KPOINTS, use the same grid as the refined NEB and GO calculations (`references/vasp/KPOINTS_dimer` as a reference). For POTCAR, follow the same procedure as for NEB; refer to the `vasp-references` skill for guidance on constructing POTCAR files.

Set the VTST controls `DdR`, `DRotMax`, `DFNMin`, and `DFNMax` explicitly in
INCAR. Use `IOPT=2` as the default optimizer; benchmark another VTST optimizer
only as a deliberate, documented experiment.

## Outputs and restarts

VTST writes the rotation history to `DIMCAR`, with one row per dimer
rotation/evaluation and the columns `Step Force Torque Energy Curvature Angle`.
Repeated `Step` values are rotations within the same translation.

VTST also writes `CENTCAR`, the current dimer-center geometry, and
`NEWMODECAR`, the current optimized mode. Use `CENTCAR` as the candidate saddle
geometry and for restarts or frequency analysis. `CONTCAR` can contain a
displaced dimer image. Restart by copying `CENTCAR` to `POSCAR` and
`NEWMODECAR` to `MODECAR`.

After launch, confirm that OUTCAR contains a VTST version line, `CHAIN: Read
ICHAIN 2`, and echoed `RotMax`, `dR`, `FNMax`, and `FNMin` values matching the
requested INCAR. Flag and fix any mismatches.

## Directory structure

A dimer run directory should look like this:

```
[appropriately-named-dimer-run-directory]/
  INCAR
  KPOINTS
  POTCAR
  POSCAR     # climbing image CONTCAR, renamed to POSCAR
  MODECAR    # normalized displacement vector for initial dimer axis
```

Expected VTST outputs include `DIMCAR`, `CENTCAR`, and `NEWMODECAR` in addition
to the usual VASP outputs.
