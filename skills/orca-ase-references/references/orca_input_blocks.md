# ORCA Input Block Examples

Use these as starting points when constructing ORCA calculators through ASE.
Keep the final IS, TS, and FS calculations on the same level of theory.

## Calculator simple input

Examples:

```text
wB97X 6-31G(d) TightSCF EnGrad
```

```text
B3LYP D3BJ def2-TZVP TightSCF Grid5
```

```text
PBE0 D3BJ def2-SVP TightSCF
```

Use the level of theory requested by the operator when one is provided. Do not
mix method, basis, dispersion, or solvent settings across final barrier points.
Include `EnGrad` for any ASE geometry optimization, NEB, dimer, or force
analysis driver that will call `atoms.get_forces()`.

## Parallel block

Build this from `ATLAS_ORCA_NPROCS` inside Python rather than hardcoding it:

```text
%pal nprocs 8 end
```

In `run_calculation.py`, prefer:

```python
from orca_ase_driver_utils import pal_block

orcablocks = pal_block()
```

For NEB drivers, do not give every image the full `ATLAS_ORCA_NPROCS` value.
Treat `ATLAS_ORCA_NPROCS` as the total NEB job budget, require an explicit
active image count, and pass a per-image value to the calculator:

```python
total_nprocs = orca_nprocs()
if total_nprocs < n_active_images:
    raise ValueError("requested fewer ORCA processes than active NEB images")
if total_nprocs % n_active_images != 0:
    raise ValueError("requested ORCA processes do not divide evenly across active NEB images")
nprocs_per_image = total_nprocs // n_active_images
orcablocks = pal_block(nprocs_per_image)
```

## SCF block

Useful when the default SCF settings fail:

```text
%scf
  MaxIter 300
end
```

Avoid stacking many SCF interventions at once. If an SCF fix is needed, record
the specific failure evidence and the single change being tried.

## Memory block

ORCA memory is specified per process. Keep this consistent with the scheduler
allocation and the process count.

```text
%maxcore 3000
```

Do not guess aggressive memory values. If memory failures appear in the ORCA
log, use the scheduler allocation, process count, and ORCA error text to choose
a smaller `%pal nprocs` or a suitable `%maxcore`.
