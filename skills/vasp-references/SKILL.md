---
name: vasp-references
description: VASP references, best practices, recommended parameter defaults, and common pitfalls. Use when writing, reviewing, debugging, or analyzing VASP input/output files to make sure you follow these best practices and don't make avoidable / silly mistakes.

metadata:
  short-description: Guidelines, best-practices, and references for using VASP and ASE.
---

# VASP + ASE references - guidelines, best-practices, and common pitfalls

This skill is calculator-specific. Use it when the VASP backend is being used (typically for heterogeneous / surface catalysis reactions). The ASE examples here are for reading, writing, inspecting, and manipulating VASP geometries and outputs; they are not instructions for running the `orca_ase` backend.

## 1. Understanding POSCAR / CONTCAR files

This section covers the VASP geometry file format and how to work with it programmatically using ASE. Refer here whenever you need to read, write, parse, or validate POSCAR/CONTCAR files.

### 1.1. File format (VASP 5/6)

POSCAR/CONTCAR files are structured line-by-line:

1. **Comment / System Name (Line 1)**: Free-text description.
2. **Lattice Scaling Factor (Line 2)**: A float scaling all cell vectors and coordinates. Positive = linear multiplier (usually `1.0`); negative = target unit cell volume.
3. **Lattice Vectors (Lines 3–5)**: Three lines of three floats defining cell vectors $\vec{a}$, $\vec{b}$, $\vec{c}$.
4. **Chemical Species (Line 6)**: Element symbols in species order (e.g., `Fe O H`).
5. **Species Counts (Line 7)**: Integer count of each element, same order as Line 6 (e.g., `4 2 1`).
6. **Selective Dynamics Flag (Line 8 — Optional)**: If present, contains `Selective` or `selective`. Indicates that coordinate lines include boolean constraint flags. If absent, this line is skipped.
7. **Coordinate System (Line 8 or 9)**: `Direct` / `D` for fractional coordinates; `Cartesian` / `C` for Cartesian (Å).
8. **Atom Positions (Lines 9+ or 10+)**: One line per atom with three coordinate floats. If Selective Dynamics is active, three boolean flags follow (`T`/`F` for allowed motion along each axis).

### 1.2. Reading and writing with ASE

```python
from ase.io import read, write

# Read — ASE infers VASP format from standard filenames; pass format="vasp" for others
atoms = read("POSCAR", format="vasp")

symbols   = atoms.get_chemical_symbols()   # ['Fe', 'Fe', 'O', 'H']
positions = atoms.get_positions()           # Cartesian coordinates (Å)
scaled    = atoms.get_scaled_positions()    # Fractional (Direct) coordinates
cell      = atoms.get_cell()               # 3×3 cell matrix

# Write — always use vasp5=True to include the element symbol header on Line 6
write("CONTCAR", atoms, format="vasp", vasp5=True, direct=True)
```

### 1.3. Selective dynamics constraints

```python
from ase.constraints import FixAtoms, FixCartesian

for constraint in atoms.constraints:
    if isinstance(constraint, FixAtoms):
        print("Fully fixed atom indices:", constraint.index)
    elif isinstance(constraint, FixCartesian):
        print("Partially fixed atom:", constraint.index, "Mask:", constraint.mask)
```

### 1.4. Periodic boundary conditions — always use MIC

Never compute raw Euclidean distances in a periodic system without wrapping with the Minimum Image Convention.

```python
# Distance between atom indices i and j, MIC-aware
dist = atoms.get_distance(i, j, mic=True)

# All pairwise distances
all_distances = atoms.get_all_distances(mic=True)
```

---

## 2. Common INCAR tags, POTCAR, KPOINTS

- See `skills/vasp-references/references/INCAR_common_tags.md` for details on how to set chemistry specific INCAR parameters like LMAXMIX, DIPOL, common electronic structure defaults, POTCAR notes that apply to all calculation types, etc. Always go through this file to make sure you're setting key parameters.

- POTCAR: Start from the element order in the `POSCAR` species block, then resolve POTCAR directory labels with ASE's VASP `recommended` setup policy before concatenating pseudopotentials. Do not assume the element symbol is the POTCAR directory name. For example, `C Ga O Pt` should resolve to `C Ga_d O Pt` under the recommended policy. The `$ATLAS_PSEUDOPOTENTIAL_LIBRARY` environment variable points to a path with the pseudopotentials that you can access.

- Use `skills/vasp-references/references/vasp_utils.py::write_potcar_for_step(...)` for POTCAR generation. Pass `elements=[...]` only when a POSCAR-derived element order is unavailable; otherwise let the helper read POSCAR and resolve labels through ASE. Use `setup_policy="minimal"` only when the user explicitly asks for plain/minimal ASE setups.

- KPOINTS (surfaces): If the user doesn't provide any specific guidance, derive the mesh from the slab cell with `skills/vasp-references/references/vasp_utils.py::calculate_surface_k_points(atoms)`. Use the same mesh across GO / NEB / dimer / VFA steps for a given system so energies stay comparable. However, if the user specifically requests some KPOINTS, use those instead of this function.
