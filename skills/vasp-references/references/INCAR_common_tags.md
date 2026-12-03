# Common INCAR parameters

Some parameters are reaction chemistry dependent, and are shared across several VASP calculations. This document outlines the best practices and guidance for these specific parameters. Refer to the per-step INCAR templates (e.g. `INCAR_go`) for the default values and recommended settings for calculation specific parameters. For all other common tags like GGA, ALGO, etc. use the recommended defaults mentioned in the respective per-calculation type INCAR reference files. Remember that these are all intended to be reasonable defaults, but you can override them as required if the user requests it.


## LMAXMIX — angular momentum for charge density mixing

Set the LMAXMIX based on the heaviest element in the system. You can just inspect the geometries or use ASE's `atoms.get_chemical_symbols()` to extract the species and determine the heaviest element.

| Element type | LMAXMIX |
|---|---|
| s/p-block only | 2 |
| d-block present | 4 |
| f-block present | 6 |


## DIPOL — dipole correction center

For a slab calculation with `LDIPOL = .TRUE.`, set `DIPOL` to the slab's center of mass in fractional coordinates. Use the geometry for the current attempt.

Copy [incar_utils.py](incar_utils.py) and the run's `workspace/state/chemistry_analysis.json` into the directory that contains the `POSCAR`. Run the following there. The adsorbate indices are zero-based and must match the atom order in this `POSCAR`.

```python
import json
from pathlib import Path

from ase.io import read
from incar_utils import compute_dipol, format_dipol

atoms = read("POSCAR", format="vasp")

analysis = json.loads(Path("chemistry_analysis.json").read_text())
adsorbate_indices = set(analysis["adsorbate_indices"])
slab_indices = [i for i in range(len(atoms)) if i not in adsorbate_indices]
dipol = compute_dipol(atoms, slab_indices=slab_indices)
print(format_dipol(dipol))
```

If you do not yet know the indices and the adsorbate is a small fraction of the slab mass, `compute_dipol(atoms)` uses the whole structure as an approximation.
