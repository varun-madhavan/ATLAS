---
name: xtb-references
description: Set up or debug xTB molecular energy/force calculations and ASE drivers for inexpensive geometry optimization and reaction-path searches.
---

Select `calculation_backend: xtb` for `run_calculation.py` and its inputs. Host settings supply threads and `ATLAS_XTB_METHOD`. Use [the calculator helpers](references/xtb_driver_utils.py) for explicit total charge/multiplicity and the xTB ASE interface. The interface reads total charge and unpaired electrons from ASE's initial charge/magnetic-moment arrays; arbitrary `charge=` or `mult=` calculator keywords do not establish these inputs.

A typical driver reads a geometry, calls `set_electronic_state(atoms, charge, multiplicity)`, attaches a fresh `xtb_calculator()`, and uses ASE optimizers or the growing-string/NEB/dimer/Sella references. Arrays used to specify totals are not predicted atomic charges. Multiplicity minus one specifies an unpaired-electron count; more complicated spin states need explicit scientific treatment.

ASE returns eV and eV/Angstrom. Keep calculator instances independent for different images, and avoid concurrent image workers each consuming the whole thread allocation. xTB provides an inexpensive search surface, which may differ qualitatively from DFT. Diagnose failures and decide whether to improve the xTB search or move to DFT based on evidence and the remaining overall budget; neither escalation nor cheap-method exhaustion is mandatory. Final validation follows the task's requested theory and calculator.

[Official xTB ASE interface](https://xtb-python.readthedocs.io/en/latest/ase-calculator.html).
