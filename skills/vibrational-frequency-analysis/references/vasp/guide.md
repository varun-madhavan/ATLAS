# VASP VFA — backend-specific details

## Input files

- `POSCAR` — The candidate TS geometry, typically the `CONTCAR` from an NEB / CI-NEB or dimer calculation (or whatever method is being used to generate a candidate TS guess).
- `INCAR` — Use `references/vasp/INCAR_vfa` as a reference. As always, ENCUT and KPOINTS must exactly match the GO and final TS search steps. See the `vasp-references` skill for more details on common INCAR parameters.
- `KPOINTS` — Use `references/vasp/KPOINTS_vfa` as a reference.
- `POTCAR` — See the `vasp-references` skill for POTCAR generation rules.

This is the usual surface case: the frozen slab is what keeps translational/rotational contamination out of the spectrum, which is why only the adsorbate atoms are displaced.

## Analyzing outputs

- Parse the frequency spectrum from the `OUTCAR` file. Look for lines containing `f/i` (imaginary) and `f` (real) frequencies. `references/vasp/vfa_analysis.py` contains composable functions you can use for analyzing VFA outputs if required. These are intended as references only — use them if helpful, modify them, or write your own logic as needed.
- Use ~10 meV (~80 cm⁻¹) as a reasonable default cutoff separating a true imaginary mode from noise; see the skill body for how to interpret and when to deviate from this value.

## Debugging

- To tighten the VFA convergence criteria, consider a lower `EDIFF` or a smaller `POTIM`. It can also help to tighten the convergence settings of the NEB or dimer calculation that generated the candidate TS.
