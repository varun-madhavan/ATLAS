# VASP NEB — backend-specific input setup

While running NEB calculations with VASP, we need to prepare the inputs in a very specific directory structure for the calculation to succeed. Follow the general guidance on directory hierarchy and naming conventions, but make sure that the inside of each NEB directory looks like this (reference assuming 6 intermediate images, which means 8 images in total including the initial and final states):

```
[appropriately-named-and-placed-NEB-run-directory]/
  INCAR
  KPOINTS
  POTCAR
  00/POSCAR    # converged CONTCAR from initial state GO, must be renamed to POSCAR
  01/POSCAR
  ...
  06/POSCAR
  07/POSCAR    # converged CONTCAR from final state GO, must be renamed to POSCAR
```

a. Endpoints (`00/` and `07/` for six intermediate images) must contain the GO-converged `CONTCAR` renamed as `POSCAR`, not the original input geometries. Use these relaxed structures as the endpoints for the NEB interpolation as well, not the original unrelaxed geometries.

b. Use `references/vasp/KPOINTS_neb` for reference KPOINTS. A KPOINTS of 2x2x1 is a reasonable default, but the user may request different values based on the target use-case and chemistry.

c. Refer to the `skills/vasp-references` skill and attached references for guidance on writing `POTCAR` files. Note -- the provided utility is only intended to be a reference, modify it if and when required.

## Two-phase setup

For the recommended two-phase strategy (coarse NEB then refined CI-NEB), use `references/vasp/INCAR_neb_coarse` and `references/vasp/INCAR_neb_refined` as reference templates for what an INCAR file should look like, but remember that any user requests / recommendations must override the defaults.
