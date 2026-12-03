---
name: OptTS-ORCA
description: Refine a near-saddle molecular geometry with ORCA OptTS and inspect its final vibrational spectrum.
---

# Saddle refinement with ORCA

Use this method with the `orca_ase` backend when a supplied TS guess or a climbing image already lies near the saddle. OptTS follows a mode of the Hessian. A geometry that lies in a minimum's basin can return to that minimum.

1. Inspect the seed geometry and the bonds that form or break. For a seed from a band, inspect the images on either side of the peak.
2. Copy `references/orca_ase/ts_opt_template.py` into the attempt as `run_calculation.py`. Supply `ts_seed.xyz`. Set the method, basis, charge and multiplicity to match the endpoint calculations. Set the frequency cutoff for the task.
3. Submit the attempt with the ORCA backend. The template runs `OptTS Freq` with an initial analytic Hessian and periodic Hessian updates. For a distorted seed with SCF convergence trouble, the template has a `USE_SLOWCONV` option. If the optimizer follows a soft mode to a minimum, inspect the mode before trying a targeted `TS_Mode` internal coordinate.
4. Read `orca_ts/orca.out`, `optimized_ts.xyz` and `optts_summary.json`. Check that ORCA terminated normally and that the final frequency block follows geometry convergence. A full spectrum contains 3N frequencies for N atoms, including translation and rotation. Earlier blocks describe the starting geometry or intermediate Hessians.
5. Check the number of significant imaginary modes and inspect the motion along the imaginary mode. Use `transition-state-connectivity` to establish which two minima the saddle joins. For an isolated local refinement, follow the IRC in both directions unless a converged band at the same level of theory already establishes the connection.

ORCA writes the final electronic energy in hartree. The template also writes `final_energy_eV` for comparison with ASE endpoint energies. To include barrier estimates, supply the endpoint energies in eV in `seed_context.json`.

`references/orca_ase/ts_opt_examples.py` contains helpers for mode analysis and for relaxing structures displaced along the imaginary mode. Copy `orca_ase_driver_utils.py` from `orca-ase-references/references/` alongside the helpers when using them in an attempt. Use displaced relaxations to diagnose the mode and check the basins. Apply the connectivity evidence required by the task before reporting a result.
