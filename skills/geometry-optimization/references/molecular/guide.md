# Molecular ASE calculations

Use native Gaussian minimum optimization (`native_optimize`) or an ASE optimizer with the selected calculator. Read optimization convergence and final forces/geometry. Preserve chemically equivalent conformers as distinct optimized geometries/energies; do not discard an endpoint merely because rigid alignment or its conformation changed.

Read `gaussian-references` or `xtb-references` for explicit charge/spin, units and host-sized resources. Load `gaussian-references` and copy/adapt `references/ase_search_methods.py` from its loaded skill directory for the calculator-neutral method functions. Copy required helpers into the submitted attempt directory alongside your driver. Create a fresh calculator for every image/evaluation stream, with unique Gaussian labels/checkpoints. Avoid nested parallel workers that each request the full allocation.

Use the task's target theory for the reported final structures and validation. Search convergence alone does not establish saddle order or intended connectivity; follow the frequency/connectivity skills and explicit task requirements. These examples do not prescribe which recovery method to choose.
