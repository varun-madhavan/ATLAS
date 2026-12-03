---
name: growing-string
description: Prepare and assess double-ended growing-string molecular reaction-path searches with ASE calculators and pyGSM, including xTB or Gaussian energy/force surfaces.
---

Use consistently ordered, chemically appropriate endpoints, relaxed on the search surface as needed. Remove overall molecular translation/rotation while preserving intended atom correspondence. Inspect fragments, contacts and bond changes rather than trusting a string profile alone.

Copy/adapt [the ASE integration](references/ase_growing_string.py) into the submitted attempt directory alongside the driver and any calculator helpers it imports. It uses TRIC coordinates, the union of endpoint primitives and a nine-node starting string. These are adjustable starting choices. Supply `calculator_factory(node_id)` returning a fresh calculator for each image, with unique output labels and explicit electronic state. The helper propagates charge/spin to newly constructed ASE atoms; upstream ASELoT alone does not. Use `xtb-references` or `gaussian-references` for calculator setup. The provided serial image loop leaves threading to the calculator inside the host allocation.

After `gsm = build_growing_string(...)`, run `gsm.go_gsm(max_iters=100, opt_steps=3, rtype=2)` as a starting example with climbing and saddle optimization, then `write_string_evidence(gsm)`. Inspect raw optimizer logs, node forces, geometry continuity and candidate quality. The exported candidate is not automatically a converged or validated TS. Refine and validate at the requested final theory with the frequency/connectivity skills.

If the path is poor, consider endpoint conformations, fragment orientation, mapping, internal-coordinate quality or another search surface/method. An apparent intermediate needs investigation; do not automatically split a rough string into many minor steps. Preserve genuine intermediates and construct the complete connection when several elementary saddles are necessary.
