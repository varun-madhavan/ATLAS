# Gaussian molecular validation

Use Gaussian native Freq at the exact optimized candidate geometry and final theory. Inspect the full spectrum and reaction-mode displacement vectors using the task significance threshold; review borderline modes and meaningful additional instabilities. Obtain suitable native frequency thermochemistry for the optimized minima needed in a Gibbs profile too, reusing results for the same conformer/settings and avoiding frequencies on every image.

Load `gaussian-references` and read `references/guide.md` from its loaded directory for native frequency/thermochemistry, checkpoint provenance, both IRC directions, branch continuation and reference-state conventions. Copy/adapt its `gaussian_driver_utils.py` helpers. Preserve raw logs, modes, checkpoints, branch geometries and final minima as evidence. These are agent-side diagnostics, not an external acceptance gate.
