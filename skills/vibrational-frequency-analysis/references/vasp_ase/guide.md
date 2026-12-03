# VASP/ASE vibrational analysis

Use an agent-authored Python entrypoint built on ASE `Vibrations` and the
`vasp-ase-references` calculator factory. Match the accepted candidate's
calculator settings and constraints. For a frozen-slab surface calculation,
displace the adsorbate and every participating surface atom while keeping the
remaining slab fixed; document the active indices. The numerical Hessian uses
many sequential force calls, so preserve ASE's displacement cache for restart.

Do not replace `Vibrations` with your own displacement loop. The library
handles the ±x/±y/±z stencil for every active atom, mass weighting, and
caching. Missing an axis produces an incomplete Hessian. If you need the Hessian itself, take it from
`vib.get_vibrations().get_hessian_2d()`.

Mind which object you ask for a mode vector. `Vibrations.get_mode(i)` returns
one `(natoms, 3)` array; the `VibrationsData` object returned by
`get_vibrations()` has only the plural `get_modes()`, so `data.get_mode(i)`
raises `AttributeError`. Save the accepted mode
to disk in the VFA attempt, because the connectivity step needs that exact
eigenvector and re-deriving it invites a mismatch.

After `vib.run()`, call `check_spectrum` from
`../common/vfa_spectrum_checks.py` with the frequencies, the 2D Hessian, and
the number of active atoms, and write its report into `vfa_summary.json`. Do
not interpret a spectrum whose report has `passed: false`; treat that as a
driver or active-set error and fix it. Then use `assess_magnitude` to confirm
the significant imaginary frequency is in the expected range for the event.

Choose the displacement size, stencil, and significant-imaginary threshold from
the calculator accuracy and system. MLIP frequencies are meaningful only when
the selected potential is energy-conserving and sufficiently smooth for
derivatives; inspect displacement sensitivity (rerun with a second `delta`)
rather than assuming any MLIP Hessian is reliable.

Write complex frequencies/energies, active indices, settings, the significant
mode vector, the structural-check report, and a structured first-order-saddle
assessment. The compact `frequency_template.py` is editable reference code.
