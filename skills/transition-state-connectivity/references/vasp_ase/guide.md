# VASP/ASE connectivity

A force-converged, physically continuous NEB/CI-NEB band with relaxed endpoints
is usually the strongest and cheapest connectivity evidence for its own
VFA-confirmed saddle. Do not run IRC just to duplicate that evidence.

When the accepted local/VFA saddle lacks a conclusive band—for example after a
local refinement from an unconverged band—Sella can trace both IRC directions
through the ASE calculator interface. Preserve the candidate's cell, PBC,
constraints, atom ordering, calculator settings, and active degrees of freedom.
Run both directions; direction labels do not imply reactant/product identity.
Keep bounded trajectories and visible logs because constrained surface IRC can
stall. Sella selects its own lowest mass-weighted Hessian eigenvector: use one
`IRC` object for both calls so reverse restores the same saddle and Hessian and
negates the stored direction. Compare the initial path displacement with the
VFA mode instead of claiming Sella consumed that mode directly.

Use `keep_going=False`; an inner-loop failure makes that path untrustworthy. A
clean step-limit return can still seed a diagnostic endpoint relaxation, but is
not a converged IRC. Save each direction separately, select its lowest-energy
finite-energy frame, and relax that frame with a fresh calculator under the
production endpoint constraints before classifying the minima. Copy and adapt
`references/common/connectivity_classification.py` alongside the authored
entrypoint, and record the selected trajectory/frame/energy plus any failure.

Use `sella_irc_template.py` only as an editable API reference. Choose IRC and
endpoint-relaxation settings from the case. If IRC fails after a targeted
attempt, signed imaginary-mode displacement followed by relaxation is useful
diagnostic evidence, but is weaker than an IRC and should be described as such.
