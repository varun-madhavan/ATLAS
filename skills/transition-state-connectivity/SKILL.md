---
name: transition-state-connectivity
description: Decide whether an existing converged NEB already establishes a VFA-confirmed saddle's adjacent minima or whether a dimer/local saddle requires bidirectional IRC, then verify that the elementary connections form the requested IS-to-FS reaction. Use after VFA, for dimer-refined candidates, unconverged or ambiguous NEB paths, suspected intermediates, or before returning final_success.
---

# Transition-State Connectivity

VFA establishes that a geometry is a first-order saddle. This skill establishes
the separate fact that the saddle connects the claimed adjacent minima. For a
multistep reaction, also verify that the set of elementary connections forms a
complete chain from the requested initial state (IS) to final state (FS).

An explicit task requirement for IRC takes precedence over the default permission to reuse converged NEB connectivity evidence below.

## Backend-specific details

Read the guide for the configured backend before preparing calculations:

- `vasp` → `references/vasp/guide.md`
- `orca_ase` → `references/orca_ase/guide.md`
- `gaussian` → `references/gaussian/guide.md`
- `vasp_ase` → first read `vasp-ase-references`, then `references/vasp_ase/guide.md`

Use `references/common/connectivity_classification.py` for deterministic
structure-comparison diagnostics and reaction-chain checks. Inspect strict
classifier mismatches using the chemistry, structures, surface context, and
calculation evidence. When the task accepts chemically equivalent endpoints,
ATLAS judges that equivalence; site labels and RMSD are supporting diagnostics,
not automatic acceptance gates. Record the actual minima, energies, and rationale.

## Endpoint identity and the reported connection

State which actual minima the evidence connects and whether they match the
supplied coordinates or fulfill an allowed chemical-equivalence claim. Use
bond topology, adsorption context, geometries, and target-theory evidence to
judge equivalence; a graph match alone is not an automatic acceptance rule.
When the task accepts a site or orientation variant, record the actual
structures, energies, rationale, and any exact-geometry mismatch. Do not add
site-return calculations solely to reproduce coordinates the task does not
require.

Physically distinct internal states remain distinct records. A necessary
conformational or diffusion step can matter without changing bond topology.
Endpoint equivalence does not establish an uncomputed connection between two
internal pathway segments. Validate the route actually reported and distinguish
its complete-path barrier from the main chemical-step barrier.

## Preconditions for IRC

Before following a saddle downhill, require:

1. A locally force-converged saddle geometry at the target level of theory.
2. A VFA at that geometry with exactly one significant imaginary mode aligned
   with the claimed chemical step.
3. The eigenvector of that same VFA mode.
4. Relaxed reference minima for the states the saddle is claimed to connect.
5. Consistent electronic-structure settings and compatible atomic ordering.

Use the same active degrees of freedom for the VFA mode and IRC. For surface
systems, include directly participating surface atoms in the VFA active set; do
not blindly restrict the mode to the adsorbate if a surface atom participates
in bond breaking or formation. After IRC, relax each recovered minimum with the
production endpoint constraints before classifying it.

## Select the connectivity evidence

Use the cheapest evidence that directly validates the final saddle:

1. **Converged NEB/CI-NEB.** A force-converged, physically continuous band with
   independently relaxed endpoints at the required final theory establishes connectivity when the
   VFA-confirmed saddle is the saddle on that same band. Record the endpoint
   geometries and raw band/profile artifacts as connectivity evidence. Do not
   run IRC solely to rediscover endpoints already established by this band.
   For ASE `DyNEB`, use the optimizer's convergence boolean as the numerical
   result and assess chemical shape with `band_fidelity.py`; do not reject the
   band solely because its raw whole-band residual remains high or because it
   has lower-energy extrema outside a passing transition region.
   `neb_analysis.json`, when present, is a derived cache rather than the primary
   proof.
2. **Bidirectional IRC.** Require this for a dimer/local saddle, or when
   NEB evidence is missing, unconverged, discontinuous, or chemically
   ambiguous. The public Sella IRC API chooses its own lowest mass-weighted
   Hessian eigenvector; it does not accept the VFA eigenvector as its direction.
   Reuse one Sella `IRC` object for forward and reverse so both branches use
   opposite signs of the same stored direction, then compare the initial path
   displacement with the VFA mode and record the result.
3. **Mode-following relaxations.** Treat signed displacement plus ordinary
   relaxation as a diagnostic fallback, not as IRC. Do not use it as the sole
   paper-grade connectivity proof when an IRC implementation is available.

If dimer only tightens a climbing image from a valid converged band, the band
may still provide connectivity when the accepted saddle is demonstrably the
same stationary point: preserve direct provenance from the climbing image,
confirm no chemical/topological change during refinement, and confirm that the
VFA mode remains consistent with the band tangent. Document that comparison.
If the dimer moves to a different saddle or the correspondence is uncertain,
require bidirectional IRC.

For a final DFT result, an MLIP band cannot establish DFT connectivity, even
when DFT refinement preserves the apparent chemical event. Use a DFT band
containing the accepted saddle or native bidirectional DFT IRC and relaxed
branch minima. Keep exploration evidence and final-theory evidence explicit.

An unconverged NEB does not prevent success after a dimer converges. In that
case, local saddle convergence + VFA + native IRC replaces NEB convergence as
the evidence chain for a native-IRC backend. For `vasp_ase`, bidirectional
Sella IRC provides the corresponding ASE-calculator route.

## Classify IRC branches

For both IRC branches:

1. Set Sella `keep_going=False`; if its inner loop fails, the affected path is
   not trustworthy. A normal step-limit return may still provide a path frame
   for endpoint relaxation, but it remains partial rather than verified IRC
   evidence.
2. Select the lowest-energy finite-energy path frame rather than assuming the
   final in-memory or written geometry is the minimum. Record the trajectory,
   frame index, and stored energy.
3. Fully relax that frame using a fresh calculator and the endpoint theory and
   constraints.
4. Compare it with every known minimum using:
   - reactive-fragment bond topology;
   - adsorbate–surface coordination and adsorption-site identity;
   - periodic, atom-mapped displacement/RMSD as corroboration;
   - chemical inspection of ambiguous or symmetry-equivalent matches.
5. Write `connectivity_summary.json` with the method, saddle, mode provenance,
   branch minima, match diagnostics, and supporting paths.

Use these outcomes:

- `verified_expected_connection`: the two distinct branches reach the two
  claimed adjacent minima.
- `verified_site_variant_connection`: both branches are identified; at least
  one is a chemically equivalent site or orientation variant accepted under
  the task. Record the actual minimum and the evidence for equivalence.
- `verified_unexpected_connection`: both branches are identified but at least
  one is not a claimed adjacent minimum. Preserve the validated edge as evidence.
  Assess whether it belongs to a useful mechanism or whether revising the path,
  seed, or mode would better address the intended transformation. An unexpected
  valid saddle does not itself require searches to attach it to the endpoints.
- `same_basin`: both branches reach the same minimum. Recheck the VFA mode,
  saddle convergence, and mode input.
- `inconclusive`: a branch failed, did not reach a minimum, or matches multiple
  states. Retry one scientifically targeted intervention, then replan or
  escalate if no autonomous choice remains.

Mode sign is arbitrary: never assume the positive branch is the product.

## Verify the whole reaction

Treat every verified saddle as an edge between two minima. `final_success`
requires a connected chain satisfying the task's endpoint and final-theory
requirements. A valid intermediate-to-FS saddle is useful evidence but does
not complete a route with an unsupported IS-to-intermediate connection. An
unexpected saddle or stable NEB basin need not be incorporated into the chosen
mechanism; preserve it while judging whether another route is more useful.

When chemically equivalent endpoints fulfill the task, do not append diffusion
or rearrangement solely to reproduce the supplied adsorption site or coordinates.
Preserve physically distinct minima as distinct records. Endpoint equivalence
does not supply an uncomputed internal connection between pathway segments.

For every edge included in `final_success`, record the saddle path, connectivity
method, both minimum IDs and geometry paths, and supporting artifacts. Use the
recommended per-saddle `connectivity` fields from the `report-final-success`
skill, adding method-specific fields when useful. The primary TS geometry must
refer to the same saddle reported in `details`.

## Respond without unnecessary escalation

When a valid converged band establishes connectivity, record it and continue
without IRC. Otherwise, when the next scientific action is clear and compute is
available, prepare and submit the IRC branches or their downstream endpoint
relaxations. Do not escalate merely because NEB failed, because an intermediate
was found, or because connectivity still needs to be calculated.

Escalate only when a genuine operator choice is required or one targeted retry
has left the connectivity inconclusive. Never return `final_success` with
missing or inconclusive connectivity. Once the scientific criteria are met,
preserve the validated route. Use the task objective, evidence for alternatives,
and remaining allowance to judge whether further exploration is justified.
Read `report-final-success` when preparing the terminal action.
