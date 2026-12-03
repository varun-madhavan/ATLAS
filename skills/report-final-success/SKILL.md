---
name: report-final-success
description: Prepare a complete, consistent, and machine-readable ATLAS final_success action without constraining scientific judgment. Use immediately before returning final_success for every ATLAS workflow, regardless of whether the transition state was found by NEB, dimer, IRC, or another method.
---

# Report Final Success

Use this skill only after the applicable scientific skills establish that the
run meets the success criteria. This skill standardizes how to report that
decision; it does not weaken, replace, or independently enforce those criteria.

## Prepare the action

1. Keep the required top-level fields concise and useful without opening other
   artifacts:
   - `transition_state_geometry_path`: primary reported saddle geometry.
   - `barrier_estimate`: human-readable headline barrier with its reference.
   - `ts_step_description`: chemistry and dominant atomic motion.
   - `validation_rationale`: why force convergence, saddle order, mode
     assignment, and required connectivity are sufficient.
   - `supporting_artifact_paths`: raw and derived evidence needed to audit the
     conclusion.
   - `caveats`: real limitations only.
2. Put reusable numerical and per-state/per-saddle data in `details`.
3. Prefer the `atlas.final_success.v1` convention below. It is recommended, not
   runtime-enforced: omit unavailable or inapplicable fields, never invent
   values, and add chemistry- or backend-specific fields whenever they improve
   the record.
4. Use the same list structure for one-step and multistep mechanisms. Give each
   state and saddle a stable ID, and reference those IDs instead of duplicating
   complete records.
5. Record the local saddle-search method separately from the method used to
   establish connectivity. For example, a dimer saddle can have
   `saddle_search.method: "dimer"` and
   `connectivity.method: "native_irc"`.
6. Do not duplicate large trajectories, logs, or arrays in `details`; record
   compact results and paths to the supporting artifacts.

For a multistep route, retain the complete stationary-point profile, its actual
endpoint energies, and each saddle's local forward/reverse barriers. Distinguish
the overall route barrier from the main chemical-step barrier. If chemically
equivalent reactant arrangements differ physically, label actual-state barriers
and compatible common-reference saddle heights separately. Preserve genuine
intermediates and significant alternatives; fewer reported saddles is not itself
a better scientific result. Final DFT claims must cite DFT validation evidence.

## Recommended `details` convention

```json
{
  "details_format": "atlas.final_success.v1",
  "reaction": {
    "description": "...",
    "state_sequence": ["IS", "TS1", "FS"],
    "primary_transition_state_id": "TS1",
    "rate_limiting_transition_state_id": "TS1",
    "reaction_energy_eV": 0.0,
    "largest_elementary_forward_barrier_eV": 0.0,
    "highest_ts_energy_relative_to_initial_eV": 0.0
  },
  "connectivity_claims": {
    "chemical": true,
    "strict": false,
    "strict_reason": "FS branch is a site variant of the supplied FS (H on the neighbouring hollow); see TS1.connectivity.caveats",
    "fidelity": {"single_step_criterion": true, "energy_criterion": true, "failure_class": "passes"}
  },
  "level_of_theory": {
    "backend": "vasp",
    "functional": "...",
    "energy_quantity": "energy(sigma->0)",
    "encut_eV": 0.0,
    "kpoint_mesh": [1, 1, 1],
    "pseudopotentials": "...",
    "dispersion": "...",
    "additional_settings": {}
  },
  "states": [
    {
      "id": "IS",
      "description": "...",
      "geometry_path": "workspace/simulations/...",
      "energy_eV": 0.0,
      "max_force_eV_A": 0.0
    },
    {
      "id": "FS",
      "description": "...",
      "geometry_path": "workspace/simulations/...",
      "energy_eV": 0.0,
      "max_force_eV_A": 0.0
    }
  ],
  "transition_states": [
    {
      "id": "TS1",
      "description": "...",
      "from_state_id": "IS",
      "to_state_id": "FS",
      "geometry_path": "workspace/simulations/...",
      "energy_eV": 0.0,
      "barriers": {
        "forward_eV": 0.0,
        "reverse_eV": 0.0
      },
      "saddle_search": {
        "method": "neb",
        "converged": true,
        "max_force_eV_A": 0.0,
        "force_threshold_eV_A": 0.0,
        "method_specific": {}
      },
      "vibrational_analysis": {
        "significant_imaginary_mode_count": 1,
        "imaginary_frequency_cm_inv": -300.0,
        "significance_cutoff_cm_inv": 80.0,
        "mode_assignment": "...",
        "active_atom_indices_0_based": [],
        "mode_alignment": {
          "reference": "...",
          "absolute_cosine": 0.0
        }
      },
      "connectivity": {
        "method": "converged_neb",
        "status": "verified",
        "artifact_paths": []
      },
      "artifact_paths": [],
      "caveats": [],
      "method_specific": {}
    }
  ],
  "additional_observations": {}
}
```

`connectivity_claims` can distinguish the validated chemical connection from
an exact-coordinate connection. The task determines which endpoint claim is
required; explain any accepted chemical equivalence and preserve the actual
minima and energies. Include a `band_fidelity.py` verdict when used, with its
scope and interpretation. Its benchmark labels do not replace task-specific
scientific judgment or validation of each connection in a multistep route.

All fields inside `details` are optional. Preserve canonical meanings when a
listed field is used, but extend any object with additional fields as needed.
Additive fields do not require a format-version change; incompatible meaning
changes do. Use unit-bearing suffixes such as `_eV`, `_eV_A`, `_eV_A2`, `_A`,
and `_cm_inv`.

For molecular tasks requesting thermochemistry or multiple pathways, see
[the molecular reporting reference](references/molecular_thermochemistry.md) for
explicit electronic/Gibbs fields, conformer/fragment references and pathway IDs.

## Final check

Before returning `final_success`, confirm that:

- every claim is supported by the action or an artifact path;
- the primary top-level geometry refers to one listed transition state when
  `transition_states` is present;
- barrier references and energy quantities are explicit;
- multistep `state_sequence`, saddle endpoints, and reported rate-limiting step
  are mutually consistent;
- unavailable recommended fields were omitted rather than guessed.
