# Molecular electronic and Gibbs profiles

When the task requests both quantities, keep `energy_eV` and `barriers.forward_eV` / `reverse_eV` as electronic energies/barriers. Add explicitly named `gibbs_energy_eV`, `gibbs_forward_eV`, `gibbs_reverse_eV`, `temperature_K`, `pressure_atm` and the thermochemistry method. Preserve the native Hartree values/log paths or state the conversion used. State which reference conformer or separated-fragment sum each quantity uses.

Record native frequency evidence for every stationary point used in the Gibbs profile, including optimized endpoint/intermediate minima. Use the same conformer for its energy and thermal correction. A separated reference can contain several individually optimized molecules with appropriate electronic states; retain their constituent energies/corrections. A bound encounter complex remains a separate state.

For each saddle, report its adjacent minima, electronic/Gibbs local forward and reverse barriers, and its energy relative to the original reactant reference. For multistep paths, retain the complete profile and intermediate well depths. Do not label the largest local barrier a complete kinetic model.

Use the ordinary `states` and `transition_states` arrays. If reporting several validated pathways, add a `pathways` array referring to those same IDs, for example:

```json
{
  "pathways": [
    {"id": "path_1", "state_sequence": ["IS", "TS1", "FS"], "transition_state_ids": ["TS1"], "validated": true},
    {"id": "path_2", "state_sequence": ["IS", "TS2", "I1", "TS3", "FS"], "transition_state_ids": ["TS2", "TS3"], "validated": true}
  ]
}
```

Only describe a pathway as validated when all of its saddles and the full endpoint connection satisfy the task criteria. A single-TS connection and a multistep connection can both exist for one original reaction. Distinguish them without counting the original input multiple times. Preserve actual conformer geometries and any meaningful conformational connection between segments.

Prefer lower credible Gibbs barriers among the alternatives actually found using consistent references, considering the whole profile. When comparable, prefer the simpler pathway. State uncertainties and avoid claiming exhaustive or globally optimal search.
