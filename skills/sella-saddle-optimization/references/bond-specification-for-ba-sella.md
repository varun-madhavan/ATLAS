# Bond specification and collective-vector construction

In order to run the BA-Sella algorithm, the ATLAS agent must review the 
chemistry of the reaction to identify the following:

- immutable initial and final endpoints;
- a complete, reviewed atom mapping;
- one reviewed role for every atom; and
- the complete set of forming and breaking bonds for one elementary step

The BA-Sella driver will use these to deterministically construct the 
Cartesian collective direction.

The collective bond direction is distinct from `MODECAR`. `MODECAR` supplies
Sella's initial eigensolver seed, while the BA-Sella direction is reconstructed
from the reviewed bond specification as the geometry evolves.


## Establish the atom mapping

Copy the reaction endpoints into the attempt directory as
`bond_endpoint_initial.vasp` and `bond_endpoint_final.vasp`. Create a complete
initial-to-final atom permutation. For every initial atom
index `i`, `initial_to_final[i]` must identify the corresponding atom in the
final endpoint. The mapping must be:

- complete and one-to-one;
- species-preserving; and
- consistent with the POSCAR atom ordering.


## Assign atom roles

Record exactly one role for every zero-based POSCAR atom index. The schema
requires:

- `surface`; or
- `adsorbate_or_reactant`.

Fixed atoms do not automatically define the surface: relaxed slab atoms may
still have the `surface` role. Record the source and rationale for every role
assignment. When authoritative dataset roles are available, use them instead
of inferring roles from element identity or geometry. For OC20NEB inputs, copy
the ordered `atom_roles` records from `reaction_metadata.json`; they preserve
the source OC20 atom tags after conversion to POSCAR.


## Select the reaction bonds

Confirm first that the target is one elementary step. If the endpoint
difference contains sequential events or an unresolved intermediate, split or
redefine the pathway instead of encoding the entire transformation as one
collective vector.

Using zero-based POSCAR indices, record the complete set of bonds needed to
represent the intended elementary reaction coordinate:

- use `form` when the two atoms should move toward one another;
- use `break` when the two atoms should move away from one another;
- assign every record a unique, stable `provenance_id`;
- do not repeat the same atom pair in either order; and
- include all bond changes needed to represent a concerted event, not only the
  most visually obvious bond.

Selected bonds may connect two `adsorbate_or_reactant` atoms or connect one
`adsorbate_or_reactant` atom with one `surface` atom. The current driver rejects
selected bonds between two `surface` atoms; use regular Sella, dimer, or a
separately reviewed extension for catalyst reconstruction.

For surface reactions, do not encode every endpoint coordination difference.
Include an adsorbate-surface bond only when forming or breaking that specific
bond is an intended, unambiguous part of the elementary event. For example:

- site migration from surface atom M1 to M2 may use `break A-M1` and
  `form A-M2`;
- dissociation followed by anchoring may use `break A-B` and `form B-M` when
  both motions define the intended event; and
- dissociation with unchanged surface anchoring should use only `break A-B`.

A fixed surface endpoint is supported. Fixed-degree projection removes that
atom's Cartesian contribution, leaving the free reacting atom directed toward
or away from the reviewed surface site. Confirm that the combined projected
vector remains nonzero and chemically meaningful.

Derive the proposed changes by comparing the mapped endpoints, then review them
chemically. Distance cutoffs may propose changes, but a cutoff result is not
authoritative when a distance lies near the cutoff, coordination is unusual,
or several interpretations are plausible.

For periodic systems, verify that each selected pair refers to an unambiguous
physical periodic image at the endpoints and near-saddle seed. The current
format uses minimum-image displacement and cannot encode an explicit lattice
image. If minimum-image selection could identify the wrong partner or switch
discontinuously, do not use BA-Sella. Extend and validate the bond format with
an explicit periodic-image choice before supporting that case.


## Complete the provenance artifacts

Start from
`assets/templates/bond-aware-sella/sella_bond_provenance.json` and replace
every placeholder. Record:

- endpoint paths and hashes;
- mapping method, version, permutation, review status, and rationale;
- one role record for every atom;
- the exact selected bond records;
- the BA-Sella selection rationale; and
- the expected algorithm version.

Set `reviewed=true` only after checking all of those fields against the copied
endpoints and the attempt POSCAR.

The provenance `selected_bonds` list must equal the settings `target_bonds`
list, including order, provenance IDs, atom pairs, and change labels. Do not
repair a mismatch by editing one list without repeating the review.


## What the driver constructs

At every optimization step, the driver uses the current geometry to:

1. construct an equal-and-opposite unit Cartesian contribution for each
   reviewed bond;
2. orient each contribution to shorten a forming bond or lengthen a breaking
   bond;
3. combine the contributions using the algorithm version's weighting rule;
4. project out fixed Cartesian degrees of freedom; and
5. normalize the resulting collective direction.

The schema uses equal weight for every selected bond. Do not introduce
case-specific weights unless a later algorithm version defines and validates
their meaning.

Given identical coordinates, cell, periodicity, fixed degrees of freedom, bond
records, and algorithm version, this construction must reproduce the same
direction within numerical tolerance.

The driver must refuse invalid atom indices, duplicate pairs, zero or nonfinite
bond displacements, provenance mismatches, and a zero or nearly cancelling
direction after fixed-degree projection.
