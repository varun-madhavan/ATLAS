# How Sella and BA-Sella Work

This reference explains the science behind Sella and BA-Sella, and how to use them 
in the context of ATLAS. It is based on the Sella eigenvector-following local 
optimization algorithm, and on the work by Cheula, Andersen, and Kitchin,
“Fine-tuning universal machine learning potentials for transition state search in 
surface catalysis,” *npj Computational Materials* (2026), DOI
[10.1038/s41524-026-02228-1](https://doi.org/10.1038/s41524-026-02228-1). Agents
do not need to read the source directly, the contents of this skill summarizes 
the key ideas that are relevant for ATLAS.


## The stationary point Sella is trying to find

Near a given geometry, the Hessian describes how the energy gradient changes with
atomic displacement. At a minimum, all unconstrained curvature directions are
positive. An ideal first-order saddle has one negative-curvature direction and
positive curvature in the remaining unconstrained directions.

Sella targets that first-order saddle locally:

1. Evaluate the current energy and forces.
2. Maintain an approximate Hessian and find its lowest-curvature mode.
3. Decompose the proposed motion into the lowest mode and its orthogonal space.
4. Use RS-PRFO to move uphill along one mode and downhill along the others,
   subject to a trust radius.
5. Evaluate the new geometry, update the curvature model, and repeat until the
   projected force threshold or a configured limit is reached.

With ATLAS, we run Cartesian `order=1` Sella and project fixed POSCAR
degrees of freedom out of the supplied initial mode. `MODECAR` becomes Sella's
initial `v0` eigensolver seed. It expresses the intended local direction, but
it is not a frozen reaction coordinate: later curvature updates can rotate the
lowest mode toward a softer surface, adsorbate, translation, or desorption
motion. This is why Sella can converge cleanly yet find the wrong
saddle.

Sella is single-ended. It does not construct a path between endpoints and does
not establish which minima lie on either side of its candidate. A reasonable
near-saddle starting structure and a physically meaningful initial mode are
therefore required as part of the scientific input. 


## What BA-Sella changes

BA-Sella uses known bond rearrangements to keep the curvature mode chemically
aligned. At every observer call, the algorithm:

1. Reconstructs a Cartesian displacement for each reviewed bond. The two atoms
   receive equal-and-opposite contributions that decrease distance for a
   forming bond or increase distance for a breaking bond.
2. Sums the bond contributions into one collective vector, projects out fixed
   degrees of freedom, and normalizes the result.
3. Diagonalizes Sella's current approximate Hessian and computes the absolute
   overlap between its lowest mode and the collective bond vector. The
   absolute value is used because forward and reverse motion describe the same
   curvature direction.
4. If alignment is below the effective target, repeatedly applies
   `H <- H - delta * b * b^T`. This lowers approximate curvature only along the
   collective bond direction so that it becomes, or remains, the mode Sella
   follows uphill.
5. Gives the modified Hessian back to Sella; Sella still chooses the geometry
   step through its normal RS-PRFO machinery and VASP still supplies the energy
   and forces.

In the context of ATLAS, we need to identify and review the chemical bond changes,
which the BA-Sella driver will use to deterministically reconstruct the collective
Cartesian direction at every optimization step. Refer to 
skills/sella-saddle-optimization/references/bond-specification-for-ba-sella.md 
for detailed  instructions on the required atom mapping, bond provenance, 
periodic-image checks, and refusal conditions.

Cheula et al. used a nominal overlap threshold of 0.5. The ATLAS
template retains that nominal target and applies its configured smooth
effective threshold, finite curvature decrement, and hard update cap. It records the
before/after overlap, effective target, update count, total decrement, target
bond distances, and lowest approximate-Hessian eigenvalue in
`ba_sella_updates.jsonl`.

The combined vector encodes a collective event, not independent constraints on
every listed bond. Contributions can cancel, become zero after fixed-degree
projection, or represent the wrong event if mapping or roles are wrong. The
template refuses a zero/nonfinite projected vector rather than silently
running Sella.

BA-Sella does **not**:

- modify the VASP potential energy surface or force values;
- restrain a bond to a target length;
- replace the need for a useful initial geometry and `MODECAR`;
- prove that the converged candidate is first order; or
- prove connectivity to the requested reactant and product.

Refer to skills/sella-saddle-optimization/references/how-to-choose-sella-vs-ba-sella.md 
for guidance on choosing between Sella and BA-Sella.

