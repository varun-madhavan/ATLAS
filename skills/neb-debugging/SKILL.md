---
name: neb-debugging
description: Use this skill to diagnose and repair failed, stalled, or anomalous NEB calculations using targeted interventions.
metadata:
  short-description: NEB failure diagnosis and debugging. 
---

# NEB Debugging

Use this skill when analysis of an NEB calculation reveals that the job has failed, stalled, or produced an anomalous energy profile. Apply one or a few closely related interventions at a time, then re-submit and re-analyze before making further changes.


## 1. Forces trending downwards but not yet converged

If the per-image forces are above the convergence threshold, but the force history shows they have been steadily decreasing across ionic steps or restart attempts, and the NEB pathway looks to be stable and proceeding along the plausible reaction across the images, then it might be possible to get the calculation to converge by simply letting it run for longer, but restarting it from the current image geometries with a larger `NSW`. However, it might be wasteful of the compute budget to run a calculation for too long, so use this intervention judiciously. 


## 2. Forces plateauing before convergence

If the forces have been plateauing or oscillating for several steps, then the optimizer may not be making progress. Here are some of the interventions you can try (but you do not need to be limited by these, consider them as an example):

For ASE-driven NEB, adjust the driver and the selected calculator's controls using its reference skill. Investigate alignment, atom mapping, contacts, image continuity, and convergence before deciding whether a rough path warrants separate segment searches. For UMA, these diagnostics describe the surrogate surface; final conclusions require the task's target theory.

The parameter names below are backend-specific. For VASP, `MAXMOVE`, `LCLIMB`, and `IOPT` are INCAR/VTST controls. For ORCA/ASE, make analogous changes inside the agent-authored driver, e.g. ASE optimizer step controls, NEB/CI-NEB flags, force thresholds, and ORCA SCF blocks.

### 2.0. First ask which force is plateauing

For ASE `DyNEB`, record the optimizer's `converged` boolean as its numerical result. Dynamic relaxation and scaled force targets can leave flank forces or `neb.get_residual()` above the climbing-image target; retain them as diagnostics rather than deriving a competing convergence boolean. Inspect the intended saddle's physical force and the pathway independently.

Use `skills/neb-output-analysis/references/common/band_fidelity.py` to help locate chemical transitions and incidental profile features. Its single-step and global-maximum criteria describe a particular elementary-step benchmark; the task and chemical evidence determine whether those criteria apply. A continuous, converged band at the required theory may establish a VFA-confirmed saddle's connectivity despite lower-energy extrema elsewhere. For an unconverged band with a credible, low-force saddle region, consider local refinement, VFA, and separate connectivity instead of restarting the entire band. One credible peak does not validate other apparent saddles or an incomplete route.

### 2.1. Reduce optimizer step size

If per-image forces are moderately elevated but not dramatically large (e.g. < 1.5 eV/Å), try restarting with more conservative optimizer steps. For VASP, this usually means a smaller `MAXMOVE`. For ORCA/ASE, this may mean reducing the ASE optimizer step size or changing optimizer settings in `run_calculation.py`. For phase 1 coarse NEB only, you may also try disabling the climbing image (`LCLIMB = .FALSE.` in VASP, `climb=False` in ASE NEB) alongside the step-size change or separately. Do not disable climbing in phase 2.

### 2.2. Path cropping

If the chemically defined transition region contains a clear maximum and the forces at and immediately around it are reasonably small (e.g. approximately below 0.2 eV/Å), it might be useful to crop the path between the images flanking that region and reinterpolate there. Cropping may also be useful if forces near the candidate region are low even while other images are exploding, suggesting that the true TS is localized but the rest of the band is driving the failure. Always visually inspect the pathway and carefully analyze whether the proposed crop contains the intended chemical event. Do not crop solely because a lower-energy maximum appears elsewhere in a band that already passes the energy criterion. Sometimes multiple adjacent images can plausibly represent the TS when their energies are close and the forces are not converged; in those cases crop around the candidate region rather than selecting one image prematurely.

It's generally advisable to avoid cropping multiple times per reactant and product geometry unless the specific chemistry really requires it. Also, (IMPORTANT!) remember that, if you crop, the final barriers must still be relative to the original endpoints, not the cropped endpoints.

### 2.3. Local saddle refinement as an alternative

When the intended event has a credible near-saddle geometry and mode, a local saddle optimizer may be more useful than continuing a stalled band. Judge the handoff from the candidate's physical forces, geometry, displacement history, and path quality. Large unresolved forces or competing reaction directions call for better initialization before local refinement. Preserve a useful converged band; a local optimizer can reach another saddle, whose connectivity must then be established separately.

Which local optimizer depends on the backend. For native VASP, use VTST dimer (`dimer` skill). For the ASE backends (`vasp_ase`, `orca_ase`), prefer Sella or BA-Sella (`sella-saddle-optimization` skill): its Hessian-based step is better behaved than the ASE dimer wrapper, BA-Sella guards against drifting onto a soft mode, and the same package provides the IRC you will need for connectivity. Use the ASE dimer only with a documented reason.

To do this: extract the climbing image geometry, use it as the starting structure, and seed the mode from the neighbouring images (see the relevant skill). Before submitting, briefly inspect the displacement pattern of the climbing image across its last few ionic steps to check that it has a single dominant mode of motion. If the geometry is near a genuine first-order saddle, the local optimizer will converge it, often in very few steps; that is expected, not suspicious. If it appears to be on a shoulder or is oscillating between two bond-breaking directions, the path likely needs re-interpolation rather than local refinement.


## 3. Forces unphysically large

If any per-image forces become very large (e.g. > 3.0 eV/Å) even after many ionic steps, the path has likely reached an unphysical geometry. Do not restart from the current image geometries. Instead, either try a different interpolation strategy from the original GO-converged endpoints, or use the most recently converged geometries from before the force explosion as the new endpoints and try other debugging strategies. 


## 4. Profile dips and intermediate basins

A dip in a sampled band is a feature to diagnose, not an instruction to split. Inspect the image structures, atom mapping, continuity, convergence, and consistency of endpoint/image settings. A rough band or inconsistent energy references can produce an apparent minimum. Relax a candidate basin when establishing whether it is a distinct minimum would inform the next search.

Even a confirmed stable minimum may be an avoidable basin on the current route. Judge whether it advances a credible mechanism for the intended transformation, or whether another interpolation, initialization, or reaction coordinate offers a more useful connection. Preserve the calculation evidence without automatically building the requested mechanism around it.

Resolve separate segments when supported by the chemistry and path diagnostics. Retain genuine intermediates and necessary conformational or diffusion steps; a small barrier or unchanged bond topology alone does not make a connection irrelevant. Compare complete profiles and consistent barriers rather than using a universal energy cutoff or minimizing saddle count. If the reported route uses an intermediate, establish the required connections on both sides; omitting a minor event from the narrative does not establish continuity.


## 5. Barrierless reaction

If the per-image forces have converged to reasonable values (< 0.2 eV/Å) but the per-image energy profile is monotonically increasing or decreasing—with no clear maximum, then it may be that the reaction is genuinely barrierless. Visual analysis of how the reaction is proceeding across the images may also give clues as to whether this reaction could indeed be barrierless. This is usually a rare case. If you truly think the reaction may be barrierless, escalate the issue to the user—do not attempt further interventions.

## General guidance

1. For VASP, although it has been discussed in the literature that changing the optimizer (IOPT) can help with convergence, in our experience this is rarely the case. Stick to the Quick-Min (IOPT = 3) optimizer and try other things rather than playing around with the optimizer settings.

2. For ORCA/ASE runs, before applying the NEB interventions above, first localize whether a failure originated in the Python driver, ASE, or ORCA — see the `orca-ase-references` skill for that triage and `job-strategy-restart-policy` for general failure handling. A terminal scheduler state or Python exit code alone does not confirm success or failure; judge from the driver's scientific outputs.
