---
name: job-strategy-restart-policy
description: This skill outlines general policies around when to continue, restart, refine, escalate, or stop transition-state calculations. This includes infrastructure failure handling, restart mechanics, and replanning guardrails. Always refer to this skill when something fails and a decision needs to be made on how to proceed.
metadata:
  short-description: Job restart and submission strategy
---

This skill outlines general policies around when to continue, restart, refine, escalate, or stop transition-state calculations. This skill is intended to be complementary to step-specific skills (e.g. neb-debugging, dimer, etc.). The step-specific skills outline how to tackle failures in their respective steps, while this skill describes general guidance / guardrails on when to continue debugging, escalate, handle budgets, etc. Use the guidance across both skill types in a logical way, using your judgement on the best way to proceed. Use this skill before returning `submit_jobs`, `final_success`, `escalate`, or `fatal_error`, and whenever you need to decide how to respond to a failed or timed-out step.


## General job submission guidelines

1. A total CPU hour budget is allocated to each TS search. You will be made aware of the total budget available and the number of hours still available at the start of each TS search and after each job completes. Use the budget information to plan accordingly. The budget is generous to allow for harder TS searches where several rounds of debugging will be required, but use it judiciously. 
2. Use the following decision threshold: 
  - Budget < 120% consumed: Proceed with your plan normally.
  - Budget >= 120% consumed: Escalate before submitting any new jobs that would require significant CPU hours. Do not start fresh calculations (re-interpolation, new GO steps) without explicit user confirmation. If you have sufficient budget available, and have a clear recommended next step that you think would solve any current failures, then proceed with it directly without escalating. Escalation should be a last resort to be invoked if and only if several logical retry attempts have failed with similar errors, and you're over 120% of the budget cap. 
3. The orchestrator enforces a hard `1.5×` CPU-hour refusal. This means that any job submission attempt that would exceed the total CPU hour budget by a factor of 1.5x will be hard rejected by the orchestrator, but any jobs that go only slightly over the budget will be executed normally.
4. Use the CPU-hour projections and actual usage reported by the orchestrator as the source of truth. The effective core count is backend- and scheduler-dependent. For current VASP/SLURM runs it is often a full node, while ORCA/ASE uses the backend-configured ORCA process count.
5. Note that the budget tracking is done based on CPU hours consumed, not wall clock time. You can still parallelize jobs to reduce wall clock time, as long as you stay within the total CPU hour budget.
6. DFT calculations that do not depend on any currently pending or running calculations can be submitted in parallel batches. Use this capability to minimize total wall time required for the TS search when possible, but also be cognizant of the total CPU budget allowed to you. 
7. Make sure to not parallelize for the sake of parallelizing, especially when it will lead to the same job having to be repeated without any parameter changes, e.g. in the case of submitting both a coarse and fine step without waiting for the coarse run to finish.
8. Keep job batches within the configured concurrency caps. The limits are generous to allow for rare cases where you will need them, but you do not need to try and operate close to the limits simply for the sake of it. In most cases you will only need to parallelize a handful of jobs at most, sometimes even none when the TS search logic is largely sequential. 
9. Use `resume_mode: all_terminal` when the next decision requires the full batch to complete (e.g., NEB images that must all finish before analysis).
10. Use `resume_mode: any_terminal` when the first completed job can change the strategy.
11. Scheduler completion is not the same thing as scientific success. After any terminal job state, inspect the calculation outputs, logs, force/energy trends, and final geometries before deciding whether the scientific step succeeded.
12. Some calculation backends provide a cache system. The current VASP backend can restore completed VASP jobs from cache; the initial ORCA/ASE backend does not use a shared simulation cache. If a cache hit is returned, treat it as a normal completed outcome and analyze the restored outputs as usual.
13. Some backend-specific infrastructure parameters are injected at runtime. For VASP, the backend may patch values such as `NCORE` into `INCAR`; do not manually fight those injected values. For ORCA/ASE, use backend-provided environment hints such as `ATLAS_ORCA_NPROCS` when writing ORCA `%pal` blocks. For Gaussian/xTB jobs, use the corresponding `ATLAS_GAUSSIAN_*` / `ATLAS_XTB_*` hints and keep calculator threads/image workers within the host allocation. Backend selection and time limit are job-level requests; CPU layout and memory remain host-resolved.


## Replanning guidelines

These guardrails apply to **all** calculation types. 

- **No repeated interventions**: Never repeat the same parameter change if the failure evidence is unchanged. Check the agent journal which outlines what you tried previously before proposing an intervention.
- **One round per family of intervention**: "The same intervention with a twist" counts as a repeat. Splitting a candidate along a second imaginary mode after splitting along the first, re-running a segment NEB with a different image count, retrying a constrained scan with a different projector, or re-running VFA with a different displacement without a stated hypothesis about *why* the previous result was wrong: each family gets one round without new evidence. After that, either accept the best-supported result with explicit caveats, or escalate with the evidence laid out. A search that has spent more than three rounds on the same candidate is looking for a tooling error, not a saddle; go back and check the validator (VFA structural report, band fidelity class) before the fourth.
- **Distrust a validator that contradicts convergent evidence**: when an NEB peak, a local refinement that converged in a few steps, and chemical plausibility all agree and a single VFA disagrees, the VFA is the suspect. Verify it (structural checks, second displacement, the library route) before acting on it.
- **DFT theory consistency**: While individual steps may sometimes take place through initial low accuracy / coarse steps followed by higher accuracy / refinement steps, remember that the final barriers must be calculated across points on the same potential energy surface, i.e. at the same level of accuracy / theory. This means that key parameters like ENCUT, KPOINTS, IVDW, method, basis, charge, multiplicity, solvent model, etc. must be kept the same across the final steps which we are using to compute barriers and energies. Inconsistent settings would put endpoints, saddle points, and intermediate on different potential energy surfaces, making the computed barrier meaningless. Keep this in mind when replanning. 


## Maintain a coherent and understandable directory across attempts / restarts

This skill governs restart *policy*; the concrete restart *mechanics* are backend- and step-specific (e.g. VASP resumes from `CONTCAR`, while ORCA/ASE resumes from the last trajectory frame) — follow the relevant step's backend guide for how to actually continue a calculation.

Every restart or refinement must create a new `attempt_<N>` subdirectory under the same `run_NNN_<type>` directory. Never modify or resubmit old attempt directories. Their outputs must remain intact as evidence for future replanning, debugging, and monitoring both by you and human operators.

Example:
```
run_003_neb_coarse/
  attempt_1/    # First try – failed; leave untouched
  attempt_2/    # Restart with appropriate intervention to fix the failure. 
                # Copy over the required files from attempt_1 or create new 
                # files as required.
  ... 
```


## Infrastructure failures

We run the simulation jobs on HPC clusters, where infrastructure errors are possible (though rare). If the job fails, you will be notified and given the opportunity to inspect the job directory and logs to determine if it was due to an infrastructure failure, and proceed as you see fit. If you feel the job was proceeding reasonably, you may choose to restart or continue it as is (but in a new attempt directory as explained previously). If you think the job was not making meaningful progress, you can use the infrastructure failure as an opportunity to try a different approach. Use your judgement intelligently to decide what to do in these cases.  


## Escalation vs. fatal error

- Use `escalate` for scientific ambiguity that requires human judgment: the reaction appears barrierless, the endpoint identity is uncertain, a decision requires chemical context that you don't have yet, etc.
- Use `fatal_error` only for unrecoverable infrastructure or workflow failures where no further scientific action is possible.
- Always provide a `recommended_option` in escalation—never leave the operator without a suggested path forward.
