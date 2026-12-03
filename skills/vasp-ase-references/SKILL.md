---
name: vasp-ase-references
description: Calculator construction and runtime guidance for the vasp_ase backend. Use whenever the run prompt says calculation backend vasp_ase, before authoring or debugging run_calculation.py.
metadata:
  short-description: ASE VASP/FAIR-Chem calculator references.
---

# VASP/ASE calculator contract

The run prompt names the operator-selected calculator mode: `vasp` or `mlip`.
For MLIP runs it also names `fairchem_v1` or `fairchem_v2`.
Write `run_calculation.py` in the attempt directory. Use the examples as
references. Submit the Python entrypoint through ATLAS. The backend handles
the VASP executable, MPI, containers, and the job launcher.

Copy or adapt `references/calculator_factory.py` beside the entrypoint. Supply
all scientific choices in the agent-authored code:

- VASP: XC, PAW setups, cutoff, k-points, spin, smearing, electronic settings,
  and calculation-specific directories.
- FairChem v2 MLIP: model, task, device, and inference options. The OC20
  example is UMA `uma-s-1p2p1` with `task_name="oc20"`; follow the task's
  selected checkpoint and final-theory requirements.
- FairChem v1 MLIP: use the operator-mounted checkpoint named by
  `ATLAS_FAIRCHEM_V1_CHECKPOINT`. For the EqV2 benchmark this is the exact
  EquiformerV2 31M OC20 All+MD checkpoint; do not substitute another model.

The runtime provides `ATLAS_CALCULATOR_MODE`, `MPLBACKEND=Agg`, and either:

- `ase_vasp`: `ASE_VASP_COMMAND`, `VASP_PP_PATH`, VASP runtime libraries, and a
  read-only PAW tree.
- FairChem v2 `ase_mlip`: `FAIRCHEM_CACHE_DIR`, `HF_HUB_OFFLINE=1`, CUDA, and a read-only
  pre-populated UMA cache at the runtime's `FAIRCHEM_CACHE_DIR` lookup path.
- FairChem v1 `ase_mlip`: `ATLAS_MLIP_RUNTIME=fairchem_v1`, CUDA, and the
  exact checkpoint mounted read-only at `ATLAS_FAIRCHEM_V1_CHECKPOINT`.

The full TS-search run directory is writable and the attempt directory is the
working directory. Preserve useful trajectories, logs, summaries, restart
files, settings, and structures there. Process exit status is not scientific
convergence; write enough evidence for the next agent turn to decide.

## Calculator lifetime

For a single structure, create one calculator in a calculation-specific
directory. In VASP mode, give every calculator a distinct directory. In
FairChem v2 mode, load one UMA predictor and give every NEB image a distinct
`FAIRChemCalculator` wrapper around it; retain ASE's default non-shared mode.
In FairChem v1 EqV2 mode, reuse one `OCPCalculator` across the serial NEB images
and set `allow_shared_calculator=True`. Do not enable image-parallel NEB with a
shared calculator.

For FairChem v2, `load_mlip_resource` can verify an expected `checkpoint_md5`
before loading the predictor. It writes `mlip_model.json` with the checkpoint
identity, library version, inference settings, seed, and load time. Calculator
wrappers append physical force requests to `mlip_evaluations.jsonl`; ASE cache
hits do not add requests. Retain both files for terminal accounting. Compiler
temporary files live in the attempt's `.runtime_cache` on the run filesystem.

See `references/failure_guidance.md` before changing calculator settings after
a failure.
