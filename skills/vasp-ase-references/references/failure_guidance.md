# Focused failure guidance

- A missing model while `HF_HUB_OFFLINE=1` is deployment/cache failure. Preserve
  the traceback and ask the operator to populate the configured cache; do not
  enable network access from the job.
- CUDA OOM during UMA inference is not evidence that the chemistry is wrong.
  Preserve the structure and traceback, reduce avoidable in-process copies or
  replan resource support rather than silently moving to CPU.
- ASE VASP executable or PAW lookup errors are runtime-profile failures. Do not
  hard-code an alternate binary or pseudopotential tree in the entrypoint.
- VASP SCF failure, optimizer failure, and MLIP extrapolation concerns are
  scientific/runtime evidence. Inspect structures, forces, and logs before one
  targeted intervention; do not repeatedly loosen settings.
- Keep calculator settings consistent when comparing endpoint, path, saddle,
  and frequency energies. A calculator-family switch requires a new run config,
  not an entrypoint fallback.
