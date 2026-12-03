# ORCA/ASE transition-state connectivity

Use ORCA's native `! IRC` implementation for a VFA-confirmed molecular saddle.
ORCA follows both directions by default and writes separate forward, backward,
and combined trajectories.

Official references:

- <https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/irc.html>
- <https://www.faccts.de/docs/orca/6.0/tutorials/react/irc.html>

## Inputs

Use the same method, basis, dispersion, solvent, charge, multiplicity, and SCF
settings as the final optimization and VFA. Reuse the VFA Hessian rather than
computing it again:

```text
! <METHOD BASIS AND SETTINGS> IRC

%pal
  nprocs <ATLAS_ORCA_NPROCS>
end

%irc
  Direction both
  InitHess read
  Hess_Filename "orca_vfa.hess"
  HessMode 0
  MaxIter 60
end

* xyzfile <charge> <multiplicity> candidate_ts.xyz
```

Confirm that `HessMode 0` is the single significant imaginary mode in the
provided Hessian. Use `references/orca_ase/irc_template.py` as the reference
driver and adapt its constants to the run. Submit the driver with
`calculation_type="irc"`. Resolve the
ORCA executable from `ATLAS_ORCA_COMMAND`; use its full path for parallel ORCA
and do not launch the main ORCA executable through `mpirun`.

## Outputs

Retain and inspect:

- `*_IRC_F.xyz` and `*_IRC_B.xyz`
- `*_IRC_F_trj.xyz` and `*_IRC_B_trj.xyz`
- `*_IRC_Full_trj.xyz`
- the ORCA output and reused `.hess`

ORCA IRC endpoints are not fully optimized. Run an ordinary endpoint
optimization from each branch endpoint before classifying the minima. Write a
structured `connectivity_summary.json` with the IRC method/settings, both
relaxed endpoint matches, and artifact paths.

If native IRC is inconclusive, use signed-mode relaxations only as diagnostics.
Do not call those relaxations IRC or use them as the sole connectivity proof
when native IRC remains available.
