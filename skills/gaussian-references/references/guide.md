# Gaussian 16

The host configures Gaussian's module/profile and a Python environment containing ASE. Missing executable permissions or a module/profile failure is an execution issue; preserve the diagnostics. Do not substitute another calculator for a task that explicitly requires Gaussian.

`gaussian_driver_utils.py` provides copyable functions. Use explicit charge, multiplicity, method and basis in every calculator. ASE energies/forces use eV and eV/Angstrom; native log energies and thermal corrections use Hartree, and frequencies use cm^-1. Do not mix those units when computing barriers. Each concurrently evaluated structure needs its own calculator, label, checkpoint and scratch directory. The example helpers create label-specific compute-node scratch outside the synchronized attempt tree (SLURM_TMPDIR, Gaussian scratch, or the system temporary directory); sequential image evaluation avoids multiplying Gaussian's host-sized thread count.

For an ASE energy/force method, create `gaussian_calculator('image_01/force', charge=..., multiplicity=..., method=..., basis=...)`, attach it to the image, and call ASE energy/force methods. ASE writes native Gaussian force inputs. Native optimizers, frequencies and IRC use separate calls/labels; combining `Force` with native `Opt` or `IRC` is inappropriate.

Use `write(..., write_results=False)` for geometry-only XYZ exports to avoid incomplete cached calculator-result arrays; keep calculation results in native logs or separate result files.

Use `native_optimize` for minimum or saddle refinement, or author a native Gaussian input. Suggested saddle starting settings are `Opt=(TS,CalcAll,NoEigenTest)` with a finite optimization limit. These are starting settings, not a universal repair. Read the convergence table and final geometry; a wrapper return code or `Normal termination` alone does not establish a saddle.

For ordinary Gaussian convergence, omit `fmax` from `GaussianOptimizer.run`. ASE passes this argument into `Opt`; `fmax="normal"` produces invalid `Opt=Normal`.

Gaussian may impose an internal step cap below `MaxCycles`. When extending an optimization, match `MaxCycles=N` with [IOp(1/152=N)](https://tungsten.ch.uj.edu.pl/doc/g09doc/iops2.pdf#page=35), e.g. `steps=200, ioplist=["1/152=200"]` through ASE. Check the native `maximum allowed number of steps` line; raising `steps` alone may leave the effective cap unchanged.

## Native frequencies and thermochemistry

Use native Gaussian `Freq` at the final optimized geometry/theory, with full molecular degrees of freedom. Preserve the log, final geometry, checkpoint and mode displacement tables. Inspect the number and character of imaginary modes and any soft/borderline modes using the task's significance convention. A minimum has no significant imaginary modes; a first-order saddle has exactly one, aligned with its claimed reaction coordinate. A numerical cutoff is not permission to ignore an additional chemically meaningful unstable mode.

`native_frequency` writes geometry/theory/checkpoint provenance and returns parsed evidence. `parse_gaussian_log` keeps separate harmonic analyses for linked jobs; select the analysis for the exact candidate, not an aggregate of several spectra. Inspect raw modes; the parser does not decide scientific success. Failed or truncated output can contain frequencies.

For Gibbs profiles, relevant optimized reactant, product and intermediate minima need suitable frequency/thermochemistry results too. The accepted saddle's mandatory frequency calculation already supplies its correction. Reuse results for the same optimized conformer, theory, charge and multiplicity. Do not run frequencies on every string/NEB/IRC image. Report electronic and Gibbs activation energies separately, at the requested temperature and pressure (Gaussian's standard defaults are 298.15 K and 1 atm). Native `Sum of electronic and thermal Free Energies` already includes electronic energy: do not add that energy twice. Search methods follow the electronic potential surface; thermochemistry is evaluated afterward.

For separated molecules, sum individually optimized fragments' electronic and Gibbs energies with appropriate fragment charge/spin states and the same thermochemistry convention. A bound encounter complex is a distinct state. Preserve its own geometry/energy and state the reference used. Molecular identity can be conformer-equivalent while geometries, energies and thermal corrections remain conformer-specific.

## Native IRC and checkpoints

When IRC is required, use native Gaussian forward and reverse IRC from the same accepted TS and its frequency Hessian. `native_irc` checks checkpoint/geometry/theory provenance and creates an independent branch checkpoint using `%OldChk`; it never overwrites the source. Recover the original frequency geometry with `frequency_geometry(provenance)` and call both directions on separate copies. The provenance retains full-precision coordinates and isotope masses, avoiding a lossy XYZ round trip; its digest follows Gaussian input precision. Do not start reverse IRC at the endpoint left by forward IRC. Copy the frequency checkpoint into a later submitted attempt and update its recorded path while retaining its hash/provenance.

Use distinct labels for frequency, forward IRC and reverse IRC. The IRC helper rejects a branch label that would overwrite the source frequency checkpoint. Native optimization checkpoints use the full label plus `.chk`, with an absolute path so subdirectory labels resolve correctly from Gaussian's working directory.

Inspect IRC progress and energy/geometry along each branch. A point limit or clean process termination does not prove a minimum was reached. Continue as justified, then optimize the recovered branch structures at the target theory before chemical matching. Preserve mode and checkpoint provenance, raw branch logs/frames, relaxed minima and connectivity evidence. Signed displacement followed by relaxation is a useful diagnostic, but is not native IRC.

References: [ASE Gaussian](https://docs.ase-lib.org/ase/calculators/gaussian.html), [Gaussian thermochemistry](https://gaussian.com/wp-content/uploads/dl/thermo.pdf), [Gaussian IRC](https://gaussian.com/irc/).
