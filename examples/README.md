# Example searches

Run the commands below from the repository root after installing ATLAS. The HCN example includes both geometries. Each dataset example starts from files you can download. Its config contains the dataset's starting prompt in `extra_instructions`.

| Example | Starting geometries | Calculator |
| --- | --- | --- |
| [HCN to HNC](#hcn-to-hnc) | Two XYZ files supplied here | ORCA with ASE |
| [OC20NEB](#oc20neb) | C–C bond cleavage on a K–Mn–Te slab | VASP |
| [KHP](#khp) | One reactant–product pair from the YARP archive | xTB and Gaussian |
| [Transition1x](#transition1x) | Two endpoints and a saddle guess from the Grambow archive | ORCA with ASE |

## HCN to HNC

Hydrogen moves from carbon to nitrogen. The two files in
`examples/quickstart/inputs/` use the same atom order and give coordinates in
angstroms. Try the configuration on your workstation:

```bash
python run_atlas.py start --config examples/quickstart/config.yaml --dry-run
```

ATLAS prints the run directory. Inspect `config.yaml` there to see the resolved
paths and resource limits. This check initializes a run directory. A live search
also needs the calculator, the scheduler, input files, and API access.

## OC20NEB

Download the archive of 932 converged DFT trajectories from the Open Catalyst
Project. Extract the trajectory below and pass its path to the reader.
[OC20NEB data and format](https://facebookresearch.github.io/fairchem/oc20neb/)

```bash
file=dissociation_id_143_7685_39_200-0_neb1.0.traj
tar -xzf /path/to/oc20neb_dft_trajectories_04_23_24.tar.gz "dft_trajs_for_release/dissociations/$file"
python examples/prepare.py oc20neb "dft_trajs_for_release/dissociations/$file"
```

The reader takes the two endpoints from the first ten-image band and writes
`initial_POSCAR` and `final_POSCAR` under `examples/oc20neb/inputs/`. Each
structure contains 70 atoms, 36 of them fixed. Both keep the original cell
and group the elements in the same order. The config includes the starting
prompt for this VASP search. Set `vasp.pseudopotential_library` to the directory
that contains `potpaw_PBE/`. The VASP helper looks for
`potpaw_PBE/<setup>/POTCAR` under that directory.

## KHP

Use version 1 of Zhao and Savoie's YARP deposit. Download `YARP.zip`
and keep it outside the input directory. The script reads the two frames of
`YARP/KHP-network/pp_0/input_files/pp_10_0.xyz` directly from the zip file.
[YARP dataset, version 1](https://doi.org/10.6084/m9.figshare.14766624.v1)

```bash
python examples/prepare.py khp /path/to/YARP.zip
```

Check `examples/khp/inputs/reactant.xyz` and `product.xyz`. Each has 12 atoms
in the original order. The reader also copies the case notes and
`reaction_metadata.json`, which gives the charge and multiplicity and confirms that
the two files use corresponding atom order.

The prompt suggests a GFN2-xTB growing-string search, then Gaussian refinement
at B3LYP/6-31+G*. It calls for an IRC in both directions from each accepted
saddle and asks for electronic and Gibbs activation energies.

Set `gaussian.modules` for Gaussian 16 at your site. The partition's memory
allocation must cover `gaussian.memory` and program overhead. The KHP config uses
`atlas-molecular` for its compute jobs. Create the [molecular environment](../deployment/molecular/README.md)
on a filesystem the compute nodes can access. If your site already provides the
xTB Python bindings, ASE, and pyGSM in another environment, set `slurm.conda_env`
to its name.

## Transition1x

For Transition1x reaction `C5H8O2/rxn5098`, the ATLAS search started from
Grambow reaction `rxn006687`. Download `wb97xd3.tar.gz` (1.5 GB) from
the Grambow, Pattanaik, and Green dataset. [Grambow dataset, version 1.0.1](https://zenodo.org/records/3715478)

```bash
tar -xzf /path/to/wb97xd3.tar.gz wb97xd3/rxn006687
python examples/prepare.py ts1x wb97xd3/rxn006687
```

The reader takes the two endpoints and a saddle guess from the three Q-Chem
logs. Under `examples/ts1x/inputs/` it writes `reactant.xyz`, `product.xyz`,
and `grambow_ts_seed.xyz`, each with 15 atoms. The case notes and metadata
identify the files and the neutral singlet state.

The ORCA search can use the
Grambow guess to initialize its path. It must validate the resulting saddle
at ωB97X/6-31G(d). The Transition1x reference stays separate from the search
inputs. [Transition1x dataset, version 4](https://doi.org/10.6084/m9.figshare.19614657.v4)

## Start a search on SLURM

1. Open the example's `config.yaml`. Set `slurm.account`, `slurm.conda_env`
   and any partition or module names your site requires. For ORCA, set
   `orca_ase.orca_command` to the full executable path on the compute node.
   Set `budget.total_cpu_hours` and the job limits to match your allocation.
2. Complete the [host setup](../README.md) and inspect the structures
   in the example's `inputs/` directory. Each reader creates a fresh
   directory to keep other files out of the agent's input.
3. Start the chosen case. Substitute `oc20neb`, `khp`, or `ts1x` for
   `quickstart` to run one of the dataset examples.

```bash
python run_atlas.py start --config examples/quickstart/config.yaml
```

In the run directory, `input_bundle/` holds a copy of the starting files.
Check `artifacts/runtime_state.json` for progress. At the end, read
`artifacts/terminal_report.json` for the outcome. For a successful search,
inspect the reported barrier, the saddle geometry, and its validation evidence.
