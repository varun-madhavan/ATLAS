<h1 align="center">
  <img src="docs/figures/atlas-logo.png" width="600" alt="ATLAS: Autonomous Transition-state Localization via Agentic Simulation">
</h1>

Finding transition states (TSs) is crucial for determining reaction mechanisms. However, computational methods for TS search are prone to convergence issues and other failure modes, requiring considerable manual debugging. Here we introduce ATLAS, an agentic system to reliably automate TS search. We show that ATLAS can find TSs where scripted workflows fail, achieving a 76.7% success rate on a script-failed subset of the OC20NEB surface catalysis dataset. As a case study, we demonstrate the use of ATLAS to investigate how cobalt surface termination changes the relative barriers of competing acetaldehyde decomposition pathways. Finally, we show that ATLAS is extendable to new chemistries: in a study of gas-phase ketohydroperoxide decomposition, ATLAS successfully establishes pathways for 77.0% of reactant-product pairs, exceeding the 41.6% success rate from a previously published scripted workflow. By autonomously addressing reaction-specific failures, ATLAS reduces the need for manual intervention and facilitates large-scale mechanistic studies and exploration of reaction networks.

<p align="center">
  <a href="docs/figures/atlas-architecture-irzn3.png">
    <img src="docs/figures/atlas-architecture-irzn3.png" width="840" alt="ATLAS workflow linking endpoint geometries, the agent, and scheduled DFT calculations. The reaction on IrZn₃(111) has step barriers of 1.19 and 3.21 eV.">
  </a>
</p>

**Figure 1.** The agent uses workflow skills to plan calculations and check candidate transition states. On IrZn₃(111), hydrogen adds to adsorbed C₂ to form C₂H. The C–C bond then breaks, leaving adsorbed CH and C.

<p align="center">
  <a href="docs/figures/orchestration-loop.png">
    <img src="docs/figures/orchestration-loop.png" width="720" alt="Algorithm 1. ATLAS orchestration loop. The orchestrator asks the agent for its next action, checks proposed jobs against the compute budget, and returns either a rejection or the calculation results to the agent. The loop ends with a validated pathway report or a request for a user decision.">
  </a>
</p>

## Run a first search

The quickstart uses the isomerization of hydrogen cyanide (HCN) to hydrogen isocyanide (HNC). The example supplies both endpoint geometries. You can check the configuration on your own machine before you start a cluster run.

### Install ATLAS

On a Unix system with Git and Conda, clone the repository and install ATLAS from its root. The editable install lets ATLAS find the skills and calculation templates in this checkout. Installation and the dry run work without an API key or a cluster.

```bash
git clone https://github.com/varun-madhavan/ATLAS.git
cd ATLAS
conda create -n atlas python=3.12 pip
conda activate atlas
python -m pip install -e '.[test]'
python run_atlas.py start --config examples/quickstart/config.yaml --dry-run
```

The dry run prints a new run directory. Open its `config.yaml` to check the resolved paths, model, and resource limits. The status in `artifacts/runtime_state.json` should be `initialized`. The dry run ends before ATLAS checks calculator availability, contacts the model, or submits a job.

#### Set the API key for a live search

`OPENAI_API_KEY` is the only environment variable you need to set for the quickstart. The default model is `gpt-5.4`. To select another compatible model your key can access, set `agents.core.model` as shown in the [ORCA example config](configs/examples/orca_ase_slurm.yaml).

To make the key available both when you start ATLAS and when cron resumes it, create a private `.env` file in the repository root.

```bash
touch .env
chmod 600 .env
```

Open `.env` in a text editor and add this line, replacing the placeholder with your key.

```dotenv
OPENAI_API_KEY=your_api_key_here
```

Git ignores this file. If your shell already exports `OPENAI_API_KEY`, ATLAS uses that value first. Set the SLURM account and calculator paths in the YAML config.

### Run HCN to HNC with ORCA and SLURM

The local agent shell inherits the ATLAS process environment. ATLAS clears `OPENAI_API_KEY` and `AGENTIC_TS_ENV_FILE` in the shell. On Linux, shell commands can still read files and reach the network with the permissions of the account running ATLAS, even with `sandbox_network: false`. Use inputs, skills, and calculator code you trust. If the search needs isolation, use a dedicated account with limited file access or a site-managed container. Enforce any network limits on the host or cluster. The orchestrator needs access to the model API.

1. Put the checkout and output directory on storage shared with the compute nodes. Any node that resumes the agent needs access to the same ATLAS Python executable and the model API. The submission host needs `sbatch`, `squeue`, `sacct`, and `scancel`. If your site restricts cron, configure the [SLURM monitor](#inspect-or-resume-a-run) before starting.
2. Edit `examples/quickstart/config.yaml`. Set `slurm.account` to your allocation. Check the partition, modules, memory, wall time, and compute budget for your cluster. Use the module and MPI installation that accompany your ORCA build. Set `slurm.conda_env` to the environment available on the compute nodes. If necessary, set `slurm.conda_sh` to that installation's `etc/profile.d/conda.sh`.
3. On a compute node with your site's ORCA module or installation loaded, run `command -v orca`. Set `orca_ase.orca_command` to the full executable path it reports. The Python selected by `orca_ase.python_executable` must be able to import ASE in the job environment.
4. Start the search from the activated ATLAS environment.

```bash
python run_atlas.py start --config examples/quickstart/config.yaml
```

ATLAS takes the geometries from `inputs_dir`, writes a copy under `input_bundle/`, and uses that copy on restart. It can return control to your shell while calculations are still in the queue. Follow the status in the printed run directory. At completion, inspect `artifacts/terminal_report.json`. A successful search must connect the supplied reactant and product. For a multistep reaction, the report should identify each validated saddle and show how it connects the adjacent minima. An escalation records the decision the agent needs from you.

## Use your own reaction

Start with the example closest to your system. Replace the endpoints, preserve atom correspondence, and state any constraints or level of theory the search must use. For a molecular reaction, include the charge and spin multiplicity. For a surface reaction, preserve the simulation cell and fixed atoms. Put this information in the input bundle or in the config's `extra_instructions` field.

| Example | Calculator | Starting point |
| --- | --- | --- |
| [OC20NEB](examples/oc20neb/config.yaml) | VASP | A surface reaction from the external dataset |
| [KHP](examples/khp/config.yaml) | Gaussian and xTB | One molecular reaction from the KHP data |
| [Transition1x (TS1X)](examples/ts1x/config.yaml) | ORCA through ASE | Grambow endpoints and a saddle guess for Transition1x reaction `rxn5098` |

Each dataset config includes the starting prompt used for that dataset. The [dataset instructions](examples/README.md) give the source files and the commands to prepare and launch each case. Supply your own calculator installations and VASP pseudopotentials.

### Configure a run

| Setting | What to enter |
| --- | --- |
| `inputs_dir`, `skills_dir` | Directory of input files and directory of workflow skills |
| `outputs_dir`, `shared_cache_dir` | Writable locations for runs and the calculation cache |
| `calculation_backend` | One backend and its matching settings block |
| `calculation_backends` | List of backends for a search that uses more than one calculator. The agent selects a backend for each job. |
| `scheduler_type` | Use `slurm` with a `slurm` settings block for the examples here. |
| `resource_caps`, `budget` | Limits on concurrent jobs, resources per job, and compute hours |
| `agents.core`, `extra_instructions` | Model settings and scientific instructions for this search |

The HCN quickstart targets 40 CPU-hours. With the default `budget.hard_refusal_multiplier` of 1.5, ATLAS rejects a new batch if used hours, outstanding reservations, and the proposed jobs together exceed 60 CPU-hours. Set the multiplier to 1.0 to use the target as the submission limit. Model API charges are separate from the cluster budget.

ATLAS resolves relative input, skill, output, and cache paths from the **parent of the directory containing the YAML file**. For a file under `configs/`, that base is the repository root. For `examples/quickstart/config.yaml`, it is `examples/`. If you move a config, use a dry run to check the resulting paths.

SLURM supports native VASP, ORCA/ASE, Gaussian, and xTB. For [VASP on SLURM](configs/examples/vasp_slurm.yaml), set `vasp.pseudopotential_library` to the directory that contains `potpaw_PBE/`. Choose a VASP build with the methods you plan to use. The [molecular environment](deployment/molecular/README.md) describes the xTB and Gaussian setup.

The optional `vasp_ase` backend runs ASE drivers with VASP or a FairChem potential. It requires an external GPU queue compatible with the `brev` scheduler adapter. All four examples in this repository use SLURM.

## Inspect or resume a run

After a live start, set `RUN_DIR` to the printed path. You can read the current status at any time.

```bash
RUN_DIR="/path/to/your/run"
python -m json.tool "$RUN_DIR/artifacts/runtime_state.json"
```

Look in `artifacts/job_records/` for SLURM job IDs. If a calculation fails, its attempt directory under `simulation_directory/` contains `slurm/stdout` and `slurm/stderr`. For a successful search, `artifacts/terminal_report.json` gives the barrier in `payload.barrier_estimate` and the saddle geometry in `payload.transition_state_geometry_path`. A path starting with `workspace/simulations/` maps to `simulation_directory/` in the run directory. Resource usage is in `artifacts/accounting_summary.json`.

The scheduler normally calls the monitor for you. For a SLURM cluster that restricts cron on login nodes, select `slurm.monitor_execution: sbatch` and configure the `slurm.monitor_job` allocation for an agent restart. The default, `cron_direct`, requires access to the user's crontab.

Delayed monitor jobs inherit the environment of the process that submits them. Cron starts with its own environment and can use the [key file created during installation](#set-the-api-key-for-a-live-search). To use a key file elsewhere, set `AGENTIC_TS_ENV_FILE` to its absolute path in the submission shell and in the crontab. Make sure cron's `PATH` includes the SLURM commands.

If a run appears stuck, check `.atlas_monitor/monitor.log`. To check queued jobs immediately and resume the agent if its wait condition is met, run `python run_atlas.py "$RUN_DIR" monitor`.

To resume an interrupted run, use `python run_atlas.py "$RUN_DIR" restart`. If the status is `escalated`, first read `payload.question` and `payload.options` in the terminal report. Append your decision to `extra_instructions` in **that run's** `config.yaml`. If you approve a larger compute budget, update `budget.total_cpu_hours` there too. Restart the run to apply your decision to the saved inputs.

To stop the run and request cancellation of its active jobs, run `python run_atlas.py "$RUN_DIR" stop-monitor --reason user_requested`.

## Add a calculator, scheduler, or skill

A calculator backend validates the files for a job and specifies how to launch it. A scheduler submits that job and reports its state. A workflow skill gives the agent a scientific procedure, such as preparing a nudged elastic band or checking an imaginary mode. The [extension guide](docs/extensions.md) walks through each kind of change and shows how to check that ATLAS selects it.

See the [runtime architecture](docs/atlas_architecture.md) for the boundaries between these components and the [runtime contracts](docs/atlas_contracts.md) for the saved files and actions. From the repository root, run the local checks with:

```bash
python scripts/agent_preflight.py
python -m pytest -q test/atlas
```

## License

ATLAS uses the [GNU General Public License, version 3 only](LICENSE).
The [third-party notices](THIRD_PARTY_NOTICES.md) give the licenses and credits for the NEBscape code, bond-aware Sella, and OC20NEB illustrations.
