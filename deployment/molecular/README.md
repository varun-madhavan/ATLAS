# Molecular calculators

The Gaussian and xTB backends run Python drivers on a single SLURM node. Gaussian needs a local installation of Gaussian 16. Set `gaussian.command` to the executable and `gaussian.modules` to the module commands your cluster uses. SLURM assigns its default memory allocation to these molecular jobs. Choose a partition and thread count that leave room for `gaussian.memory` and program overhead.

The xTB driver uses the ASE interface in `xtb-python`. To install the molecular search tools, create the Conda environment below. It also includes Sella and pyGSM for saddle and growing-string searches.

```bash
conda env create -f deployment/molecular/environment.yml
conda activate atlas-molecular
python -m pip install -e .
python -c 'from xtb.ase.calculator import XTB; import sella, pyGSM'
```

Set `xtb.conda_env` and `gaussian.conda_env` to the environment names available on the compute nodes. Set each backend's `threads` to fit the allocation. See the [KHP example](../../examples/README.md) for a search that uses both calculators.
