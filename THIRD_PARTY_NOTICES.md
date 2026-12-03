# Third-party notices

## OC20NEB structures and path illustrations

The [interpolation examples](skills/neb-path-and-inputs-setup/references/common/interpolation_examples) use structures from the Open Catalyst 2020 Nudged Elastic Band dataset by Brook Wander, Muhammed Shuaibi, John R. Kitchin, Zachary W. Ulissi, and C. Lawrence Zitnick. The endpoint files and path illustrations carry the dataset’s [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/). The original trajectories are available from [FAIR Chemistry](https://facebookresearch.github.io/fairchem/oc20neb/). The authors describe the dataset in [CatTSunami](https://arxiv.org/abs/2405.02078).

| Example | Trajectory in the OC20NEB archive |
| --- | --- |
| H dissociation from CH₂O | `dissociations/dissociation_id_1_5363_10_100-1_neb1.0.traj` |
| H transfer from CH₂ to NH | `transfers/transfer_ood_372_3585_9_111-0_neb1.0.traj` |
| H transfer from OH to CH₂ on a hydride surface | `transfers/transfer_ood_429_9454_0_222-2_neb1.0.traj` |

For the first two examples, we reordered the atoms and saved the endpoints in POSCAR format. The hydride example uses modified endpoint coordinates. We rendered the path illustrations from interpolations with different hydrogen mappings.

## Bond-aware Sella

The [bond-aware Sella template](skills/sella-saddle-optimization/assets/templates/bond-aware-sella/run_calculation.py) adapts the Hessian update from [ARKIMEDE](https://github.com/raffaelecheula/arkimede/blob/3024e6800abf168e72246e576f35264569c14371/arkimede/workflow/sella.py). The [upstream license](skills/sella-saddle-optimization/assets/templates/bond-aware-sella/COPYING) accompanies the template.

## NEBscape

The [band diagnostics](skills/neb-output-analysis/references/common/band_fidelity.py) adapt NEBscape’s [chemical fidelity checks](https://gitlab.mpcdf.mpg.de/hjung/nebscape/-/blob/13eb28172702d5c405afd0e6bc5858cc8f0e2858/src/nebscape/analysis.py). The [EqV2 DyNEB template](skills/neb-path-and-inputs-setup/references/vasp_ase/eqv2_dyneb_template.py) adapts its [oscillation check](https://gitlab.mpcdf.mpg.de/hjung/nebscape/-/blob/13eb28172702d5c405afd0e6bc5858cc8f0e2858/src/nebscape/neb_helpers.py). These portions carry the following [NEBscape license](https://gitlab.mpcdf.mpg.de/hjung/nebscape/-/blob/13eb28172702d5c405afd0e6bc5858cc8f0e2858/LICENSE).

```text
MIT License

Copyright (c) 2025 Jung Hyunwook

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
