"""Small calculator-neutral ASE method examples for molecular drivers.

Pass an independent calculator_factory(label) using Gaussian or xTB setup.
Results are search evidence, not saddle/connectivity acceptance decisions.
"""

import numpy as np
from ase.io import write
from ase.optimize import FIRE


def optimize_endpoint(atoms, calculator, *, fmax=0.03, steps=200):
    atoms.calc = calculator
    optimizer = FIRE(atoms, logfile="optimization.log", trajectory="optimization.traj")
    converged = optimizer.run(fmax=fmax, steps=steps)
    write("optimized.xyz", atoms, write_results=False)
    return converged


def neb_search(
    reactant, product, calculator_factory, *, nodes=9, climb=True, fmax=0.05, steps=200
):
    from ase.mep import NEB

    images = (
        [reactant.copy()]
        + [reactant.copy() for _ in range(nodes - 2)]
        + [product.copy()]
    )
    if nodes < 3 or reactant.get_chemical_symbols() != product.get_chemical_symbols():
        raise ValueError("Need matching ordered endpoints and at least three images")
    for i, image in enumerate(images):
        image.calc = calculator_factory(f"image_{i:02d}/force")
    # A serial image loop avoids N_images copies of the host-sized thread pool.
    neb = NEB(
        images,
        climb=climb,
        parallel=False,
        method="improvedtangent",
        remove_rotation_and_translation=True,
    )
    neb.interpolate(method="idpp")
    optimizer = FIRE(neb, trajectory="neb.traj", logfile="neb.log")
    converged = optimizer.run(fmax=fmax, steps=steps)
    energies = np.array([image.get_potential_energy() for image in images])
    np.savetxt("neb_energies_eV.txt", energies)
    write("band.xyz", images, write_results=False)
    write(
        "candidate.xyz", images[1 + int(np.argmax(energies[1:-1]))], write_results=False
    )
    return converged, images


def dimer_search(atoms, calculator, mode, *, fmax=0.03, steps=200):
    from ase.mep import DimerControl, MinModeAtoms, MinModeTranslate

    atoms.calc = calculator
    mode = np.asarray(mode, dtype=float)
    if (
        mode.shape != atoms.positions.shape
        or not np.isfinite(mode).all()
        or np.linalg.norm(mode) == 0
    ):
        raise ValueError(
            "Supply a finite nonzero Cartesian mode matching the candidate"
        )
    mode = mode / np.linalg.norm(mode)
    with DimerControl(
        logfile="dimer_control.log", initial_eigenmode_method="displacement"
    ) as control:
        dimer = MinModeAtoms(atoms, control=control, eigenmodes=[mode])
        with MinModeTranslate(
            dimer, trajectory="dimer.traj", logfile="dimer.log"
        ) as optimizer:
            converged = optimizer.run(fmax=fmax, steps=steps)
        np.save("dimer_mode.npy", dimer.get_eigenmode())
    write("candidate.xyz", atoms, write_results=False)
    return converged


def sella_search(atoms, calculator, *, fmax=0.03, steps=200):
    from sella import Sella

    atoms.calc = calculator
    optimizer = Sella(
        atoms, order=1, internal=True, trajectory="sella.traj", logfile="sella.log"
    )
    converged = optimizer.run(fmax=fmax, steps=steps)
    write("candidate.xyz", atoms, write_results=False)
    return converged
