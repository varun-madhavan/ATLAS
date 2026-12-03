"""Double-ended pyGSM with ASE calculators; copy/adapt in a calculation driver.

Targets pyGSM 1b4d5a5557a61adc6a3df7405d6b7255b1fa4865. Each image gets
its own calculator. The image loop is serial; calculator threads use the host
allocation. A string candidate is not a frequency/IRC-validated saddle.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from ase import Atoms
from ase.io import write


def _imports():
    import pyGSM

    # The pinned upstream package still has absolute internal imports. Append
    # its package directory AFTER importing pyGSM, avoiding pyGSM.py shadowing.
    package_dir = str(Path(pyGSM.__file__).parent)
    if package_dir not in sys.path:
        sys.path.append(package_dir)


def calculator_lot(calculator_factory, atoms, *, charge, multiplicity):
    _imports()
    from pyGSM.level_of_theories.ase import ASELoT

    class ImageLot(ASELoT):
        def __init__(self, factory, total_charge, mult, options):
            self.factory, self.total_charge, self.mult = factory, total_charge, mult
            super().__init__(factory(options["node_id"]), options)

        @classmethod
        def copy(cls, lot, options, copy_wavefunction=True):
            return cls(
                lot.factory,
                lot.total_charge,
                lot.mult,
                lot.options.copy().set_values(options),
            )

        def run_ase_atoms(self, image, mult, ad_idx, runtype="gradient"):
            if mult != self.mult:
                raise ValueError(
                    "pyGSM state multiplicity differs from the calculator state"
                )
            electrons = int(image.numbers.sum()) - self.total_charge
            if electrons < mult - 1 or (electrons - mult + 1) % 2:
                raise ValueError("Inconsistent charge/multiplicity")
            charges, moments = np.zeros(len(image)), np.zeros(len(image))
            charges[0], moments[0] = self.total_charge, mult - 1
            image.set_initial_charges(charges)
            image.set_initial_magnetic_moments(moments)
            return super().run_ase_atoms(image, mult, ad_idx, runtype)

    options = ImageLot.default_options().set_values(
        {
            "geom": [[a.symbol, *a.position] for a in atoms],
            "states": [(multiplicity, 0)],
            "charge": charge,
            "ID": 0,
            "node_id": 0,
        }
    )
    return ImageLot(calculator_factory, charge, multiplicity, options)


def build_growing_string(
    reactant,
    product,
    calculator_factory,
    *,
    charge,
    multiplicity,
    nodes=9,
    convergence=0.005,
):
    """Construct a nine-node/TRIC starting setup; endpoints already relaxed.

    Convergence is pyGSM's gradient criterion in Hartree/Angstrom. Adapt it based
    on evidence. calculator_factory(node_id) must create a fresh calculator with
    a unique label and explicit charge/multiplicity for Gaussian.
    """
    _imports()
    from pyGSM.coordinate_systems import (
        DelocalizedInternalCoordinates,
        PrimitiveInternalCoordinates,
        Topology,
    )
    from pyGSM.growing_string_methods import DE_GSM
    from pyGSM.molecule import Molecule
    from pyGSM.optimizers.eigenvector_follow import eigenvector_follow
    from pyGSM.potential_energy_surfaces import PES
    from pyGSM.utilities.elements import ElementData

    if nodes < 3 or reactant.get_chemical_symbols() != product.get_chemical_symbols():
        raise ValueError("Need at least three nodes and consistently ordered endpoints")
    lot = calculator_lot(
        calculator_factory, reactant, charge=charge, multiplicity=multiplicity
    )
    pes = PES.from_options(lot=lot, ad_idx=0, multiplicity=multiplicity)
    table = ElementData()
    elements = [table.from_symbol(s) for s in reactant.get_chemical_symbols()]
    top_r = Topology.build_topology(xyz=reactant.positions, atoms=elements)
    top_p = Topology.build_topology(xyz=product.positions, atoms=elements)
    for i, j in top_p.edges():
        if not top_r.has_edge(i, j):
            top_r.add_edge(i, j)
    prim_r = PrimitiveInternalCoordinates.from_options(
        xyz=reactant.positions,
        atoms=elements,
        topology=top_r,
        connect=False,
        addtr=True,
        addcart=False,
    )
    prim_p = PrimitiveInternalCoordinates.from_options(
        xyz=product.positions,
        atoms=elements,
        topology=top_p,
        connect=False,
        addtr=True,
        addcart=False,
    )
    prim_r.add_union_primitives(prim_p)
    coordinates = DelocalizedInternalCoordinates.from_options(
        xyz=reactant.positions,
        atoms=elements,
        connect=False,
        addtr=True,
        addcart=False,
        primitives=prim_r,
    )
    molecule_r = Molecule.from_options(
        geom=[[a.symbol, *a.position] for a in reactant],
        PES=pes,
        coord_obj=coordinates,
        Form_Hessian=True,
    )
    molecule_p = Molecule.copy_from_options(
        molecule_r,
        xyz=product.positions,
        new_node_id=nodes - 1,
        copy_wavefunction=False,
    )
    optimizer = eigenvector_follow.from_options(
        print_level=1,
        Linesearch="NoLineSearch",
        DMAX=1.0,
        opt_climb=False,
        update_hess_in_bg=True,
    )
    return DE_GSM.from_options(
        reactant=molecule_r,
        product=molecule_p,
        nnodes=nodes,
        optimizer=optimizer,
        CONV_TOL=convergence,
        ADD_NODE_TOL=0.01,
        growth_direction=0,
        ID=0,
        print_level=1,
        mp_cores=1,
        interp_method="DLC",
    )


def write_string_evidence(gsm):
    """Preserve the computed path and candidate; do not label them validated."""
    frames = [
        Atoms([row[0] for row in geom], positions=[row[1:4] for row in geom])
        for geom in gsm.geometries
    ]
    write("string.xyz", frames)
    candidate = gsm.nodes[gsm.TSnode].geometry
    write(
        "candidate.xyz",
        Atoms([row[0] for row in candidate], positions=[row[1:4] for row in candidate]),
    )
    np.savetxt("string_energies_kcal_mol.txt", gsm.energies)
