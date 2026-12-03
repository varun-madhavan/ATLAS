"""Prepare the input files for one of the dataset examples."""

import argparse
import re
from io import StringIO
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from ase import Atoms
from ase.io import read, write
from ase.io.trajectory import Trajectory


def oc20neb(path):
    with Trajectory(path) as trajectory:
        if not len(trajectory) or len(trajectory) % 10:
            raise ValueError("Expected a sequence of ten-image OC20NEB bands.")
        reactant, product = trajectory[0], trajectory[9]
    order = np.argsort(reactant.get_chemical_symbols(), kind="stable")
    return reactant[order], product[order]


def khp(path):
    with ZipFile(path) as archive:
        pair = archive.read("YARP/KHP-network/pp_0/input_files/pp_10_0.xyz")
    reactant, product = read(StringIO(pair.decode()), format="xyz", index=":")
    return reactant, product


def ts1x(path):
    structures = []
    for filename in ("r006687.log", "p006687.log", "ts006687.log"):
        log = (path / filename).read_text()
        if not re.search(r"(?m)^\$molecule\s*\n[ \t]*0[ \t]+1[ \t]*$", log):
            raise ValueError(f"Expected a neutral singlet in {filename}.")
        _, header, tail = log.rpartition("Standard Nuclear Orientation (Angstroms)")
        table = re.split(r"(?m)^[ \t]*-{5,}[ \t]*$", tail, maxsplit=2)
        if not header or len(table) != 3:
            raise ValueError(f"Missing Q-Chem coordinate table in {filename}.")
        rows = [line.split() for line in table[1].strip().splitlines()]
        symbols = [row[1] for row in rows]
        positions = [row[2:5] for row in rows]
        structures.append(Atoms(symbols, positions=positions))
    return structures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    readers = {"oc20neb": oc20neb, "khp": khp, "ts1x": ts1x}
    parser.add_argument("dataset", choices=readers)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    structures = readers[args.dataset](args.source)
    reactant, product = structures[:2]
    if any(not np.array_equal(reactant.numbers, atoms.numbers) for atoms in structures[1:]):
        raise ValueError("The input structures have different atom order.")
    output = Path(__file__).resolve().parent / args.dataset / "inputs"
    if output.exists():
        parser.error(f"Move the existing input directory before preparing this case: {output}")
    with TemporaryDirectory(dir=output.parent) as staging:
        prepared = Path(staging) / "inputs"
        prepared.mkdir()
        if args.dataset == "oc20neb":
            write(prepared / "initial_POSCAR", reactant, format="vasp", direct=True)
            write(prepared / "final_POSCAR", product, format="vasp", direct=True)
        else:
            filenames = ("reactant.xyz", "product.xyz", "grambow_ts_seed.xyz")
            for name, atoms in zip(filenames, structures):
                write(prepared / name, atoms, format="xyz")
        for source in sorted((output.parent / "input_files").glob("*")):
            if source.name.startswith(".") or not source.is_file():
                continue
            destination = prepared / source.name
            if destination.exists():
                raise ValueError(f"Input file duplicates a generated geometry: {source.name}")
            copyfile(source, destination)
        prepared.rename(output)
    print(f"Prepared {len(structures)} structures with {len(reactant)} atoms each in {output}")


if __name__ == "__main__":
    main()
