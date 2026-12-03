"""Copy/adapt these native Gaussian/ASE building blocks in a job driver.

These helpers collect evidence, not a scientific-success verdict. Inspect native
logs, geometries and modes, including incomplete/failed jobs, before accepting a TS.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import tempfile

from ase.calculators.gaussian import Gaussian, GaussianIRC, GaussianOptimizer
from ase import Atoms
from ase.io import write


NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[DEde][-+]?\d+)?"


def _number(text):
    return float(text.replace("D", "E").replace("d", "e"))


def parse_gaussian_log(path):
    """Return all harmonic analyses; never mix modes from separate Link1 jobs.

    Energies/corrections are Hartree, frequencies signed cm^-1. Native output
    supplies the evidence for convergence and mode interpretation. A normal
    termination, frequency count, or IRC point count alone is not acceptance.
    """
    text = Path(path).read_text(errors="replace")
    sections = []
    active = None
    energy = None
    for line in text.splitlines():
        match = re.search(r"SCF Done:.*?=\s*(" + NUMBER + r")", line)
        if match:
            energy = _number(match[1])
            active = None
        if "Harmonic frequencies" in line:
            active = {"frequencies_cm1": [], "electronic_energy_hartree": energy}
            sections.append(active)
        if "Frequencies --" in line:
            if active is None:
                active = {"frequencies_cm1": [], "electronic_energy_hartree": energy}
                sections.append(active)
            active["frequencies_cm1"].extend(
                _number(x) for x in re.findall(NUMBER, line.split("--", 1)[1])
            )
        match = re.search(
            r"Temperature\s+(" + NUMBER + r").*?Pressure\s+(" + NUMBER + r")", line
        )
        if match:
            if active is None:
                # Monatomic fragments have thermochemistry but no harmonic modes.
                active = {"frequencies_cm1": [], "electronic_energy_hartree": energy}
                sections.append(active)
            active.update(
                temperature_k=_number(match[1]), pressure_atm=_number(match[2])
            )
        if active is None:
            continue
        for marker, key in (
            ("Thermal correction to Gibbs Free Energy=", "gibbs_correction_hartree"),
            ("Sum of electronic and thermal Free Energies=", "gibbs_energy_hartree"),
            ("Zero-point correction=", "zpe_hartree"),
        ):
            if marker in line:
                match = re.search(NUMBER, line.split(marker, 1)[1])
                if match:
                    active[key] = _number(match[0])
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return {
        "log_path": str(Path(path)),
        "frequency_analyses": sections,
        "last_scf_energy_hartree": energy,
        "ends_with_normal_termination": bool(
            lines and lines[-1].startswith("Normal termination of Gaussian")
        ),
        "error_termination_present": "Error termination" in text,
        "optimization_completed_present": "Optimization completed" in text,
    }


def gaussian_calculator(label, *, charge, multiplicity, method, basis, **keywords):
    """Explicit electronic state, host-sized threads/memory, independent scratch."""
    label = Path(label)
    label.parent.mkdir(parents=True, exist_ok=True)
    scratch_root = Path(
        os.environ.get("SLURM_TMPDIR")
        or os.environ.get("GAUSS_SCRDIR")
        or tempfile.gettempdir()
    )
    job_token = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    label_token = hashlib.sha256(str(label.resolve()).encode()).hexdigest()[:12]
    scratch = scratch_root / f"atlas-gaussian-{os.getuid()}-{job_token}" / label_token
    scratch.mkdir(parents=True, exist_ok=True)
    command = " ".join(
        shlex.quote(x)
        for x in shlex.split(os.environ.get("ATLAS_GAUSSIAN_COMMAND", "g16"))
    )
    return Gaussian(
        label=str(label),
        command=f"env GAUSS_SCRDIR={shlex.quote(str(scratch))} {command} < PREFIX.com > PREFIX.log",
        charge=charge,
        mult=multiplicity,
        method=method,
        basis=basis,
        nprocshared=int(os.environ.get("ATLAS_GAUSSIAN_NPROCS", "1")),
        mem=os.environ.get("ATLAS_GAUSSIAN_MEMORY", "1GB"),
        **keywords,
    )


def geometry_digest(atoms):
    payload = {
        "numbers": atoms.numbers.tolist(),
        "masses_amu": atoms.get_masses().tolist(),
        # ASE 3.26 writes Gaussian coordinates to ten decimal places.
        "positions": [[f"{value:.10f}" for value in row] for row in atoms.positions],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def checkpoint_digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def frequency_geometry(provenance):
    """Recover the frequency geometry without a lossy XYZ round trip."""
    geometry = provenance["geometry"]
    return Atoms(
        numbers=geometry["numbers"],
        positions=geometry["positions_angstrom"],
        masses=geometry["masses_amu"],
    )


def native_optimize(
    atoms, label, *, charge, multiplicity, method, basis, saddle=False, steps=100
):
    calc = gaussian_calculator(
        label,
        charge=charge,
        multiplicity=multiplicity,
        method=method,
        basis=basis,
        chk=str(Path(str(label) + ".chk").resolve()),
    )
    # run() returning True is only an execution result. Inspect the native
    # optimization convergence table and final geometry before using it.
    ran = GaussianOptimizer(atoms, calc).run(
        steps=steps,
        opt="ts,calcall,noeigentest" if saddle else "calcfc",
    )
    write(str(label) + ".xyz", atoms, write_results=False)
    return ran, parse_gaussian_log(str(label) + ".log")


def native_frequency(
    atoms,
    label,
    *,
    charge,
    multiplicity,
    method,
    basis,
    temperature=298.15,
    pressure=1.0,
):
    checkpoint = Path(str(label) + ".chk").resolve()
    atoms.calc = gaussian_calculator(
        label,
        charge=charge,
        multiplicity=multiplicity,
        method=method,
        basis=basis,
        freq="",
        chk=str(checkpoint),
        extra=f"Temperature={temperature} Pressure={pressure}",
    )
    atoms.get_potential_energy()
    evidence = parse_gaussian_log(str(label) + ".log")
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Gaussian did not write the requested Hessian checkpoint: {checkpoint}"
        )
    provenance = {
        "geometry_sha256": geometry_digest(atoms),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_digest(checkpoint),
        "geometry": {
            "numbers": atoms.numbers.tolist(),
            "positions_angstrom": atoms.positions.tolist(),
            "masses_amu": atoms.get_masses().tolist(),
        },
        "charge": charge,
        "multiplicity": multiplicity,
        "method": method,
        "basis": basis,
        "frequency_log": str(Path(str(label) + ".log").resolve()),
    }
    Path(str(label) + ".provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    return evidence, provenance


def native_irc(
    atoms,
    label,
    provenance,
    *,
    direction,
    charge,
    multiplicity,
    method,
    basis,
    steps=60,
):
    """One native branch, starting at the frequency geometry.

    Call separately for forward/reverse using copies of the same original TS.
    Keep the source frequency checkpoint immutable. Branch endpoints still need
    optimization and chemical identification by the agent.
    """
    if direction not in {"forward", "reverse"}:
        raise ValueError("direction must be forward or reverse")
    for key, value in {
        "geometry_sha256": geometry_digest(atoms),
        "charge": charge,
        "multiplicity": multiplicity,
        "method": method,
        "basis": basis,
    }.items():
        if provenance[key] != value:
            raise ValueError(f"Frequency checkpoint provenance mismatch: {key}")
    checkpoint = Path(provenance["checkpoint"]).resolve()
    branch_checkpoint = Path(str(label) + ".chk").resolve()
    if branch_checkpoint == checkpoint:
        raise ValueError("IRC must not overwrite its source frequency checkpoint")
    if checkpoint_digest(checkpoint) != provenance["checkpoint_sha256"]:
        raise ValueError(
            "The frequency checkpoint changed after provenance was written"
        )
    calc = gaussian_calculator(
        label,
        charge=charge,
        multiplicity=multiplicity,
        method=method,
        basis=basis,
        oldchk=str(checkpoint),
        chk=str(branch_checkpoint),
    )
    ran = GaussianIRC(atoms, calc).run(
        direction=direction, steps=steps, irc="calcall,maxcycle=100,report=cartesians"
    )
    write(str(label) + ".xyz", atoms, write_results=False)
    return ran, parse_gaussian_log(str(label) + ".log")
