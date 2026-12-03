"""Runnable ATLAS ORCA native-IRC reference driver.

Copy this file to an ORCA/ASE attempt directory as ``run_calculation.py`` and
adapt the constants. It invokes the main ORCA executable directly because ASE
does not expose ORCA's native IRC workflow.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


INPUT_XYZ = "candidate_ts.xyz"
HESSIAN_FILE = "orca_vfa.hess"
METHOD = "wB97X 6-31G(d) TightSCF"
CHARGE = 0
MULTIPLICITY = 1
HESS_MODE = 0
MAX_ITER = 60
BASENAME = "orca_irc"


def orca_command(default: str = "orca") -> str:
    command = os.environ.get("ATLAS_ORCA_COMMAND", default).strip() or default
    if os.path.isabs(command):
        return command
    return shutil.which(command) or command


def orca_nprocs(default: int = 1) -> int:
    raw = os.environ.get("ATLAS_ORCA_NPROCS")
    parsed = int(raw) if raw else default
    if parsed < 1:
        raise ValueError("ATLAS_ORCA_NPROCS must be positive.")
    return parsed


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    destination = Path(path)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=destination.parent, delete=False
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = handle.name
    Path(temporary).replace(destination)


def build_input() -> str:
    return f"""! {METHOD} IRC

%pal
  nprocs {orca_nprocs()}
end

%scf
  MaxIter 300
end

%irc
  Direction both
  InitHess read
  Hess_Filename "{HESSIAN_FILE}"
  HessMode {HESS_MODE}
  MaxIter {MAX_ITER}
end

* xyzfile {CHARGE} {MULTIPLICITY} {INPUT_XYZ}
"""


def main() -> None:
    required = [Path(INPUT_XYZ), Path(HESSIAN_FILE)]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required IRC inputs: " + ", ".join(missing))

    input_path = Path(f"{BASENAME}.inp")
    output_path = Path(f"{BASENAME}.out")
    error_path = Path(f"{BASENAME}.err")
    input_path.write_text(build_input(), encoding="utf-8")
    with (
        output_path.open("w", encoding="utf-8") as stdout,
        error_path.open("w", encoding="utf-8") as stderr,
    ):
        completed = subprocess.run(
            [orca_command(), str(input_path)],
            stdout=stdout,
            stderr=stderr,
            check=False,
        )

    output_text = output_path.read_text(encoding="utf-8", errors="replace")
    terminated_normally = "ORCA TERMINATED NORMALLY" in output_text
    branch_outputs = {
        "forward_endpoint": f"{BASENAME}_IRC_F.xyz",
        "backward_endpoint": f"{BASENAME}_IRC_B.xyz",
        "forward_trajectory": f"{BASENAME}_IRC_F_trj.xyz",
        "backward_trajectory": f"{BASENAME}_IRC_B_trj.xyz",
        "full_trajectory": f"{BASENAME}_IRC_Full_trj.xyz",
    }
    atomic_write_json(
        "irc_summary.json",
        {
            "calculation_type": "irc",
            "method": "native_orca_irc",
            "returncode": completed.returncode,
            "terminated_normally": terminated_normally,
            "input_geometry": INPUT_XYZ,
            "hessian_file": HESSIAN_FILE,
            "hessian_mode": HESS_MODE,
            "direction": "both",
            "branch_outputs": branch_outputs,
            "existing_branch_outputs": {
                key: Path(value).is_file() for key, value in branch_outputs.items()
            },
            "metadata": {
                "electronic_structure": METHOD,
                "charge": CHARGE,
                "multiplicity": MULTIPLICITY,
                "orca_command": orca_command(),
                "orca_nprocs": orca_nprocs(),
            },
        },
    )
    if completed.returncode != 0 or not terminated_normally:
        raise RuntimeError(f"ORCA IRC failed; inspect {output_path} and {error_path}.")


if __name__ == "__main__":
    main()
