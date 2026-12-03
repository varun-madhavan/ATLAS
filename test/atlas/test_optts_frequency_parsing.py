"""Check the ORCA spectrum selected by both OptTS reference scripts."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
OPTTS_REF_DIR = REPO_ROOT / "skills" / "OptTS-ORCA" / "references" / "orca_ase"
DRIVER_UTILS_DIR = REPO_ROOT / "skills" / "orca-ase-references" / "references"
DEFAULT_SIGNIFICANT_CUTOFF_CM_INV = 50.0


def _load_module(name: str, path: Path, extra_sys_path: Path | None = None):
    if extra_sys_path is not None and str(extra_sys_path) not in sys.path:
        sys.path.insert(0, str(extra_sys_path))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_template():
    return _load_module("ts_opt_template_ref", OPTTS_REF_DIR / "ts_opt_template.py")


def load_examples():
    pytest.importorskip("numpy")
    return _load_module(
        "ts_opt_examples_ref",
        OPTTS_REF_DIR / "ts_opt_examples.py",
        extra_sys_path=DRIVER_UTILS_DIR,
    )


PARSER_SOURCES = [
    pytest.param(load_template, id="ts_opt_template"),
    pytest.param(load_examples, id="ts_opt_examples"),
]


def significant_imaginaries(frequencies, cutoff=DEFAULT_SIGNIFICANT_CUTOFF_CM_INV):
    return [f for f in frequencies if f < 0.0 and abs(f) >= cutoff]


def make_block(frequencies) -> str:
    """Render a minimal ORCA-shaped VIBRATIONAL FREQUENCIES block."""

    lines = ["-" * 23, "VIBRATIONAL FREQUENCIES", "-" * 23, ""]
    for index, value in enumerate(frequencies):
        tag = "  ***imaginary mode***" if value < 0.0 else ""
        lines.append(f"{index:>6}: {value:>12.2f} cm**-1{tag}")
    lines.extend(["", "NORMAL MODES", "-" * 12, ""])
    return "\n".join(lines)


@pytest.mark.parametrize("load", PARSER_SOURCES)
def test_single_block_output_is_unaffected(load):
    values = [-512.30, -12.5, 88.4, 1201.9]
    frequencies = load().parse_frequencies(make_block(values))

    assert frequencies == pytest.approx(values)


@pytest.mark.parametrize("load", PARSER_SOURCES)
def test_missing_frequency_block_returns_empty(load):
    assert load().parse_frequencies("no frequencies were printed here") == []


@pytest.mark.parametrize("load", PARSER_SOURCES)
def test_genuine_higher_order_saddle_is_still_rejected(load):
    """Scoping to the final block must not mask a real second imaginary mode."""

    text = make_block([-900.0, 100.0, 200.0]) + "\n" + make_block([-880.0, -300.0, 150.0])
    found = significant_imaginaries(load().parse_frequencies(text))

    assert len(found) == 2, f"expected a higher-order saddle, got {found}"


@pytest.mark.parametrize("load", PARSER_SOURCES)
def test_converged_minimum_is_reported_as_minimum(load):
    """A noisy seed Hessian must not make a converged minimum look like a TS.

    The seed block carries a large imaginary mode; the final block has none.
    Unioning the blocks would report one imaginary mode and wrongly accept this
    geometry as a transition state.
    """

    text = make_block([-950.0, 120.0, 300.0]) + "\n" + make_block([45.0, 210.0, 620.0])
    found = significant_imaginaries(load().parse_frequencies(text))

    assert found == [], f"expected a minimum (no significant imaginary), got {found}"


@pytest.mark.parametrize("load", PARSER_SOURCES)
def test_spectrum_after_convergence_is_flagged_post_convergence(load):
    text = make_block([-900.0, 10.0, 20.0]) + "\nTHE OPTIMIZATION HAS CONVERGED\n" + make_block(
        [-880.0, 15.0, 25.0]
    )

    assert load().frequency_block_provenance(text)["spectrum_is_post_convergence"] is True


@pytest.mark.parametrize("load", PARSER_SOURCES)
def test_killed_job_spectrum_is_not_post_convergence(load):
    """A job killed mid-optimization never emits the convergence marker.

    Several Hessian refreshes have printed spectra, but none of them describes a
    converged saddle, so the trailing block must not be treated as the TS.
    """

    text = (
        make_block([-900.0, 10.0, 20.0])
        + "\nSCF HESSIAN\n"
        + make_block([-890.0, -120.0, 25.0])
        + "\nSCF HESSIAN\n"
        + make_block([-885.0, -60.0, 30.0])
    )
    provenance = load().frequency_block_provenance(text)

    assert provenance["frequency_block_count"] == 3
    assert provenance["spectrum_is_post_convergence"] is False


@pytest.mark.parametrize("load", PARSER_SOURCES)
def test_never_converged_single_block_is_not_post_convergence(load):
    text = make_block([-900.0, 10.0, 20.0])

    assert load().frequency_block_provenance(text)["spectrum_is_post_convergence"] is False
