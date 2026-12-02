"""q3.workflows.dos — Density of States workflow.

Computes the DOS from SCF eigenvalues using Gaussian broadening.  Reads
the eigenvalues directly from an existing ``results.json`` (no re-run needed
if SCF has already completed), or runs SCF first if requested.

Example::

    from q3.workflows import run_dos_workflow

    result = run_dos_workflow(
        scf_input_path="examples/total_energy--semiconductor--silicon/nc.yml",
        broadening_ry=0.01,
        energy_steps=500,
        q3_binary="./build/q3",
    )
    # result["dos"]["energies_ry"]  → list of energy grid points
    # result["dos"]["dos"]          → density of states values
    # result["results_path"]        → <outdir>/<prefix>_results.json, which now
    #                                   carries the curve as ESSE's density_of_states record

The curve is also written into the results file of the SCF the workflow ran,
as ESSE's ``density_of_states`` record (in eV) among its ``properties.records``,
so the run's results stay one document. With ``skip_scf=True`` there is no
file, only the *scf_results* passed in, and nothing is written. A results file
of a run made elsewhere (the platform's NSCF unit) gets its record from
:func:`add_density_of_states_to_results`::

    from q3.workflows.dos import add_density_of_states_to_results

    add_density_of_states_to_results("outdir/q3_results.json", broadening_ry=0.01)
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import yaml

from q3.binary import ExecutionPolicy, find_results_json, run_q3
from q3.io.output_writer import density_of_states_record, extract_dos
from q3.io.results.classes import Results


def run_dos_workflow(
    scf_input_path: str | Path,
    *,
    broadening_ry: float | None = None,
    energy_min_ry: float | None = None,
    energy_max_ry: float | None = None,
    energy_steps: int | None = None,
    q3_binary: str | Path | None = None,
    execution_policy: ExecutionPolicy | None = None,
    skip_scf: bool = False,
    scf_results: dict | None = None,
    capture_output: bool = True,
) -> dict:
    """Compute the density of states, and write it into the SCF's results file.

    Parameters
    ----------
    scf_input_path:
        Path to a Q3 YAML input file.  If *skip_scf* is ``False``, the SCF
        is run first; otherwise the binary is not called and *scf_results*
        must be provided.

        When *skip_scf* is ``False``, this file may also carry
        ``control.dos_broadening``/``dos_energy_min``/``dos_energy_max``/
        ``dos_energy_steps`` (the ``calculation: density_of_states`` YAML
        convention every ``examples/density_of_states--*/`` file uses) --
        when the matching keyword argument is not passed explicitly, it
        defaults to whatever this file states. The C++ engine itself never
        reads ``calculation: density_of_states`` directly (see
        ``create_flavor()`` in ``src/layer_4_computation/flavors/factory.hpp``
        -- multi-step workflows are Python-orchestrated by design); this is
        what actually consumes those fields. Ignored when *skip_scf* is
        ``True`` (no file is read in that mode; unpassed arguments keep
        their plain defaults below), matching this parameter's existing
        "not read at all" behavior in that mode.
    broadening_ry:
        Gaussian broadening σ in Rydberg. Defaults to *scf_input_path*'s own
        ``control.dos_broadening`` if present, else 0.01.
    energy_min_ry, energy_max_ry:
        Energy window in Rydberg. Defaults to *scf_input_path*'s own
        ``control.dos_energy_min``/``dos_energy_max`` if present, else ±5σ
        beyond the band edges.
    energy_steps:
        Number of points in the DOS energy grid. Defaults to
        *scf_input_path*'s own ``control.dos_energy_steps`` if present,
        else 1000.
    q3_binary:
        Path to the ``q3`` binary.  Auto-detected when ``None``.
    execution_policy:
        The execution policy every engine run of the workflow starts the
        binary with: ranks, k-point pools, the launcher (see
        :class:`q3.binary.ExecutionPolicy`).  ``None`` runs one process with
        the binary's defaults.
    skip_scf:
        When ``True``, skip the SCF run and use *scf_results* directly.
        Nothing is written then: there is no results file, only the dict.
    scf_results:
        Pre-computed SCF results dict.  Required when *skip_scf* is ``True``.
    capture_output:
        Pass ``False`` to stream binary output to the terminal.

    Returns
    -------
    dict
        Contains:
        - ``"scf_results"`` — dict from SCF run (or the supplied *scf_results*),
          as read before the density of states was added to its file.
        - ``"dos"`` — DOS dict with keys ``energies_ry``, ``dos``,
          ``fermi_energy_ry``.
        - ``"results_path"`` — the SCF's ``<outdir>/<prefix>_results.json``,
          into which the curve was written as ESSE's ``density_of_states``
          record, or ``None`` when *skip_scf* is ``True``.
    """
    if skip_scf:
        if scf_results is None:
            raise ValueError("skip_scf=True requires scf_results to be provided.")
        results, input_control, results_path = scf_results, {}, None
    else:
        results, input_control, results_path = _run_scf(
            Path(scf_input_path).expanduser().resolve(),
            q3_binary=q3_binary,
            execution_policy=execution_policy,
            capture_output=capture_output,
        )
    dos = extract_dos(
        results,
        **_dos_settings(
            input_control,
            broadening_ry=broadening_ry,
            energy_min_ry=energy_min_ry,
            energy_max_ry=energy_max_ry,
            energy_steps=energy_steps,
        ),
    )
    if results_path is not None:
        _write_density_of_states_record(results_path, dos)
    return {"scf_results": results, "dos": dos, "results_path": results_path}


def _scf_config(scf_input_path: Path) -> tuple[dict, dict]:
    """The input of *scf_input_path* as the binary runs it, and its own ``control``.

    The DOS example YAMLs use calculation=density_of_states as a label, but
    the C++ binary only understands self_consistent_field, so the label is
    rewritten. The outdir is made absolute so the binary and
    find_results_json agree regardless of the subprocess working directory.
    The ``control`` returned is the file's own, whose dos_* keys
    :func:`_dos_settings` reads.
    """
    with open(scf_input_path) as file_handle:
        config = yaml.safe_load(file_handle)
    input_control = config.get("control", {})
    if input_control.get("calculation") == "density_of_states":
        config.setdefault("control", {})["calculation"] = "self_consistent_field"
    outdir = input_control.get("outdir", "./output")
    if not Path(outdir).is_absolute():
        config["control"]["outdir"] = str((scf_input_path.parent / outdir).resolve())
    return config, dict(input_control)


def _run_scf(
    scf_input_path: Path,
    *,
    q3_binary: str | Path | None,
    execution_policy: ExecutionPolicy | None,
    capture_output: bool,
) -> tuple[Results, dict, Path]:
    """Run the SCF of *scf_input_path*: its results, its ``control`` and its results file."""
    config, input_control = _scf_config(scf_input_path)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yml", dir=scf_input_path.parent, delete=False
    ) as temporary_file:
        yaml.dump(config, temporary_file, default_flow_style=False)
        effective_input_path = Path(temporary_file.name)
    try:
        results = run_q3(
            effective_input_path,
            q3_binary=q3_binary,
            execution_policy=execution_policy,
            capture_output=capture_output,
        )
        results_path = find_results_json(effective_input_path)
    finally:
        effective_input_path.unlink(missing_ok=True)
    return results, input_control, results_path


def _dos_settings(
    input_control: dict,
    *,
    broadening_ry: float | None,
    energy_min_ry: float | None,
    energy_max_ry: float | None,
    energy_steps: int | None,
) -> dict:
    """The :func:`extract_dos` keywords: each argument passed, else the input's dos_* key."""
    return {
        "broadening_ry": (
            broadening_ry
            if broadening_ry is not None
            else input_control.get("dos_broadening", 0.01)
        ),
        "energy_steps": (
            energy_steps
            if energy_steps is not None
            else input_control.get("dos_energy_steps", 1000)
        ),
        "energy_min_ry": (
            energy_min_ry if energy_min_ry is not None else input_control.get("dos_energy_min")
        ),
        "energy_max_ry": (
            energy_max_ry if energy_max_ry is not None else input_control.get("dos_energy_max")
        ),
    }


def add_density_of_states_to_results(
    results_path: str | Path,
    *,
    broadening_ry: float = 0.01,
    energy_min_ry: float | None = None,
    energy_max_ry: float | None = None,
    energy_steps: int = 1000,
) -> dict:
    """Broaden the eigenvalues of ``<outdir>/<prefix>_results.json`` into its own DOS record.

    For a results file :func:`run_dos_workflow` did not produce itself (the
    platform's NSCF unit, a run made earlier): the curve
    :func:`q3.io.output_writer.extract_dos` computes from the file's
    ``eigenvalues_at_kpoints`` is written back into the same file as ESSE's
    ``density_of_states`` record under ``properties.records``. Returns the record.
    """
    results_path = Path(results_path)
    density_of_states = extract_dos(
        Results.read(results_path),
        energy_min_ry=energy_min_ry,
        energy_max_ry=energy_max_ry,
        energy_steps=energy_steps,
        broadening_ry=broadening_ry,
    )
    return _write_density_of_states_record(results_path, density_of_states)


def _write_density_of_states_record(results_path: Path, density_of_states: dict) -> dict:
    """Write *density_of_states* into *results_path* as ESSE's ``density_of_states`` record.

    A record an earlier call wrote is replaced, so the file carries one; every
    other key of the file is written back as it was read. Returns the record.
    """
    document = json.loads(Path(results_path).read_text())
    record = density_of_states_record(density_of_states)
    records = document["properties"]["records"]
    records[:] = [entry for entry in records if entry.get("name") != "density_of_states"]
    records.append(record)
    Path(results_path).write_text(json.dumps(document, indent=4) + "\n")
    return record
