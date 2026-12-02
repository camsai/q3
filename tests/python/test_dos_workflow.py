"""tests/python/test_dos_workflow.py — the density of states written into a run's results file.

``q3.workflows.dos.run_dos_workflow`` and
``q3.workflows.dos.add_density_of_states_to_results`` broaden the eigenvalues
of ``<outdir>/<prefix>_results.json`` and write the curve back into that file
as ESSE's ``density_of_states`` record, without the q3 binary.
"""

import json
from pathlib import Path

import jsonschema
import pytest
import yaml
from mat3ra.code.constants import Coefficients
from q3.io.output_writer import extract_dos
from q3.io.results.classes import Results
from q3.workflows import dos
from q3.workflows.dos import add_density_of_states_to_results, run_dos_workflow

from helpers import repository_schemas, results_schema

RYDBERG = Coefficients.RYDBERG

_DOCUMENT = {
    "runtime_log": {"flavor": "non_self_consistent_field", "converged": True},
    "properties": {
        "energy_contributions": {},
        "records": [
            {"name": "total_energy", "units": "Ry", "value": -15.85},
            {"name": "total_energy_contributions", "units": "Ry"},
            {"name": "fermi_energy", "units": "Ry", "value": 0.123},
            {
                "name": "eigenvalues_at_kpoints",
                "units": "Ry",
                "values": [
                    {"weight": 1.5, "eigenvalues": [{"energies": [-0.5, -0.3, 0.1, 0.4]}]},
                    {"weight": 0.5, "eigenvalues": [{"energies": [-0.4, -0.2, 0.2, 0.5]}]},
                ],
            },
        ],
    },
}


@pytest.fixture
def results_path(tmp_path):
    """A finished run's results file, as the engine writes it."""
    path = tmp_path / "q3_results.json"
    path.write_text(json.dumps(_DOCUMENT, indent=4) + "\n")
    return path


def _records(path):
    return json.loads(path.read_text())["properties"]["records"]


def test_the_density_of_states_is_written_into_the_results_file(results_path):
    record = add_density_of_states_to_results(results_path, energy_steps=50)
    density = Results.read(results_path).properties.density_of_states
    assert density is not None
    assert density.xAxis.units.value == "eV"
    assert len(density.xDataArray) == 50
    assert [len(series) for series in density.yDataSeries] == [50]
    assert _records(results_path)[-1] == record


def test_the_other_records_are_kept_as_they_were(results_path):
    add_density_of_states_to_results(results_path, energy_steps=10)
    assert _records(results_path)[:-1] == _DOCUMENT["properties"]["records"]
    assert json.loads(results_path.read_text())["runtime_log"] == _DOCUMENT["runtime_log"]


def test_a_second_call_replaces_the_record_rather_than_adding_one(results_path):
    add_density_of_states_to_results(results_path, energy_steps=10)
    add_density_of_states_to_results(results_path, energy_steps=20)
    densities = [entry for entry in _records(results_path) if entry["name"] == "density_of_states"]
    assert len(densities) == 1
    assert len(densities[0]["xDataArray"]) == 20


def test_the_curve_is_the_extracted_one_in_electronvolts(results_path):
    curve = extract_dos(Results.read(results_path), energy_steps=10)
    record = add_density_of_states_to_results(results_path, energy_steps=10)
    assert record["xDataArray"] == pytest.approx(
        [energy * RYDBERG for energy in curve["energies_ry"]]
    )
    assert record["yDataSeries"][0] == pytest.approx([value / RYDBERG for value in curve["dos"]])


def test_the_curve_integrates_to_the_weighted_number_of_states(results_path):
    record = add_density_of_states_to_results(results_path, energy_steps=2000, broadening_ry=0.005)
    energies = record["xDataArray"]
    integral = sum(record["yDataSeries"][0]) * (energies[1] - energies[0])
    assert integral == pytest.approx(4 * 1.5 + 4 * 0.5, rel=0.01)


@pytest.mark.skipif(repository_schemas() is None, reason="mat3ra-esse is not installed")
def test_the_records_validate_against_the_results_schema(results_path):
    add_density_of_states_to_results(results_path, energy_steps=10)
    records_schema = results_schema()["properties"]["properties"]["properties"]["records"]
    jsonschema.Draft7Validator(records_schema).validate(_records(results_path))


def _engine_writing_results(input_path, **_):
    """Stands in for ``run_q3``: writes ``<outdir>/<prefix>_results.json`` as the engine does."""
    control = yaml.safe_load(open(input_path))["control"]
    results_path = Path(control["outdir"]) / f"{control['prefix']}_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(_DOCUMENT, indent=4) + "\n")
    return Results.model_validate(_DOCUMENT)


def test_the_workflow_writes_the_density_of_states_into_the_scfs_results_file(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(dos, "run_q3", _engine_writing_results)
    input_path = tmp_path / "dos.yml"
    input_path.write_text(
        "control:\n  calculation: density_of_states\n  outdir: out\n  prefix: si\n"
    )

    result = run_dos_workflow(input_path, energy_steps=30)

    assert result["results_path"] == tmp_path / "out" / "si_results.json"
    density = Results.read(result["results_path"]).properties.density_of_states
    assert density is not None
    assert len(density.xDataArray) == len(result["dos"]["energies_ry"]) == 30
    assert density.xDataArray[0] == pytest.approx(result["dos"]["energies_ry"][0] * RYDBERG)


def test_the_workflow_writes_nothing_without_a_results_file(tmp_path):
    result = run_dos_workflow(
        tmp_path / "unused.yml",
        skip_scf=True,
        scf_results=Results.model_validate(_DOCUMENT),
        energy_steps=10,
    )
    assert result["results_path"] is None
    assert list(tmp_path.iterdir()) == []
