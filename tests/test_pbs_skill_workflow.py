"""Execute skill examples and scripted agent actions without a live scheduler/LLM."""

import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys

import pytest
from deepagents.backends import LocalShellBackend
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from chemgraph.graphs.deep_agent import construct_deep_agent_graph
from tests.test_deep_agent import _RecordingChatModel, _message_content_text

SKILLS = Path(__file__).resolve().parents[1] / "src/chemgraph/skills"
pytestmark = pytest.mark.skipif(os.name == "nt", reason="PBS uses a POSIX shell")


def example(path, language):
    return (SKILLS / path).read_text().split(f"```{language}\n", 1)[1].split("```", 1)[0]


@pytest.fixture
def job(tmp_path):
    script = (SKILLS / "chemgraph/assets/calculate.py").read_text()
    (tmp_path / "calculate.py").write_text(script)
    (tmp_path / "hydrogen.xyz").write_text("2\nEMT test\nH 0 0 0\nH 0 0 1\n")
    payload = {
        "input_structure_file": str(tmp_path / "hydrogen.xyz"),
        "output_results_file": str(tmp_path / "result.json"),
        "driver": "opt", "calculator": {"calculator_type": "emt"},
    }
    environment = tmp_path / "compute environment's.sh"
    environment.write_text('export CHEMGRAPH_LOG_DIR="$PWD"\n')
    batch = (SKILLS / "pbs-hpc/assets/job.pbs.template").read_text()
    for key, value in {
        "JOB_NAME": "test", "PROJECT": "test", "QUEUE": "debug", "NODES": "1",
        "SYSTEM": "polaris", "WALLTIME": "00:30:00", "FILESYSTEMS": "home:eagle",
        "ENVIRONMENT_SETUP": f"source {shlex.quote(str(environment))}",
        "APPLICATION_LAUNCH_COMMAND": f"exec {shlex.quote(sys.executable)} calculate.py",
    }.items():
        batch = batch.replace("{{" + key + "}}", value)
    (tmp_path / "job.pbs").write_text(batch)
    (tmp_path / "nodes").write_text(socket.gethostname() + "\n")
    env = {**os.environ, "PBS_JOBID": "123.test", "PBS_NODEFILE": str(tmp_path / "nodes"),
           "PBS_O_WORKDIR": str(tmp_path)}
    return payload, env


@pytest.mark.parametrize("outcome", ["opt", "vib", "nonconverged", "missing", "login", "wrong_host"])
def test_documented_calculation_and_batch(job, tmp_path, outcome):
    payload, env = job
    if outcome in {"opt", "vib"}:
        payload["driver"] = outcome
    elif outcome == "nonconverged":
        payload["steps"] = 0
    elif outcome == "missing":
        payload["input_structure_file"] = str(tmp_path / "absent.xyz")
    elif outcome == "login":
        env.pop("PBS_JOBID")
    else:
        (tmp_path / "nodes").write_text("different-compute-host\n")
    (tmp_path / "input.json").write_text(json.dumps(payload))
    result = subprocess.run(
        ["bash", "job.pbs"], cwd=tmp_path, env=env, capture_output=True, text=True,
    )
    expected = 0 if outcome in {"opt", "vib"} else 2 if outcome == "nonconverged" else 1
    assert result.returncode == expected, result.stdout + result.stderr
    output = tmp_path / "result.json"
    if outcome in {"missing", "login", "wrong_host"}:
        assert not output.exists()
    else:
        data = json.loads(output.read_text())
        assert data["success"] and data["converged"] == (outcome != "nonconverged")
        assert isinstance(data["potential_energy"], float)
        assert (tmp_path / "hydrogen_opt.traj").exists()
        if outcome == "vib":
            assert data["vibrational_frequencies"]["frequencies"]
            assert (tmp_path / "frequencies_hydrogen.csv").exists()


@pytest.mark.parametrize("site,select,filesystems,default", [
    ("polaris", "1:system=polaris", "home:eagle:grand", "/grand/catalyst/world-shared/chemgraph/alcf_chemgraph_env"),
    ("crux", "1:system=crux", "home:eagle:grand", "/grand/catalyst/world-shared/chemgraph/crux/alcf_chemgraph_env"),
    ("aurora", "1", "home:flare", "/lus/flare/projects/catalyst/world_shared/chemgraph/alcf_chemgraph_env"),
])
def test_site_template_runs_calculation(job, tmp_path, site, select, filesystems, default):
    payload, env = job
    shared_env = tmp_path / "shared env"
    (shared_env / "bin").mkdir(parents=True)
    (shared_env / "bin/activate").write_text("")
    (shared_env / "bin/python").write_text(f'#!/bin/bash\nexec {shlex.quote(sys.executable)} "$@"\n')
    (shared_env / "bin/python").chmod(0o755)
    batch = (SKILLS / f"pbs-hpc/assets/{site}-chemgraph.pbs.template").read_text()
    assert f"#PBS -l select={select}" in batch.splitlines()
    assert f"#PBS -l filesystems={filesystems}" in batch.splitlines()
    assert f"CHEMGRAPH_ENV={default}" in batch.splitlines()
    for key, value in {"JOB_NAME": "test", "PROJECT": "A", "QUEUE": "debug", "WALLTIME": "00:05:00"}.items():
        batch = batch.replace("{{" + key + "}}", value)
    assert "{{" not in batch
    subprocess.run(["bash", "-n"], input=batch, text=True, check=True)
    batch = batch.replace(default, shlex.quote(str(shared_env)))
    (tmp_path / "job.pbs").write_text(batch)
    (tmp_path / "input.json").write_text(json.dumps(payload))
    result = subprocess.run(["bash", "job.pbs"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads((tmp_path / "result.json").read_text())["success"]


@pytest.fixture
def scheduler(tmp_path):
    qsub = tmp_path / "qsub"
    qsub.write_text("#!/bin/bash\necho called >> calls\necho 123.test\n")
    qsub.chmod(0o755)
    qstat = tmp_path / "qstat"
    qstat.write_text('#!/bin/bash\ntest "$2" = 123.test || exit 1\necho "job_state = Q"\n')
    qstat.chmod(0o755)
    return {"PATH": str(tmp_path) + os.pathsep + os.environ.get("PATH", "")}


@pytest.mark.parametrize("outcome", ["accepted", "uncertain", "empty"])
def test_documented_submission_preserves_evidence(scheduler, tmp_path, outcome):
    (tmp_path / "job.pbs").write_text("#!/bin/bash\ntrue\n")
    if outcome != "accepted":
        (tmp_path / "qsub").write_text(
            "#!/bin/bash\necho called >> calls\n" +
            ("echo connection-lost >&2\nexit 1\n" if outcome == "uncertain" else "exit 0\n")
        )
    command = example("pbs-hpc/SKILL.md", "bash")
    first = subprocess.run(["bash", "-c", command], cwd=tmp_path, env=scheduler, capture_output=True)
    assert (first.returncode == 0) == (outcome == "accepted")
    assert (tmp_path / "submission.started").exists()
    evidence = {p: (tmp_path / p).read_bytes() for p in ("job.id", "qsub.stderr")}
    again = subprocess.run(["bash", "-c", command], cwd=tmp_path, env=scheduler, capture_output=True)
    assert again.returncode != 0
    assert (tmp_path / "calls").read_text().splitlines() == ["called"]
    assert evidence == {p: (tmp_path / p).read_bytes() for p in evidence}


@pytest.mark.parametrize("decision", ["approve", "reject"])
def test_agent_writes_submits_and_new_session_monitors(job, scheduler, tmp_path, decision):
    payload, _ = job

    def call(name, **args):
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": name}])

    def shell(command):
        return f"cd {shlex.quote(str(tmp_path))} && bash -c {shlex.quote(command)}"

    def graph(responses):
        return construct_deep_agent_graph(
            _RecordingChatModel(responses=responses), tools=[], discover_skills=False,
            backend=LocalShellBackend(root_dir=tmp_path, virtual_mode=True,
                                      inherit_env=False, env=scheduler),
        )

    responses = [call("read_file", file_path=f"/chemgraph-skills/{p}") for p in (
        "chemgraph/SKILL.md", "pbs-hpc/SKILL.md", "chemgraph/references/ase-batch.md",
        "chemgraph/assets/calculate.py",
    )]
    # Scripted model writes the example files through the real file tools.
    files = {name: (tmp_path / name).read_text() for name in ("calculate.py", "job.pbs")}
    files["input.json"] = json.dumps(payload)
    for name, content in files.items():
        (tmp_path / name).unlink(missing_ok=True)
        responses.append(call("write_file", file_path=f"/workspace/{name}", content=content))
    responses += [call("execute", command=shell(example("pbs-hpc/SKILL.md", "bash"))),
                  AIMessage(content="Submission reviewed.")]
    agent = graph(responses)
    config = {"configurable": {"thread_id": "submit"}}
    state = agent.invoke({"messages": [HumanMessage(content="Write and submit my PBS calculation.")]}, config)
    for name in files:
        assert state["__interrupt__"] and not (tmp_path / name).exists()
        state = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)
        assert (tmp_path / name).read_text() == files[name]
    assert state["__interrupt__"] and not (tmp_path / "submission.started").exists()
    state = agent.invoke(Command(resume={"decisions": [{"type": decision}]}), config)
    assert "__interrupt__" not in state
    assert (tmp_path / "job.id").exists() == (decision == "approve")
    if decision == "reject":
        assert not (tmp_path / "calls").exists()
        return
    monitor = graph([
        call("read_file", file_path="/workspace/job.id"),
        call("execute", command=shell('qstat -f "$(cat job.id)"')),
        AIMessage(content="Job remains queued."),
    ])
    config = {"configurable": {"thread_id": "fresh-session"}}
    state = monitor.invoke({"messages": [HumanMessage(content="Inspect my existing job; do not resubmit.")]}, config)
    assert state["__interrupt__"]
    state = monitor.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)
    assert "__interrupt__" not in state
    outputs = "\n".join(_message_content_text(m) for m in state["messages"] if m.type == "tool")
    assert "123.test" in outputs and "job_state = Q" in outputs
    assert (tmp_path / "calls").read_text().splitlines() == ["called"]


@pytest.mark.parametrize("preparation", ["success", "invalid", "reject", "reject_read"])
def test_local_water_preparation_to_batch_result(job, scheduler, tmp_path, preparation):
    from ase.io import read
    from chemgraph.registry import ToolRegistry
    from chemgraph.schemas.ase_input import ASEInputSchema
    from tests.test_registry_middleware import call

    payload, env = job
    payload["driver"] = "energy"
    water = tmp_path / "water.xyz"
    # This fake scheduler executes the real batch example with a fake allocation.
    (tmp_path / "qsub").write_text(
        '#!/bin/bash\necho called >> calls\nbash "$1" > batch.stdout 2>&1 || exit $?\necho 123.test\n'
    )
    (tmp_path / "qstat").write_text('#!/bin/bash\necho "job_state = F"\n')
    scheduler = {**env, **scheduler}
    catalog = ToolRegistry()
    registry = ToolRegistry(catalog.get_spec(name) for name in (
        "smiles_to_coordinate_file", "file_to_atomsdata",
    ))

    class WaterModel(_RecordingChatModel):
        def _generate(self, messages, *args, **kwargs):
            next_response = self.responses[self.response_index]
            # Fill the downstream input from the actual returned artifact path.
            if next_response.tool_calls and next_response.tool_calls[0]["name"] == "write_file":
                artifact = next(
                    json.loads(m.content) for m in reversed(messages)
                    if m.type == "tool" and m.name == "smiles_to_coordinate_file"
                )
                params = ASEInputSchema.model_validate({**payload, "input_structure_file": artifact["path"]})
                next_response.tool_calls[0]["args"]["content"] = params.model_dump_json()
            return super()._generate(messages, *args, **kwargs)

    def shell(command):
        return f"cd {shlex.quote(str(tmp_path))} && bash -c {shlex.quote(command)}"
    responses = [
        call("read_file", file_path="/chemgraph-skills/chemgraph/references/structure-preparation.md"),
        call("load_tools", names=["smiles_to_coordinate_file", "file_to_atomsdata"]),
        call("smiles_to_coordinate_file", smiles="invalid!" if preparation == "invalid" else "O", output_file=str(water)),
    ]
    if preparation != "reject":
        responses.append(call("file_to_atomsdata", fname=str(water)))
    if preparation not in {"reject", "reject_read"}:
        responses += [
            call("write_file", file_path="/workspace/input.json", content=""),
            call("execute", command=shell(example("pbs-hpc/SKILL.md", "bash"))),
        ]
    responses.append(AIMessage(content="Done."))
    agent = construct_deep_agent_graph(
        WaterModel(responses=responses), tool_registry=registry, discover_skills=False,
        backend=LocalShellBackend(root_dir=tmp_path, virtual_mode=True, inherit_env=False, env=scheduler),
    )
    config = {"configurable": {"thread_id": "prepare-water"}}
    state = agent.invoke({"messages": [HumanMessage(content="Prepare water locally and run ASE through PBS.")]}, config)
    assert state["__interrupt__"] and not water.exists()
    assert state["__interrupt__"][0].value["action_requests"][0]["name"] == "smiles_to_coordinate_file"
    resume = Command(resume={"decisions": [{"type": "reject" if preparation == "reject" else "approve"}]})
    if preparation == "invalid":
        with pytest.raises(ValueError, match="Invalid SMILES"):
            agent.invoke(resume, config)
        assert not (tmp_path / "calls").exists()
        return
    state = agent.invoke(resume, config)
    if preparation == "reject":
        assert not water.exists() and not (tmp_path / "calls").exists()
        return
    assert read(water).get_chemical_formula() == "H2O"
    assert state["__interrupt__"][0].value["action_requests"][0]["name"] == "file_to_atomsdata"
    assert not any(m.type == "tool" and m.name == "file_to_atomsdata" for m in state["messages"])
    assert not (tmp_path / "input.json").exists() and not (tmp_path / "calls").exists()
    read_decision = "reject" if preparation == "reject_read" else "approve"
    state = agent.invoke(Command(resume={"decisions": [{"type": read_decision}]}), config)
    if preparation == "reject_read":
        assert "__interrupt__" not in state
        assert not (tmp_path / "input.json").exists() and not (tmp_path / "calls").exists()
        result = next(m for m in state["messages"] if m.type == "tool" and m.name == "file_to_atomsdata")
        assert result.status == "error"
        return
    assert state["__interrupt__"] and not (tmp_path / "input.json").exists()
    assert state["__interrupt__"][0].value["action_requests"][0]["name"] == "write_file"
    state = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)
    assert json.loads((tmp_path / "input.json").read_text())["input_structure_file"] == str(water)
    assert state["__interrupt__"] and not (tmp_path / "calls").exists()
    assert state["__interrupt__"][0].value["action_requests"][0]["name"] == "execute"
    state = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)
    assert "__interrupt__" not in state
    assert (tmp_path / "job.id").read_text().strip() == "123.test"
    data = json.loads((tmp_path / "result.json").read_text())
    assert data["success"] and isinstance(data["potential_energy"], float)
    monitor = construct_deep_agent_graph(
        _RecordingChatModel(responses=[
            call("read_file", file_path="/workspace/job.id"),
            call("execute", command=shell('qstat -xf "$(cat job.id)"')),
            call("read_file", file_path="/workspace/result.json"), AIMessage(content="Completed."),
        ]), discover_skills=False,
        backend=LocalShellBackend(root_dir=tmp_path, virtual_mode=True, inherit_env=False, env=scheduler),
    )
    config = {"configurable": {"thread_id": "monitor-water"}}
    state = monitor.invoke({"messages": [HumanMessage(content="Inspect the saved job and results.")]}, config)
    state = monitor.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)
    assert "__interrupt__" not in state
    assert (tmp_path / "calls").read_text().splitlines() == ["called"]
    assert any("potential_energy" in m.content for m in state["messages"] if m.type == "tool")
