"""Cold verification of two-VM Gloo with pinned SSH and exact checkpoint recovery."""
from pathlib import Path
import hashlib
import json
import shlex
import socket
import subprocess
import sys
import tarfile
import time

machine, source, scratch, port = sys.argv[1:]
source = Path(source)
scratch = Path(scratch)
port = int(port)
sys.path.insert(0, str(source / "tests/e2e"))
from verify_cli import Cli, create_corpus, dataset_spec, interrupt_after_checkpoint, model_spec, train_spec

peer, remote_interface = (scratch / "network").read_text().split()
route = json.loads(subprocess.check_output(["ip", "-j", "-4", "route", "get", peer], text=True))[0]
local_ip, local_interface = route["prefsrc"], route["dev"]
remote_base = "/home/boxd/independent-audit/rust-ssh"
remote_workspace = f"{remote_base}/workspace"
remote_source = "/home/boxd/independent-audit/source"
repo = Path.cwd()


def call(command):
    printable = [str(arg) for arg in command]
    print("$ " + shlex.join(printable), flush=True)
    return subprocess.run(printable, check=True, text=True, capture_output=True, timeout=120).stdout


def remote(*args):
    return call(["boxd", "machine", "exec", machine, "--", *args])


def copied(path, name):
    call(["boxd", "machine", "cp", path, f"{machine}:{remote_base}/{name}"])


def tar_to_peer(path, name):
    archive = scratch / name
    with tarfile.open(archive, "w") as output:
        output.add(leader.workspace / path, arcname=path)
    copied(archive, name)
    remote("tar", "-C", remote_workspace, "-xf", f"{remote_base}/{name}")


def endpoint():
    with socket.socket() as listener:
        listener.bind((local_ip, 0))
        return listener.getsockname()[1]


def command(spec):
    document = {
        "version": 1,
        "master_addr": local_ip,
        "master_port": endpoint(),
        "timeout_seconds": 25,
        "spec": spec,
        "workers": [
            {"kind": "local", "workspace": str(leader.workspace), "python": str(leader.python), "threads": 1, "interface": local_interface},
            {"kind": "ssh", "host": peer, "port": port, "user": "boxd", "identity_file": str(scratch / "client"), "known_hosts": str(scratch / "known_hosts"), "executable": f"{remote_source}/target/release/local-ai", "workspace": remote_workspace, "python": f"{remote_source}/.venv/bin/python", "threads": 1, "interface": remote_interface},
        ],
    }
    config = scratch / f"inventory-{spec['output'].split('/')[-1]}-{spec.get('resume', False)}.json"
    config.write_text(json.dumps(document))
    return [leader.binary, "distributed", "run", "--config", config]


def run(argv):
    started = time.monotonic()
    result = json.loads(call(argv))
    assert result["world_size"] == 2
    rank0, rank1 = result["ranks"]
    assert rank0["rank"] == 0 and rank1["rank"] == 1
    assert rank0["steps"] == rank1["steps"] == 72
    assert rank0["tokens"] == rank1["tokens"] and rank0["loss"] == rank1["loss"]
    assert "model" not in rank1 and "checkpoint" not in rank1
    print(json.dumps({"elapsed_seconds": time.monotonic() - started, "result": result}), flush=True)
    return rank0, time.monotonic() - started


def stop_remote(_):
    print(remote("python3", f"{remote_base}/stop_rank.py", remote_workspace).strip(), flush=True)


def model_digest(result):
    return hashlib.file_digest((leader.workspace / result["model"] / "model.safetensors").open("rb"), "sha256").hexdigest()


leader = Cli(source / "target/debug/local-ai", source / ".venv/bin/python", scratch / "leader")
leader.workspace.mkdir()
create_corpus(leader.workspace)
print("Preparing four fixture formats through actual local Python worker.", flush=True)
dataset = leader.run("prepare_dataset", dataset_spec())
model_params = model_spec(dataset["manifest"], "models/seeded")
model_params["config"].update({"d_model": 48, "d_ff": 96})
model = leader.run("create_model", model_params)["model"]
tar_to_peer("datasets", "datasets.tar")
tar_to_peer("models", "models.tar")
copied(repo / "audit/evidence/rust/stop_rank.py", "stop_rank.py")
local_boot = hashlib.sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes().strip()).hexdigest()
peer_boot = hashlib.sha256(remote("cat", "/proc/sys/kernel/random/boot_id").encode().strip()).hexdigest()
assert local_boot != peer_boot
print(json.dumps({"separate_boots": [local_boot, peer_boot], "private_interfaces": [local_interface, remote_interface]}), flush=True)
spec = train_spec(model, "runs/two-vm-baseline")
spec.update({"batch_size": 4, "grad_accum": 2, "steps": 72, "checkpoint_every": 1})
baseline, distributed_wall = run(command(spec))
interrupted = {**spec, "output": "runs/two-vm-interrupted"}
interrupted_cmd = command(interrupted)
print("$ " + shlex.join(str(arg) for arg in interrupted_cmd), flush=True)
checkpoint, diagnostics = interrupt_after_checkpoint(interrupted_cmd, leader.workspace, interrupted["steps"], stop_remote)
print("Checkpoint before remote signal:", checkpoint)
print("Coordinator tail:", "\n".join(diagnostics.splitlines()[-5:]))
assert not (leader.workspace / interrupted["output"] / "model").exists()
tar_to_peer(interrupted["output"], "resume.tar")
resumed, _ = run(command({**interrupted, "resume": True}))
assert resumed["loss"] == baseline["loss"] and resumed["tokens"] == baseline["tokens"]
before = model_digest(baseline)
after = model_digest(resumed)
assert before == after
print(json.dumps({"sha256_uninterrupted": before, "sha256_resumed": after, "weights_equal": True, "reference_loss": baseline["loss"], "resumed_loss": resumed["loss"]}), flush=True)

single_spec = {**spec, "output": "runs/single-reference", "batch_size": 8}
started = time.monotonic()
single = leader.run("train", single_spec)
single_wall = time.monotonic() - started
assert single["steps"] == baseline["steps"] and single["tokens"] == baseline["tokens"]
print(json.dumps({"equivalent_single_rank": single, "single_wall_seconds": single_wall, "two_vm_wall_seconds": distributed_wall, "wall_speedup": single_wall / distributed_wall, "wall_efficiency": single_wall / distributed_wall / 2, "update_efficiency": baseline["tokens_per_second"] / single["tokens_per_second"] / 2}), flush=True)
