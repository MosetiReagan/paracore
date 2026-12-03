"""Resource admission must respect mounted controllers and every visible ancestor."""

from pathlib import Path

from local_ai_worker.resources import _cgroup_memory


def _group(path: Path, unified: bool, limit: str, used: int) -> None:
    path.mkdir(parents=True, exist_ok=True)
    names = (
        ("memory.max", "memory.current")
        if unified
        else ("memory.limit_in_bytes", "memory.usage_in_bytes")
    )
    (path / names[0]).write_text(limit)
    (path / names[1]).write_text(str(used))


def test_nested_v2_uses_mount_root_and_ancestor_headroom(tmp_path):
    mount = tmp_path / "mounted memory"
    _group(mount, True, "1000", 950)
    _group(mount / "job", True, "800", 200)
    escaped = str(mount).replace(" ", "\\040")
    observed = _cgroup_memory(
        "0::/tenant/job\n", f"1 0 0:1 /tenant {escaped} rw - cgroup2 none rw\n"
    )
    assert observed == [600, 50]


def test_v1_controller_and_unlimited_ancestor(tmp_path):
    mount = tmp_path / "memory"
    _group(mount, False, str(2**63 - 4096), 100)
    _group(mount / "job", False, "400", 450)
    assert _cgroup_memory(
        "2:cpu,cpuacct:/other\n3:memory:/job\n",
        f"1 0 0:1 / {mount} rw - cgroup memory rw,memory\n",
    ) == [0]


def test_namespaced_root_and_traversal_membership(tmp_path):
    _group(tmp_path, True, "700", 200)
    mountinfo = f"1 0 0:1 /host/container {tmp_path} rw - cgroup2 none rw\n"
    assert _cgroup_memory("0::/\n", mountinfo) == [500]
    assert _cgroup_memory("0::/../../escape\n", mountinfo) == []


def test_hybrid_mounts_combine_limits(tmp_path):
    v1, v2 = tmp_path / "v1", tmp_path / "v2"
    _group(v1, False, "400", 100)
    _group(v2, True, "1000", 600)
    assert sorted(
        _cgroup_memory(
            "0::/\n2:memory:/\n",
            f"1 0 0:1 / {v1} rw - cgroup memory rw,memory\n2 0 0:2 / {v2} rw - cgroup2 none rw\n",
        )
    ) == [300, 400]
