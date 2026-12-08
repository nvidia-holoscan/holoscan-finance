# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Thor launcher checks without Docker, hugepages or NIC mutations.

The launchers' dry runs print every docker command; fake ``docker`` executables record what a
real run would do. The receiver runs the application with the canonical ingest names
(``daqiri-host``, ``gpudirect``) and the ``--nic-*`` flags, the preflight gets the mode, other
spellings are refused, teardown restores the settings recorded in the receiver's labels, and no
docker command shares the host IPC namespace (a root Holoscan 5 process with ``--ipc=host``
leaves a root-owned shared-memory file that breaks later non-root runs).
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from urllib.error import URLError

import pytest

REPO = Path(__file__).resolve().parents[3]
DEPLOY = REPO / "deploy/igx_thor"
spec = importlib.util.spec_from_file_location("preflight", DEPLOY / "preflight.py")
preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)

HOST_IPC = re.compile(r"--ipc(=|\s+)host\b")


def launch(*args: str, **overrides: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(DEPLOY / "igx_run.sh"), *args],
        env={**os.environ, "LOOPBACK": "0", "START_FEED": "0", **overrides},
        text=True,
        capture_output=True,
    )


def dry_run(**overrides: str) -> list[list[str]]:
    result = launch("--dry-run", **overrides)
    assert result.returncode == 0, result.stderr
    # Keep docker/python3 commands; drops shell-function echoes such as gpu_pm_set.
    return [
        shlex.split(line)
        for line in result.stdout.splitlines()
        if line.startswith(("docker ", "python3 "))
    ]


def receiver_of(commands: list[list[str]]) -> list[str]:
    return next(c for c in commands if "--name" in c and "fin-equities-receiver" in c)


def preflight_of(commands: list[list[str]]) -> list[str]:
    return next(c for c in commands if "check" in c and "deploy/igx_thor/preflight.py" in c)


def option(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_external_receiver_runs_the_app_without_local_sender_or_loopback():
    commands = dry_run(NIC_PCIE="0000:81:00.0", GPU_UUID="GPU-test", WEB_PORT="8091")
    receiver = receiver_of(commands)
    app = receiver.index("examples/equity_analytics/equity_analytics.py")
    assert receiver[app - 1] == "deploy/igx_thor/run_python.sh"
    assert option(receiver, "--ingest") == "daqiri-host"
    assert option(receiver, "--nic-pcie") == "0000:81:00.0"
    assert option(receiver, "--nic-master-core") == "3" and option(receiver, "--nic-rx-core") == "9"
    assert "CUDA_VISIBLE_DEVICES=GPU-test" in receiver
    assert "CUDA_DEVICE_ORDER=PCI_BUS_ID" in receiver
    assert "hf.ingest=daqiri-host" in receiver
    assert len(commands) == 3  # dependency check, receiver, HTTP readiness gate
    assert option(commands[-1], "--url") == "http://127.0.0.1:8091"


def test_gpudirect_receiver_gets_the_mode_and_a_persistent_kernel_cache(tmp_path):
    cache = tmp_path / "kernels"
    commands = dry_run(INGEST="gpudirect", GPU_UUID="GPU-test", KERNEL_CACHE_DIR=str(cache))
    receiver = receiver_of(commands)
    assert option(receiver, "--ingest") == "gpudirect"
    assert f"type=bind,src={cache},dst=/kernel-cache" in receiver
    assert option(receiver, "--nic-drain-core") == "10"
    assert "CUPY_CACHE_DIR=/kernel-cache" in receiver
    assert "hf.ingest=gpudirect" in receiver


@pytest.mark.parametrize(("ingest", "core"), [("daqiri-host", "10"), ("gpudirect", "-1")])
def test_the_drain_core_is_passed_only_to_a_pinned_gpudirect_drain(ingest, core):
    receiver = receiver_of(dry_run(INGEST=ingest, NIC_DRAIN_CORE=core))
    assert "--nic-drain-core" not in receiver


@pytest.mark.parametrize("ingest", ["daqiri-host", "gpudirect"])
def test_preflight_checks_the_selected_mode(ingest):
    check = preflight_of(dry_run(INGEST=ingest, NIC_PCIE="0000:81:00.0"))
    assert option(check, "--ingest") == ingest
    assert option(check, "--pcie") == "0000:81:00.0"


@pytest.mark.parametrize("ingest", ["sockets", "udp", "replay", "gpu-direct"])
def test_ingest_mode_is_validated(ingest):
    result = launch("--dry-run", INGEST=ingest)
    assert result.returncode != 0
    assert "INGEST must be daqiri-host or gpudirect" in result.stderr


def test_fault_injection_is_never_inherited_from_the_callers_shell(monkeypatch):
    monkeypatch.delenv("FAULT_INJECTION", raising=False)  # the default, whatever this shell exports
    receiver = receiver_of(dry_run(HOLOSCAN_FINANCE_FAULTS="1"))
    assert not [a for a in receiver if a.startswith("HOLOSCAN_FINANCE_FAULTS")]
    result = launch("--dry-run", FAULT_INJECTION="1")
    assert result.returncode == 0, result.stderr
    assert "HOLOSCAN_FINANCE_FAULTS=1" in result.stdout and "WARNING" in result.stderr


def test_fault_injection_reaches_only_the_receiver():
    commands = dry_run(FAULT_INJECTION="1")
    assert "HOLOSCAN_FINANCE_FAULTS=1" in receiver_of(commands)
    assert not [a for a in preflight_of(commands) if a.startswith("HOLOSCAN_FINANCE_FAULTS")]


@pytest.mark.parametrize("value", ["true", "yes", "2", "on"])
def test_fault_injection_switch_is_validated(value):
    """A misspelt switch must not start a fault-injection run without the endpoint."""
    result = launch("--dry-run", FAULT_INJECTION=value)
    assert result.returncode != 0 and result.stdout == ""
    assert "FAULT_INJECTION must be 0 or 1" in result.stderr


def test_no_container_shares_the_host_ipc_namespace():
    commands = dry_run(LOOPBACK="1", START_FEED="1", INGEST="gpudirect")
    docker = [c for c in commands if c[0] == "docker"]
    assert docker and not [c for c in docker if HOST_IPC.search(shlex.join(c))]
    assert "--shm-size=4g" in receiver_of(commands)
    # The scripts that are not dry-run here (sweep.sh, capture.sh) are checked as text.
    for script in sorted(DEPLOY.rglob("*.sh")):
        assert not HOST_IPC.search(script.read_text()), script


@pytest.fixture
def fullday(tmp_path) -> dict[str, str]:
    pcap = tmp_path / "day.pcap"
    pcap.write_bytes(b"")
    tools = tmp_path / "tcpreplay"
    tools.mkdir()
    (tools / "tcpreplay").write_text("#!/bin/sh\n")
    (tools / "tcpreplay").chmod(0o755)
    return {"FULLDAY_PCAP": str(pcap), "FULLDAY_BASE_PORT": "45000", "TCPREPLAY_DIR": str(tools)}


def test_fullday_button_runs_the_replay_controller_with_gpudirect(fullday):
    commands = dry_run(INGEST="gpudirect", **fullday)
    receiver = receiver_of(commands)
    assert option(receiver, "--replay-control") == "http://127.0.0.1:8095"
    controller = next(
        c for c in commands if "--privileged" in c and "replay_control.py" in " ".join(c)
    )
    assert option(controller, "--base-port") == "45000"


def test_fullday_button_is_refused_without_gpudirect(fullday):
    result = launch("--dry-run", INGEST="daqiri-host", **fullday)
    assert result.returncode != 0 and "the full-day button needs INGEST=gpudirect" in result.stderr


def test_local_sender_uses_prepared_quote_preserving_tape_and_quotes_path():
    commands = dry_run(
        START_FEED="1",
        FEED_HOST="10.0.0.2",
        TAPE_DIR="/synthetic tape/day one",
        UDP_PORT="27500",
        SPEED="0",
        RATE="12000",
    )
    sender = commands[-1]
    assert option(sender, "-m") == "holoscan_finance.tools.replay_sender"
    assert "--runtime=nvidia" not in sender  # the CPU-only tools never import the SDK
    assert "type=bind,src=/synthetic tape/day one,dst=/data/tape,readonly" in sender
    assert option(sender, "--data") == "/data/tape"
    assert option(sender, "--port") == "27500"
    assert option(sender, "--loops") == "0"
    gate = commands[-2]
    assert option(gate, "--speed") == "0"
    assert option(gate, "--rate") == "12000"


def test_loopback_order_is_receiver_then_readiness_then_nic_then_sender():
    result = launch("--dry-run", LOOPBACK="1", START_FEED="1")
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert out.index("equity_analytics.py") < out.index("preflight.py wait")
    assert out.index("preflight.py wait") < out.index("--privileged")
    assert out.index("--privileged") < out.index("holoscan_finance.tools.replay_sender")
    assert "--host 192.168.100.2" in out


@pytest.mark.parametrize("image_path", ["", "/usr/lib/python3.12/site-packages"])
def test_run_python_appends_the_checkout_and_keeps_the_image_path(image_path):
    result = subprocess.run(
        ["bash", str(DEPLOY / "run_python.sh"), "-c", "import os; print(os.environ['PYTHONPATH'])"],
        env={**os.environ, "PYTHONPATH": image_path, "HOLOSCAN_FINANCE_REPO": "/repo"},
        text=True,
        capture_output=True,
        check=True,
    )
    expected = f"{image_path}:/repo/python" if image_path else "/repo/python"
    assert result.stdout.strip() == expected


def preflight_fakes(require_daqiri) -> dict[str, ModuleType]:
    """Stand-ins for everything ``check`` imports that a CPU-only test host lacks."""
    fakes = {}
    for name in ("cupy", "scipy", "threadpoolctl", "fastapi", "uvicorn"):
        fakes[name] = ModuleType(name)
    fakes["cupy"].cuda = SimpleNamespace(runtime=SimpleNamespace(getDeviceCount=lambda: 1))
    sdk = fakes["holoscan"] = ModuleType("holoscan")
    sdk.compile = lambda *args, **kwargs: None
    for name in ("operators.gpu_sbe_source", "dashboard.server", "ingest.daqiri"):
        fakes[f"holoscan_finance.{name}"] = ModuleType(f"holoscan_finance.{name}")
    fakes["holoscan_finance.ingest.daqiri"].require_daqiri = require_daqiri
    return fakes


@pytest.mark.parametrize("ingest, gpu", [("daqiri-host", False), ("gpudirect", True)])
def test_preflight_requires_the_daqiri_bindings_of_the_mode(monkeypatch, ingest, gpu):
    calls = []
    for name, module in preflight_fakes(lambda *, gpu: calls.append(gpu)).items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("HOLOSCAN_FINANCE_REPO", str(REPO))
    args = SimpleNamespace(ingest=ingest, pcie="ffff:ff:1f.7", master_core=3, rx_core=9)
    # Everything up to the hardware checks passes; no NIC exists at that PCIe address.
    with pytest.raises(RuntimeError, match="no Mellanox/NVIDIA network device"):
        preflight.check(args)
    assert calls == [gpu]


def test_preflight_rejects_a_holoscan_without_compile(monkeypatch):
    for name, module in preflight_fakes(lambda *, gpu: None).items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "holoscan", ModuleType("holoscan"))
    args = SimpleNamespace(ingest="gpudirect", pcie="ffff:ff:1f.7", master_core=3, rx_core=9)
    with pytest.raises(RuntimeError, match="no holoscan.compile"):
        preflight.check(args)


def response(payload):
    return io.BytesIO(json.dumps(payload).encode())


@pytest.mark.parametrize("ingest", ["daqiri-host", "gpudirect"])
def test_readiness_waits_for_the_nic_receiver_and_updates_real_feed_controls(monkeypatch, ingest):
    states = iter(
        [
            {"graph_status": "running", "network": {"ingest": "udp", "ready": True}},
            {"graph_status": "running", "network": {"ingest": ingest, "ready": False}},
            {"graph_status": "running", "network": {"ingest": ingest, "ready": True}},
        ]
    )
    posted = []

    def open_url(request, **kwargs):
        if isinstance(request, str):
            return response(next(states))
        posted.append(json.loads(request.data))
        return response(posted[-1])

    monkeypatch.setattr(preflight, "urlopen", open_url)
    monkeypatch.setattr(preflight.time, "sleep", lambda _: None)
    preflight.wait_ready(SimpleNamespace(url="http://test", timeout=1, speed=0, rate=12000))
    assert posted == [{"speed": 0, "rate": 12000}]


@pytest.mark.parametrize(
    "state",
    [
        {"graph_status": "stopped", "error": "init failed"},
        {"graph_status": "running", "network": {"error": "DAQIRI RX failed"}},
    ],
)
def test_readiness_fails_on_graph_or_drain_error(monkeypatch, state):
    monkeypatch.setattr(preflight, "urlopen", lambda *a, **k: response(state))
    with pytest.raises(RuntimeError, match="failed"):
        preflight.wait_ready(SimpleNamespace(url="http://test", timeout=1, speed=3, rate=5000))


def test_unreachable_receiver_times_out(monkeypatch):
    def unavailable(*args, **kwargs):
        raise URLError("connection refused")

    monkeypatch.setattr(preflight, "urlopen", unavailable)
    with pytest.raises(RuntimeError, match="did not become ready"):
        preflight.wait_ready(SimpleNamespace(url="http://test", timeout=0.01, speed=3, rate=5000))


@pytest.fixture
def mock_docker(tmp_path):
    path = tmp_path / "docker"
    path.write_text("""#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
with open(os.environ["DOCKER_CALLS"], "a") as f:
    f.write(json.dumps(args) + "\\n")
if args[:2] == ["container", "inspect"]:
    sys.exit(0 if os.environ.get("EXISTING") else 1)
if "check" in args:
    sys.exit(1)
sys.exit(0)
""")
    path.chmod(0o755)
    log = tmp_path / "calls.jsonl"
    env = {
        **os.environ,
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "DOCKER_CALLS": str(log),
        "LOOPBACK": "0",
        "START_FEED": "0",
    }
    return env, log


def test_sweep_refuses_unknown_modes_before_touching_docker(mock_docker, tmp_path):
    env, log = mock_docker
    env.update(
        BASE_PCAP=str(tmp_path / "base.pcap"),
        BASE_PORT="45000",
        TCPREPLAY_DIR=str(tmp_path),
        TAPE_DIR=str(tmp_path),
        KERNEL_CACHE_DIR=str(tmp_path / "kernels"),
        MODES="gpudirect gpu",
    )
    result = subprocess.run(
        ["bash", str(DEPLOY / "gpu_ingest_bench/sweep.sh")], env=env, capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "MODES takes gpudirect, daqiri-host or udp, not gpu" in result.stderr
    assert not log.exists()


@pytest.mark.parametrize("existing", [False, True])
def test_failed_preflight_or_name_collision_never_starts_or_removes_containers(
    mock_docker, existing
):
    env, log = mock_docker
    if existing:
        env["EXISTING"] = "1"
    result = subprocess.run(["bash", str(DEPLOY / "igx_run.sh")], env=env, capture_output=True)
    assert result.returncode != 0
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert not any("--name" in call or call[0] in ("rm", "stop") for call in calls)


def test_readiness_failure_rolls_back_only_created_receiver(tmp_path):
    """Exercise the actual shell trap/teardown, with an unavailable HTTP receiver."""
    log = tmp_path / "calls.jsonl"
    state = tmp_path / "container.json"
    docker = tmp_path / "docker"
    docker.write_text("""#!/usr/bin/python3
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
state = Path(os.environ["CONTAINER_STATE"])
with open(os.environ["DOCKER_CALLS"], "a") as f:
    f.write(json.dumps(args) + "\\n")
if args[:2] == ["container", "inspect"]:
    sys.exit(0 if state.exists() and args[-1] == "fin-equities-receiver" else 1)
if args[0] == "run" and "--name" in args:
    labels = dict(args[i+1].split("=", 1) for i, a in enumerate(args) if a == "--label")
    state.write_text(json.dumps(labels))
if args[0] == "inspect":
    fmt = args[args.index("--format") + 1]
    if fmt == "{{.Config.Image}}":
        print("holoscan-finance:hsdk5-daqiri")
    else:
        print(json.loads(state.read_text()).get(fmt.split('"')[1], ""))
if args[0] == "rm":
    state.unlink()
sys.exit(0)
""")
    docker.chmod(0o755)
    # READY_TIMEOUT=0: the readiness gate gives up before any HTTP call.
    result = subprocess.run(
        ["bash", str(DEPLOY / "igx_run.sh")],
        env={
            **os.environ,
            "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
            "DOCKER_CALLS": str(log),
            "CONTAINER_STATE": str(state),
            "LOOPBACK": "0",
            "START_FEED": "0",
            "READY_TIMEOUT": "0",
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "did not become ready" in result.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert [c for c in calls if c[0] == "stop"] == [
        ["stop", "--time", "15", "fin-equities-receiver"]
    ]
    assert [c for c in calls if c[0] == "rm"] == [["rm", "fin-equities-receiver"]]
    assert not state.exists()
    assert not any(
        "--privileged" in c or "holoscan_finance.tools.replay_sender" in " ".join(c) for c in calls
    )


@pytest.mark.parametrize("owner", ["holoscan-finance", "another-application"])
def test_teardown_uses_recorded_nic_settings_and_refuses_unrelated_containers(tmp_path, owner):
    log = tmp_path / "calls.jsonl"
    labels = {
        "com.nvidia.holoscan-finance.demo": owner,
        "hf.loopback": "1",
        "hf.nm-managed": "yes",
        "hf.feed": "saved-feed",
        "hf.pcie": "0000:82:00.0",
        "hf.nic": "saved-nic",
        "hf.cidr": "10.20.0.1/24",
        "hf.peer": "10.20.0.2",
        "hf.mst-image": "saved-mst:image",
        "hf.link-up": "0",
        "hf.replay": "saved-replay",
        "hf.irq-banned": "1,5",
        "hf.gpu-pm": "0000:01:00.0",
        "hf.fwupd-timer": "active",
    }
    docker = tmp_path / "docker"
    docker.write_text("""#!/usr/bin/python3
import json, os, sys
args = sys.argv[1:]
with open(os.environ["DOCKER_CALLS"], "a") as f:
    f.write(json.dumps(args) + "\\n")
if args[0] == "inspect":
    fmt = args[args.index("--format") + 1]
    if fmt == "{{.Config.Image}}":
        print("saved-app:image")
    else:  # like docker's index: a missing label prints an empty line
        print(json.loads(os.environ["SAVED_LABELS"]).get(fmt.split('"')[1], ""))
sys.exit(0)
""")
    docker.chmod(0o755)
    result = subprocess.run(
        ["bash", str(DEPLOY / "igx_down.sh")],
        env={
            **os.environ,
            "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
            "DOCKER_CALLS": str(log),
            "SAVED_LABELS": json.dumps(labels),
            "NIC_PCIE": "wrong-current-pcie",
            "NIC_NAME": "wrong-current-nic",
            "APP_NAME": "saved-app",
        },
        capture_output=True,
        text=True,
    )
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    if owner != "holoscan-finance":
        assert result.returncode != 0
        assert not any(c[0] in ("run", "rm", "stop") for c in calls)
        return
    assert result.returncode == 0, result.stderr
    mutations = [c for c in calls if c[0] in ("run", "rm", "stop")]
    assert mutations[0] == ["rm", "-f", "saved-feed"]
    assert mutations[1] == ["rm", "-f", "saved-replay"]
    assert mutations[2] == ["stop", "--time", "15", "saved-app"]
    cleanup = mutations[3]
    assert "saved-mst:image" in cleanup
    assert cleanup[-8:] == [
        "nic-loopback",
        "down",
        "0000:82:00.0",
        "saved-nic",
        "10.20.0.1/24",
        "10.20.0.2",
        "0",
        "yes",
    ]
    irq, gpu_pm = mutations[4], mutations[5]
    assert "--privileged" in irq and "--pid=host" in irq and "saved-app:image" in irq
    assert irq[-3:] == ["/irq_isolate.py", "set", "1,5"]
    assert "--privileged" in gpu_pm and "saved-app:image" in gpu_pm
    assert gpu_pm[-2:] == ["auto", "0000:01:00.0"]
    fwupd = mutations[6]
    assert "--privileged" in fwupd and "saved-app:image" in fwupd
    assert fwupd[-3:] == ["systemctl", "start", "fwupd-refresh.timer"]
    assert mutations[7] == ["rm", "saved-app"]


def test_receiver_dockerfile_verifies_what_it_downloads():
    # The DPDK tarball is hashed before it is unpacked and the DOCA signing key is checked
    # against its fingerprint before it becomes the apt keyring: neither is piped straight into
    # tar or gpg (a TLS-only download let a compromised mirror inject code into the receiver).
    text = (DEPLOY / "Dockerfile").read_text()
    assert re.search(r"^ARG DPDK_SHA256=[0-9a-f]{64}$", text, re.M)
    assert re.search(r"^ARG DOCA_GPG_FINGERPRINT=[0-9A-F]{40}$", text, re.M)
    assert text.index("sha256sum --check --strict") < text.index("tar xJf")
    # Exactly one primary key may be in the file: a bundle with an extra key is refused, because
    # --dearmor would keep every key and apt trusts the whole keyring.
    assert text.index("--show-keys") < text.index('wc -l)" = 1') < text.index("--dearmor")
    # The pin is a literal 40-character fingerprint, compared as a fixed string over a whole
    # line: a pattern such as ".*" must not pass.
    assert "grep -Fx --" in text and "^[0-9A-F]{40}$" in text
    assert not re.search(r"curl[^\n]*\|\s*(tar|gpg)\b", text)
