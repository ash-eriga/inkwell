"""Candidate process boundary for the official evaluator on Linux."""

from __future__ import annotations

import http.client
import os
import socket
from pathlib import Path

_PORT = 58001
_BWRAP = Path("/usr/bin/bwrap")
_SOCAT = Path("/usr/bin/socat")
_CUDA_RUNTIME = "libcudart.so.12"
_CUDA_RUNTIME_MOUNT = "/inkwell-cuda"
_SERVER = '/usr/bin/socat "UNIX-LISTEN:$1,fork,mode=0600" "TCP:127.0.0.1:$2" & shift 2; exec "$@"'


class SandboxUnavailable(RuntimeError):
    pass


def checkpoint_mount(model: str) -> str:
    return f"/inkwell-model/{Path(model).resolve().name}"


def validate_sandbox(model: str, *, serve: bool) -> None:
    if not _BWRAP.is_file() or (serve and not _SOCAT.is_file()):
        raise SandboxUnavailable("official evaluation requires bubblewrap and, for serve, socat")
    if not Path(model).is_dir():
        raise SandboxUnavailable("official evaluation requires a checkpoint directory")


def _cuda_runtime() -> Path | None:
    configured = os.environ.get("INKWELL_EVAL_CUDART")
    if configured:
        path = Path(configured)
        if not path.is_absolute() or not path.is_file():
            raise SandboxUnavailable("INKWELL_EVAL_CUDART must name an existing absolute CUDA runtime library")
        return path.resolve()
    homes = [
        os.environ.get("INKWELL_CUDA_HOME"), os.environ.get("CUDA_HOME"),
        "/usr/local/cuda", "/opt/cuda", str(Path.home() / "lfm-gtx1060-bench/cuda-12.6"),
    ]
    for home in filter(None, homes):
        root = Path(home)
        if root.is_absolute():
            for directory in ("targets/x86_64-linux/lib", "lib64", "lib"):
                path = root / directory / _CUDA_RUNTIME
                if path.is_file():
                    return path.resolve()
    return None


def official_command(args: list[str], binary: str, model: str, workspace: Path,
                     serve_socket: Path | None = None) -> list[str]:
    validate_sandbox(model, serve=serve_socket is not None)
    argv = [str(_BWRAP), "--unshare-all", "--die-with-parent", "--new-session",
            "--ro-bind", "/usr", "/usr", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--tmpfs", "/dev/shm"]
    for path in ("/bin", "/lib", "/lib64", "/sbin", "/etc/ld.so.cache",
                 "/sys/devices", "/sys/bus/pci", "/sys/module/nvidia", "/sys/module/nvidia_uvm"):
        if Path(path).exists():
            argv += ["--ro-bind", path, path]
    runtime = _cuda_runtime()
    if runtime is not None:
        argv += ["--ro-bind", str(runtime), f"{_CUDA_RUNTIME_MOUNT}/{_CUDA_RUNTIME}",
                 "--setenv", "LD_LIBRARY_PATH", _CUDA_RUNTIME_MOUNT]
    for path in sorted(Path("/dev").glob("nvidia*")):
        if path.name in {"nvidiactl", "nvidia-uvm", "nvidia-uvm-tools", "nvidia-caps"} or (
            path.name.removeprefix("nvidia").isdigit()
        ):
            argv += ["--dev-bind", str(path), str(path)]
    mount = "/inkwell-bin"
    checkpoint = checkpoint_mount(model)
    argv += ["--ro-bind", str(Path(binary).resolve()), mount,
             "--ro-bind", str(Path(model).resolve()), checkpoint,
             "--bind", str(workspace), str(workspace), "--chdir", str(workspace)]
    candidate = [mount, *args[1:]]
    candidate[candidate.index("--model") + 1] = checkpoint
    if serve_socket is not None:
        candidate[candidate.index("--port") + 1] = str(_PORT)
        # The grader connects through a Unix socket, not the candidate's network.
        candidate = ["/bin/sh", "-c", _SERVER, "inkwell-eval", str(serve_socket),
                     str(_PORT), *candidate]
    return [*argv, "--", *candidate]


class UnixHttpConnection(http.client.HTTPConnection):
    def __init__(self, path: Path, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(self.timeout)
            sock.connect(str(self.path))
        except OSError:
            sock.close()
            raise
        self.sock = sock
