from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

console = Console()


def _run(cmd: list[str]) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except Exception as exc:
        return 1, "", str(exc)


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str
    hint: str = ""


@dataclass
class SystemReport:
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks if c.name not in {"nvidia-smi", "torch-cuda", "disk-space"})

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "checks": [c.__dict__ for c in self.checks]}


def check_python() -> CheckResult:
    ver = platform.python_version()
    major, minor = map(int, platform.python_version_tuple()[:2])
    ok = (major, minor) >= (3, 10)
    return CheckResult("python", ok, ver, "Install Python 3.10+ (3.11 recommended).")


def check_ffmpeg() -> CheckResult:
    path = shutil.which("ffmpeg")
    if not path:
        return CheckResult("ffmpeg", False, "not found", "Install FFmpeg and add it to PATH: https://ffmpeg.org/download.html")
    code, out, _ = _run(["ffmpeg", "-version"])
    line = out.splitlines()[0] if out else "ffmpeg found"
    line = line.encode("ascii", errors="ignore").decode("ascii")
    return CheckResult("ffmpeg", code == 0, line, "" if code == 0 else "Reinstall FFmpeg.")


def check_ffprobe() -> CheckResult:
    path = shutil.which("ffprobe")
    if not path:
        return CheckResult("ffprobe", False, "not found", "Install FFprobe (ships with FFmpeg) and add to PATH.")
    code, out, _ = _run(["ffprobe", "-version"])
    line = out.splitlines()[0] if out else "ffprobe found"
    line = line.encode("ascii", errors="ignore").decode("ascii")
    return CheckResult("ffprobe", code == 0, line, "")


def check_disk_space(path: Path, min_gb: float = 10.0) -> CheckResult:
    path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(path)
    free_gb = usage.free / (1024 ** 3)
    ok = free_gb >= min_gb
    return CheckResult("disk-space", ok, f"{free_gb:.1f} GB free at {path}", f"Need at least {min_gb:.0f} GB free for long projects.")


def check_nvidia() -> CheckResult:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return CheckResult("nvidia-smi", False, "NVIDIA GPU not detected (nvidia-smi missing)", "CPU fallback will be used.")
    code, out, err = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    if code != 0:
        return CheckResult("nvidia-smi", False, err or "nvidia-smi failed", "Check NVIDIA driver installation.")
    return CheckResult("nvidia-smi", True, out.splitlines()[0] if out else "GPU detected")


def check_torch_cuda() -> CheckResult:
    try:
        import torch  # type: ignore

        cuda = torch.cuda.is_available()
        detail = f"torch={torch.__version__} cuda_available={cuda}"
        if cuda:
            detail += f" device={torch.cuda.get_device_name(0)}"
        return CheckResult("torch-cuda", cuda, detail, "Install a CUDA-enabled PyTorch build for GPU acceleration.")
    except Exception as exc:
        return CheckResult("torch-cuda", False, f"torch unavailable: {exc}", "Install torch for GPU/diarization/separation features.")


def check_faster_whisper() -> CheckResult:
    try:
        import faster_whisper  # type: ignore
        ver = getattr(faster_whisper, "__version__", "installed")
        return CheckResult("faster-whisper", True, f"faster-whisper {ver}")
    except Exception as exc:
        return CheckResult("faster-whisper", False, str(exc), "pip install faster-whisper")


def _cublas_loadable() -> tuple[bool, str]:
    """Verify the CUDA BLAS runtime DLL/lib can actually be loaded (not just GPU detected)."""
    import ctypes
    candidates = ["cublas64_12.dll", "cublas64_11.dll"] if os.name == "nt" else ["libcublas.so.12", "libcublas.so.11"]
    errors: list[str] = []
    for name in candidates:
        try:
            (ctypes.WinDLL if os.name == "nt" else ctypes.CDLL)(name)
            return True, name
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    return False, "; ".join(errors[:2])


def check_ctranslate2_cuda_runtime() -> CheckResult:
    """Report actual CTranslate2 CUDA runtime usability (not just GPU presence)."""
    try:
        import ctranslate2  # type: ignore
    except Exception as exc:
        return CheckResult("ctranslate2-cuda", False, f"ctranslate2 unavailable: {exc}", "pip install ctranslate2")
    try:
        count = ctranslate2.get_cuda_device_count()
    except Exception as exc:
        return CheckResult("ctranslate2-cuda", False, f"CUDA query failed: {exc}", "Check CUDA runtime libraries.")
    if count <= 0:
        return CheckResult("ctranslate2-cuda", False, "0 CUDA devices visible to CTranslate2", "CPU fallback will be used.")
    ok, detail = _cublas_loadable()
    if not ok:
        return CheckResult(
            "ctranslate2-cuda", False,
            f"ctranslate2 sees {count} CUDA device(s) but cuBLAS cannot load ({detail})",
            "Install matching CUDA 12.x runtime (e.g. cublas64_12.dll); ASR will fall back to CPU.",
        )
    types = ctranslate2.get_supported_compute_types("cuda")
    return CheckResult("ctranslate2-cuda", True, f"ctranslate2 {ctranslate2.__version__}, cuda_devices={count}, cuBLAS={detail}, types={sorted(types)}")


def check_edge_tts() -> CheckResult:
    try:
        import edge_tts  # type: ignore
        ver = getattr(edge_tts, "__version__", "installed")
        return CheckResult("edge-tts", True, f"edge-tts {ver}")
    except Exception as exc:
        return CheckResult("edge-tts", False, str(exc), "pip install edge-tts")


def check_optional(name: str, import_name: str, hint: str) -> CheckResult:
    try:
        __import__(import_name)
        return CheckResult(name, True, f"{import_name} installed")
    except Exception as exc:
        return CheckResult(name, False, f"{import_name} not installed: {exc}", hint)


def run_doctor(data_dir: Path | None = None) -> SystemReport:
    data_dir = data_dir or Path("./data")
    report = SystemReport()
    report.checks.extend([
        check_python(),
        check_ffmpeg(),
        check_ffprobe(),
        check_disk_space(data_dir),
        check_nvidia(),
        check_torch_cuda(),
        check_ctranslate2_cuda_runtime(),
        check_faster_whisper(),
        check_edge_tts(),
        check_optional("pyannote", "pyannote.audio", "pip install pyannote.audio (needs HF token/model access for some pipelines)"),
        check_optional("demucs", "demucs", "pip install demucs"),
        check_optional("pyside6", "PySide6", "pip install PySide6 (desktop UI)"),
    ])
    return report


def print_report(report: SystemReport) -> None:
    table = Table(title="Khmer AI Dubbing - System Doctor")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Detail")
    table.add_column("Hint")
    for c in report.checks:
        status = "[green]OK[/green]" if c.ok else "[yellow]WARN[/yellow]"
        if c.name in {"python", "ffmpeg", "ffprobe"} and not c.ok:
            status = "[red]FAIL[/red]"
        table.add_row(c.name, status, c.detail[:120], c.hint[:120])
    console.print(table)
    required = [c for c in report.checks if c.name in {"python", "ffmpeg", "ffprobe"} and not c.ok]
    if required:
        console.print("[red]Required dependencies are missing. Fix the FAIL items before running jobs.[/red]")
    else:
        console.print("[green]Core dependencies look usable. Optional GPU/diarization/separation items may need setup.[/green]")


def detect_hardware_profile() -> str:
    # Conservative auto-detection.
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024 ** 3)
            if vram_gb >= 10:
                return "high-quality"
            if vram_gb >= 6:
                return "balanced"
            return "low-resource"
    except Exception:
        pass
    return "low-resource"
