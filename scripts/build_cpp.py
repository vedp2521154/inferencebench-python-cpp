"""Build the standalone C++ runner using installed MSVC or a POSIX C++ compiler."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "third_party/onnxruntime/onnxruntime_c_api.h"
SOURCE = ROOT / "cpp/runner.cpp"
BUILD = ROOT / "build"


def msvc_environment() -> dict[str, str]:
    vswhere = Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if not vswhere.exists():
        raise RuntimeError("Visual Studio Build Tools with C++ workload are required on Windows")
    install = subprocess.check_output(
        [str(vswhere), "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
        text=True,
    ).strip()
    if not install:
        raise RuntimeError("MSVC C++ build tools were not found")
    vcvars = Path(install) / "VC/Auxiliary/Build/vcvars64.bat"
    environment_script = BUILD / "msvc_environment.bat"
    environment_script.write_text(f'@echo off\ncall "{vcvars}" >nul\nset\n', encoding="utf-8")
    raw = subprocess.check_output(["cmd.exe", "/d", "/c", str(environment_script)], text=True)
    env: dict[str, str] = {}
    for line in raw.splitlines():
        if "=" in line and not line.startswith("="):
            key, value = line.split("=", 1)
            env[key] = value
    return env


def main() -> None:
    if not HEADER.exists():
        raise RuntimeError("Run python scripts/fetch_assets.py first")
    BUILD.mkdir(exist_ok=True)
    if sys.platform == "win32":
        env = msvc_environment()
        compiler = shutil.which("cl", path=env.get("Path", env.get("PATH")))
        if not compiler:
            raise RuntimeError("MSVC cl.exe was not found after vcvars64.bat")
        command = [compiler, "/nologo", "/std:c++17", "/EHsc", "/O2", "/W4", f"/I{HEADER.parent}", str(SOURCE), f"/Fe:{BUILD / 'inferencebench_cpp.exe'}"]
        subprocess.run(command, cwd=BUILD, env=env, check=True)
        print(f"Built {BUILD / 'inferencebench_cpp.exe'}")
    else:
        compiler = shutil.which("c++") or shutil.which("g++")
        if not compiler:
            raise RuntimeError("A C++17 compiler is required")
        command = [compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-I", str(HEADER.parent), str(SOURCE), "-o", str(BUILD / "inferencebench_cpp"), "-ldl"]
        subprocess.run(command, cwd=BUILD, check=True)
        print(f"Built {BUILD / 'inferencebench_cpp'}")


if __name__ == "__main__":
    main()
