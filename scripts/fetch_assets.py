"""Download and verify the pinned model and ONNX Runtime C API header."""

from __future__ import annotations

import hashlib
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = (
    (
        "models/squeezenet1.0-12.onnx",
        "https://huggingface.co/onnxmodelzoo/squeezenet1.0-12/resolve/main/squeezenet1.0-12.onnx",
        "dec81a8684617770b3cf13fadc1d92565d1d453d23935fc6388b792d99c992bd",
    ),
    (
        "third_party/onnxruntime/onnxruntime_c_api.h",
        "https://raw.githubusercontent.com/microsoft/onnxruntime/v1.31.0/include/onnxruntime/core/session/onnxruntime_c_api.h",
        "43d584f596ef66820421317df32a79a95fc1d39ee46cb3971a870c08d8ba4baa",
    ),
    (
        "third_party/onnxruntime/onnxruntime_error_code.h",
        "https://raw.githubusercontent.com/microsoft/onnxruntime/v1.31.0/include/onnxruntime/core/session/onnxruntime_error_code.h",
        "5ce3b054e798eced8d14f5b86e98692fd33470463f96194ce0700a2d53dd8721",
    ),
    (
        "third_party/onnxruntime/onnxruntime_ep_c_api.h",
        "https://raw.githubusercontent.com/microsoft/onnxruntime/v1.31.0/include/onnxruntime/core/session/onnxruntime_ep_c_api.h",
        "b64036772115dbc6f06a900487ce22d34e862100db03e2ad62210758e27a19b2",
    ),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(url: str, destination: Path) -> None:
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "InferenceBench/0.1"})
            with urllib.request.urlopen(request, timeout=30) as response, destination.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            return
        except urllib.error.HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == 3:
                raise
            print(f"Temporary HTTP {error.code}; retrying download")
        except (urllib.error.URLError, TimeoutError):
            if attempt == 3:
                raise
            print("Temporary network error; retrying download")
        time.sleep(2 ** attempt)


def main() -> None:
    for relative, url, expected in ASSETS:
        destination = ROOT / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists() or sha256(destination) != expected:
            print(f"Downloading {relative}")
            temporary = destination.with_suffix(destination.suffix + ".download")
            download(url, temporary)
            if sha256(temporary) != expected:
                temporary.unlink()
                raise ValueError(f"SHA-256 mismatch for {relative}")
            temporary.replace(destination)
        print(f"Verified {relative}: {expected}")


if __name__ == "__main__":
    main()
