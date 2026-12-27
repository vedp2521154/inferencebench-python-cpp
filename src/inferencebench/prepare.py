"""Prepare an ImageNet-style RGB image as a shared NCHW float32 tensor."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SHAPE = [1, 3, 224, 224]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def demo_image() -> Image.Image:
    """A deterministic input for a smoke test, not an accuracy example."""
    image = Image.new("RGB", (256, 256), (60, 120, 190))
    draw = ImageDraw.Draw(image)
    draw.rectangle((36, 38, 220, 219), fill=(232, 174, 45))
    draw.ellipse((75, 80, 185, 190), fill=(40, 102, 65))
    return image


def prepare(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB")
    width, height = image.size
    scale = 256 / min(width, height)
    image = image.resize((round(width * scale), round(height * scale)), Image.Resampling.BILINEAR)
    left = (image.width - 224) // 2
    top = (image.height - 224) // 2
    image = image.crop((left, top, left + 224, top + 224))
    pixels = np.asarray(image, dtype=np.float32) / np.float32(255.0)
    tensor = (pixels - MEAN) / STD
    return np.ascontiguousarray(tensor.transpose(2, 0, 1)[None], dtype="<f4")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="RGB image to prepare")
    source.add_argument("--demo", action="store_true", help="use generated smoke-test image")
    parser.add_argument("--output", type=Path, default=Path("data/generated/input.bin"))
    args = parser.parse_args()

    image = demo_image() if args.demo else Image.open(args.image)
    tensor = prepare(image)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(tensor.tobytes(order="C"))
    manifest = {
        "schema_version": 1,
        "source": "generated smoke-test image" if args.demo else str(args.image),
        "preprocessing": "RGB; shorter edge 256 bilinear; center crop 224; [0,1]; ImageNet mean/std; NCHW",
        "shape": SHAPE,
        "dtype": "float32 little-endian",
        "tensor_file": args.output.name,
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    manifest_path = args.output.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {args.output} ({tensor.nbytes} bytes); manifest {manifest_path}")


if __name__ == "__main__":
    main()
