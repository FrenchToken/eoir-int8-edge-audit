#!/usr/bin/env python3
"""Verify SHA-256 checksums and run an ONNX Runtime inference smoke test on released EO+IR weights."""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort

RELEASE_BASE = "https://github.com/FrenchToken/eoir-int8-edge-audit/releases/download/v1.0-weights"

EXPECTED = {
    "GateEOIR_full__selfrepair256_minmax.onnx": "4f656f4a86b6d8c5ab516ca2b115f78224fe12a8ccc7ab5b231be962b71c8bdb",
    "GateEOIR_full_FP32.onnx": "9aa8c812d125967e7e8fd657d21952e185a019f1f91d7efddbbbede8310f65f8",
    "GateEOIR_full__strat256_minmax.onnx": "2432d038fa40875cb62763b9b528579ad712ceae1eb9082e0569b713080f33f3",
    "GateEOIR_full__day256_minmax.onnx": "0af6f7cee93aa449c8b1abcdc980dcc056833ad1810379ffd1f0c7c28dba84ff",
    "B4_full__strat256_minmax.onnx": "d44c7c7a8952416d95287da44f5de0ee5c8a5f1d02a19078c8984df7eee08cd8",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights-dir", type=Path, default=Path("weights"), help="Directory containing .onnx binaries")
    ap.add_argument("--download", action="store_true", help="Download missing weights from GitHub Release v1.0-weights")
    ap.add_argument("--model", type=str, default=None, help="Verify a single filename instead of all 5")
    args = ap.parse_args()

    targets = {args.model: EXPECTED[args.model]} if args.model else EXPECTED
    args.weights_dir.mkdir(parents=True, exist_ok=True)
    dummy = np.zeros((1, 4, 512, 640), dtype=np.float32)

    for fname, expected_sha in targets.items():
        path = args.weights_dir / fname
        if not path.exists():
            if not args.download:
                raise FileNotFoundError(f"{path} not found. Pass --download or fetch from {RELEASE_BASE}/{fname}")
            url = f"{RELEASE_BASE}/{fname}"
            print(f"Downloading {url} ...")
            urllib.request.urlretrieve(url, path)

        actual_sha = sha256_file(path)
        if actual_sha != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {fname}: got {actual_sha}, expected {expected_sha}")

        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        (preds,) = sess.run(None, {"images": dummy})
        assert preds.shape == (1, 9, 6720), f"Unexpected output shape: {preds.shape}"
        print(f"OK  {fname:42s}  {path.stat().st_size / (1024*1024):5.2f} MiB  sha256={actual_sha[:16]}  out={preds.shape}")


if __name__ == "__main__":
    main()
