"""One native Code entry point for models, orbitals and Wannier localization."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import numpy as np
from . import remote_worker
from .remote_wannier import postprocess_identity, solve_wannier


def manifest():
    return {
        "protocol": remote_worker.PROTOCOL,
        "engine_sha256": remote_worker.engine_identity(),
        "pythtb_version": version("pythtb"),
        "capabilities": ["solve", "orbital", "wannier"],
        "postprocess_engine_sha256": postprocess_identity(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--manifest", action="store_true")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.manifest:
        print(json.dumps(manifest()))
        return
    if args.input is None or args.output is None:
        parser.error("Supply input JSON and output NPZ")
    request = json.loads(args.input.read_text())
    if request.get("operation", "solve") != "wannier":
        return remote_worker.main()
    if args.reference is None:
        parser.error("Wannier localization requires the saved model result")
    summary, arrays, archive = solve_wannier(request, args.reference)
    np.savez_compressed(
        args.output, summary=np.asarray(json.dumps(summary, allow_nan=False)), **arrays
    )
    args.output.with_name("wannier-model.zip").write_bytes(archive)
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
