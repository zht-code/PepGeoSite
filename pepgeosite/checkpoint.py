"""Restore the release checkpoint from Git-friendly binary parts."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile


def prepare_checkpoint(target: str | Path) -> Path:
    target = Path(target)
    manifest_path = target.with_name(target.name + ".manifest.json")
    if not manifest_path.exists():
        if target.exists():
            return target
        raise FileNotFoundError(f"Checkpoint not found: {target}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if target.exists():
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if target.stat().st_size != manifest["size"] or digest != manifest["sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch: {target}")
        return target
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
            temporary = Path(handle.name)
            digest = hashlib.sha256()
            size = 0
            for name in manifest["parts"]:
                if Path(name).name != name:
                    raise ValueError("Checkpoint part must be a filename")
                data = (target.parent / name).read_bytes()
                handle.write(data)
                digest.update(data)
                size += len(data)
        if size != manifest["size"] or digest.hexdigest() != manifest["sha256"]:
            raise ValueError("Checkpoint parts failed size/SHA-256 verification")
        os.replace(temporary, target)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return target


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", default="weights/pepgeosite.pt")
    args = parser.parse_args()
    print(f"Verified checkpoint: {prepare_checkpoint(args.checkpoint)}")
