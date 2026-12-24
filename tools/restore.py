"""Recreate and check the seven experiment snapshots offline, without loading ELF code."""

import hashlib
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1] / "experiments"
STAGES = ("v1", "v2", "v3", "dense", "v4", "v5", "v6")


def manifest(stage: str) -> dict[str, str]:
    lines = (ROOT / stage / "snapshot.sha256").read_text().splitlines()
    return {path: digest for digest, path in (line.split("  ", 1) for line in lines)}


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: {actual} differs from {expected}")


def put(stage: str, name: str, data: bytes) -> None:
    expected = manifest(stage)[name]
    dest = ROOT / stage / name
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Corrupt artifact: {dest}")
    if dest.exists():
        verify(dest, expected)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as stream:
        stream.write(data)


def join(stage: str, directory: str, name: str) -> None:
    parts = sorted((ROOT / stage / directory).glob("part-*"))
    put(stage, name, b"".join(p.read_bytes() for p in parts))


def main() -> None:
    for stage in ("v2", "v4", "v5", "v6"):
        for archive in sorted((ROOT / stage).rglob("*.zip")):
            with zipfile.ZipFile(archive) as z:
                for name in z.namelist():
                    put(stage, name, z.read(name))
    join("v3", "elf", "libbonsai_gate_up.so")
    join("v4", "fixtures", "down.bin")
    # recover.py parses selector tables from the ELF as bytes.
    subprocess.run([sys.executable, "recover.py"], cwd=ROOT / "v3", check=True)
    for stage in ("v2", "v4", "v5", "v6"):
        for name in manifest(stage):
            if name.endswith(".bin"):
                source = "v3" if name in {"gate.bin", "up.bin"} else "v4"
                put(stage, name, (ROOT / source / name).read_bytes())
    count = 0
    for stage in STAGES:
        files = manifest(stage)
        for name, digest in files.items():
            verify(ROOT / stage / name, digest)
        count += len(files)
        print(f"{stage}: {len(files)} verified")
    print(f"Verified {count} files in {len(STAGES)} snapshots")


if __name__ == "__main__":
    main()
