"""Small deterministic delta archive for the frozen v6 prefix in block 0."""
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from summary import OUT, load


if __name__ == "__main__":
    with ZipFile(OUT / "deltas.zip", "w") as archive:
        for row in load("block0"):
            name = f"{row['kind']}-{int(row['group']):03d}.dat"
            data = (OUT.parent / "deltas" / name).read_bytes()
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
