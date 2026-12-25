"""Lossless trace archive. Files are produced one at a time outside all measurement intervals."""
from calls import OUT, CACHE
import lzma
import shutil

for name in ("leader_trace", "stock_trace"):
    with (CACHE / f"{name}.tsv").open("rb") as source, lzma.open(OUT / f"{name}.tsv.xz", "wb", preset=5) as target:
        shutil.copyfileobj(source, target)
