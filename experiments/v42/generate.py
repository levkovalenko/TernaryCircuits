"""Preserve the complete V39 reduction, replace its storage and expansion only."""
from pathlib import Path
src=(Path(__file__).resolve().parents[1]/"v39/hybrid.hpp").read_text()
s=src[src.index("template<int N> static inline void hybrid39"):]
assert s.count("expand39")==1
print(s.replace("Hybrid39","Seven42").replace("hybrid39","seven42").replace("expand39","expand42"))
