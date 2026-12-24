"""Translate our scalar schedule to 32 simultaneous signed int16 lanes."""

import re
from pathlib import Path


def main(src=Path("gate0.s"), dst=Path("gate32.s")):
    regs = {
        reg: f"zmm{i}"
        for i, reg in enumerate(
            ["eax", "ecx", "r8d", "r9d", "r10d", "r11d", "r12d", "r13d"]
        )
    }
    with src.open() as source, dst.open("w") as out:
        for s in source:
            line = s.strip().replace("gate0", "gate32")
            if line.startswith(("push ", "pop ")):
                continue
            if line == "ret":
                print("vzeroupper", file=out)
            if line.startswith(("mov ", "add ", "sub ", "neg ", "xor ")):
                line = re.sub(r"\+(\d+)\]", lambda m: f"+{int(m[1]) * 16}]", line)
                line = line.replace("DWORD PTR", "ZMMWORD PTR")
                for reg, v in regs.items():
                    line = line.replace(reg, v)
                kind, operands = line.split(" ", 1)
                reg = operands.split(",")[0]
                if kind == "mov":
                    line = f"vmovdqu64 {operands}"
                elif kind in ("add", "sub"):
                    line = f"vp{kind}w {reg}, {operands}"
                elif kind == "neg":
                    line = f"vpxord zmm9, zmm9, zmm9\nvpsubw {reg}, zmm9, {reg}"
                else:
                    line = f"vpxord {reg}, {reg}, {reg}"
            print(line, file=out)


if __name__ == "__main__":
    main()
