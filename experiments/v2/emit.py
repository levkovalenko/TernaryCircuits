"""Generate straight-line GNU x86-64 assembly for the first 128 columns of gate."""

from pathlib import Path

import numpy as np

from verify import read_graph


def generate(graph, fp):
    n = graph.n
    ops = np.vstack(graph.layers).tolist()
    targets = graph.outputs.tolist()
    count = np.bincount(
        np.abs([x for op in ops for x in op] + targets), minlength=n + len(ops) + 1
    )
    addr = {i: f"DWORD PTR [rdi+{(i - 1) * 4}]" for i in range(1, n + 1)}
    lines = []
    scratch = 0
    additions = 0
    negs = 0

    def flatten(ref, terms):
        if ref == 0:
            return
        i = abs(ref)
        if i in addr:
            terms.append(ref)
        else:
            sign = 1 if ref > 0 else -1
            for src in ops[i - n - 1]:
                flatten(sign * src, terms)

    def queue(ref, dest):
        terms = []
        flatten(ref, terms)
        lines.append((terms, dest))
        if len(lines) == 8:
            flush()

    def flush():
        nonlocal additions, negs
        regs = ["eax", "ecx", "r8d", "r9d", "r10d", "r11d", "r12d", "r13d"]
        streams = []
        for (terms, dest), reg in zip(lines, regs):
            seq = []
            if not terms:
                seq.append(f"xor {reg}, {reg}")
            else:
                start = next((k for k, x in enumerate(terms) if x > 0), 0)
                head = terms.pop(start)
                seq.append(f"mov {reg}, {addr[abs(head)]}")
                if head < 0:
                    seq.append(f"neg {reg}")
                    negs += 1
                for x in terms:
                    op = "add" if x > 0 else "sub"
                    seq.append(f"{op} {reg}, {addr[abs(x)]}")
                    additions += 1
            seq.append(f"mov {dest}, {reg}")
            streams.append(seq)
        for k in range(max(map(len, streams))):
            for seq in streams:
                if k < len(seq):
                    fp.write("  " + seq[k] + "\n")
        lines.clear()

    fp.write(
        ".intel_syntax noprefix\n.text\n.globl gate0\n.type gate0, @function\ngate0:\n push r12\n push r13\n"
    )
    first = n + 1
    for layer in graph.layers:
        for i in range(first, first + len(layer)):
            if count[i] > 1:
                dest = f"DWORD PTR [rdx+{scratch * 4}]"
                queue(i, dest)
                addr[i] = dest
                scratch += 1
        if lines:
            flush()
        first += len(layer)
    for i, ref in enumerate(targets):
        queue(ref, f"DWORD PTR [rsi+{4 * i}]")
    if lines:
        flush()
    fp.write(
        ' pop r13\n pop r12\n ret\n.size gate0, .-gate0\n.section .note.GNU-stack,"",@progbits\n'
    )
    if additions != graph.size:
        raise ValueError(f"{additions} != {graph.size}")
    print(f"add_sub={additions}, neg={negs}, scratch_i32={scratch}")


if __name__ == "__main__":
    graph, _ = read_graph(Path("results/best00.npz"))
    with Path("gate0.s").open("w") as fp:
        generate(graph, fp)
