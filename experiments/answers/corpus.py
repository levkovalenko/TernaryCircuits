"""Audit explicitly selected sources, answer keys and token-level intersections."""
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
from typing import NamedTuple


class Task(NamedTuple):
    text: str
    answer: str
    prompt: tuple[int, ...]
    gold: tuple[int, ...]
    body: tuple[int, ...]


def load():
    keys = dict(ru="декабрь", logic="Daniel,Mira,Lea", slice="marmalade"[1::2],
                sum=str(74+189-36), en="geese", box=str(7*13-9),
                loop=str(sum(i*i for i in range(6) if i % 2)),
                series=",".join(str(2*i) for i in range(1,17)))
    tasks = {}
    texts = Path("tasks.tsv").read_text().splitlines()
    ids = Path("inputs.txt").read_text().splitlines()
    for line, tokens in zip(texts, ids, strict=True):
        key, text, answer = line.split("\t")
        label, *nums = tokens.split()
        n, g, b, *data = map(int, nums)
        assert label == key and key not in tasks and answer == keys[key]
        assert n == 32 and b == 20 and len(data) == n+g+b
        prompt, gold, body = tuple(data[:n]), tuple(data[n:n+g]), tuple(data[n+g:])
        assert gold[-1] == 248046 and 248046 not in gold[:-1]
        assert all(0 <= x < 248320 for x in data)
        assert 1 < g <= (80 if key == "series" else 16)
        assert body == prompt[3:3+b]
        tasks[key] = Task(text, answer, prompt, gold, body)
    assert list(tasks) == list(keys)
    assert len({t.body for t in tasks.values()}) == len(tasks)
    return tasks


def overlaps(tasks):
    legacy = {"v45": Path("../v45/out/prompt.ids")}
    for tag in ("article","code","en","fresh","legacy","museum","river","ru","sql"):
        legacy["aa/"+tag] = Path("../aa/out") / (tag+".ids")
    for tag in ("code","en","fresh","legacy","ru"):
        assert legacy["aa/"+tag].read_bytes() == (Path("../v84/out")/(tag+".ids")).read_bytes()
    ids = {key: tuple(map(int, path.read_text().split())) for key,path in legacy.items()}
    assert ids["aa/legacy"] == tuple(map(int, Path("../v58/out/prompt.ids").read_text().split()))
    assert ids["v45"][:959] == ids["aa/legacy"][:959]
    pairs = [(a, b, tasks[b].body) for a,b in combinations(tasks, 2)]
    pairs.extend((a, b, s) for a in tasks for b,s in ids.items())
    print("task,other,longest,start_task,start_other")
    for a,b,other in pairs:
        m = SequenceMatcher(None,tasks[a].body,other,autojunk=False).find_longest_match()
        assert m.size < len(tasks[a].body)
        print(a,b,m.size,m.a,m.b,sep=",")


if __name__ == "__main__":
    overlaps(load())
