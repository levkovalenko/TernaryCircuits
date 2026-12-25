"""Generate a private wider copy of the exact V67 loop, leaving V71 intact."""
from pathlib import Path
import sys

src = Path(sys.argv[1]) / "ggml/src/ggml-cpu"
tensor = (src / "tensor.hpp").read_text()
schedule = (src / "schedule.hpp").read_text()
for old, new in (("Slice v[4][128]", "Slice v[4][256]"),
                 ("accum[32][128]", "accum[32][256]")):
    assert tensor.count(old) == 1
    tensor = tensor.replace(old, new)
assert tensor.count("n<=128") == schedule.count("n<=128") == 1
assert schedule.count('#include "tensor.hpp"') == 1
# The dictionary width, group size and inner VNNI loop do not change.
combined = schedule.replace('#include "tensor.hpp"', tensor)
combined = combined.replace("unpack66<Rev>(t,w)", "wide256::unpack66<Rev>(t,w)")
Path("cache/wide256.hpp").write_text(combined.replace("n<=128", "n<=256"))
