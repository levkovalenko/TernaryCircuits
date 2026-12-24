"""Install a dedicated CPU_REPACK trait into a scratch build of the pinned PrismML fork."""
import pathlib
import shutil
import sys

here = pathlib.Path(__file__).resolve().parent
src = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cpu"
f = src / "repack.cpp"
s = f.read_text()
shutil.copyfile(here / "tc17.hpp", src / "tc17.hpp")
if '#include "tc17.hpp"' not in s:
    point = 'static const ggml::cpu::tensor_traits * ggml_repack_get_optimal_repack_type(const struct ggml_tensor * cur) {'
    marker = '/* .get_alloc_size       = */ nullptr,  // defaults to ggml_nbytes'
    assert s.count(point) == s.count(marker) == 1
    s = s.replace(point, '#include "tc17.hpp"\n\n'+point+'''
    if (tc17::accept(cur)) {
        static const tc17::Trait tc;
        return &tc;
    }''')
    s = s.replace(marker, '/* .get_alloc_size       = */ tc17::allocation,')
    f.write_text(s)
