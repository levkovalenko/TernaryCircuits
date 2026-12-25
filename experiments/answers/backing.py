"""Optional file backing only for the repacked weight buffer on a tight RAM budget."""
from pathlib import Path


def backed(source):
    marker = "static ggml_backend_buffer_t ggml_backend_cpu_repack_buffer_type_alloc_buffer("
    allocation = "ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);"
    assert source.count(marker) == source.count(allocation) == 1
    header = Path(__file__).with_suffix(".hpp").read_text()
    return source.replace(allocation, "ggml_backend_buffer_t buffer = backed_repack(size);").replace(marker, header+"\n"+marker)
