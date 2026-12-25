// Low-memory fallback for a private CPU_REPACK allocation only, Linux.
// Keep the address range contiguous. The file backs only an initial prefix.
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>
static ggml_backend_buffer_t backed_repack(size_t size) {
    constexpr size_t prefix = 1536ULL<<20;
    if(size < prefix) return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    char path[]="cache/repack.XXXXXX";
    int fd=mkstemp(path);
    GGML_ASSERT(fd>=0);
    GGML_ASSERT(unlink(path)==0);
    GGML_ASSERT(posix_fallocate(fd,0,prefix)==0);
    void *base=mmap(nullptr,size,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    GGML_ASSERT(base!=MAP_FAILED);
    // Replace a subset of our own fresh mapping. No existing tensor is live.
    void *mapped=mmap(base,prefix,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_FIXED,fd,0);
    GGML_ASSERT(mapped==base);
    GGML_ASSERT(close(fd)==0);
    ggml_backend_buffer_t buffer=ggml_backend_cpu_buffer_from_ptr(base,size);
    GGML_ASSERT(buffer);
    buffer->iface.free_buffer=[](ggml_backend_buffer_t b) {
        GGML_ASSERT(munmap(b->context,b->size)==0);
    };
    fprintf(stderr,"BACKING,%zu,%zu\n",prefix,size);
    return buffer;
}
