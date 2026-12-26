// Memory pressure can terminate a fully anonymous repack before inference.
// The private ggml-base uses an unlinked file for the last 1536 MiB of each
// large weight arena. No weight address or stride changes.
#include <sys/mman.h>
#include <unistd.h>
#include <cstdlib>
#include <cstdio>

static constexpr size_t large16=size_t(4)<<30;
static constexpr size_t suffix16=size_t(1536)<<20;

static void *arena16(size_t n) {
    if(n<large16) return ggml_aligned_malloc(n);
    const auto page=size_t(sysconf(_SC_PAGESIZE));
    const auto anon=(n-suffix16)/page*page;
    char path[]="cache/repack.XXXXXX";
    int fd=mkstemp(path);
    GGML_ASSERT(fd>=0);
    GGML_ASSERT(!unlink(path));
    GGML_ASSERT(!ftruncate(fd,n-anon));
    auto ptr=mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    GGML_ASSERT(ptr!=MAP_FAILED);
    // The entire interval above belongs to this allocation.
    auto addr=static_cast<char *>(ptr)+anon;
    auto file=mmap(addr,n-anon,PROT_READ|PROT_WRITE,MAP_FIXED|MAP_SHARED,fd,0);
    GGML_ASSERT(file==addr);
    GGML_ASSERT(!close(fd));
    fprintf(stderr,"ARENA,%zu,%zu,%zu\n",n,anon,n-anon);
    return ptr;
}

static void release16(void *p,size_t n) {
    if(n<large16) ggml_aligned_free(p,n);
    else GGML_ASSERT(!munmap(p,n));
}
