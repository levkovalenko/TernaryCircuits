#include "all49.hpp"
#include "schedule80.hpp"
#include "apply80.hpp"

struct alignas(64) Expanded {
    unsigned char planes[512];
    float scale[16];
};
static_assert(sizeof(Expanded)==576);
#include "cached42.hpp"

namespace ram12 {
using Timer=std::chrono::steady_clock;
static uint64_t elapsed(Timer::time_point t){
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Timer::now()-t).count();
}
static const size_t page=sysconf(_SC_PAGESIZE);
static size_t rounded(size_t n){return (n+page-1)/page*page;}

// The native tensor keeps its original GGML span. Extra storage is owned by
// that span's buffer, never by a transient graph node. Reserve a trailing guard.
struct Region {
    void *ptr=nullptr;
    size_t bytes=0;
    Region()=default;
    Region(const Region &)=delete;
    Region &operator=(const Region &)=delete;
    void alloc(size_t n){
        GGML_ASSERT(!ptr && n>0);
        bytes=rounded(n);
        ptr=mmap(nullptr,bytes+page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        GGML_ASSERT(ptr!=MAP_FAILED);
        GGML_ASSERT(mprotect(static_cast<char *>(ptr)+bytes,page,PROT_NONE)==0);
    }
    size_t resident() const {
        if(!ptr) return 0;
        std::vector<unsigned char> flags(bytes/page);
        GGML_ASSERT(mincore(ptr,bytes,flags.data())==0);
        size_t used=0;
        for(auto f:flags) used+=(f&1)*page;
        return used;
    }
    void reset(){
        if(ptr) GGML_ASSERT(munmap(ptr,bytes+page)==0);
        ptr=nullptr;
        bytes=0;
    }
    ~Region(){reset();}
};
struct Item {
    ggml_backend_buffer_t owner=nullptr;
    Region compact,expanded;
    const Tile74 *tiles=nullptr;
    size_t count=0;
    uint64_t last=0;
    bool candidate=false;
    int format=0;
};
using Release=void(*)(ggml_backend_buffer_t);
static std::map<const void *,Item> items;
static std::map<ggml_backend_buffer_t,Release> owners;
static constexpr size_t limit=416ULL<<20;
static size_t live=0,peak=0,hits=0,misses=0,evictions=0,invalidated=0;
static uint64_t seq=0,conversion_ns=0,evict_ns=0,invalid_ns=0;

static void discard(Item &a,bool invalidate){
    if(!a.expanded.ptr) return;
    auto t=Timer::now();
    GGML_ASSERT(live>=a.expanded.bytes);
    live-=a.expanded.bytes;
    a.expanded.reset();
    if(invalidate){++invalidated; invalid_ns+=elapsed(t);}
    else {++evictions; evict_ns+=elapsed(t);}
}

static void trim(size_t target){
    while(live>target){
        Item *oldest=nullptr;
        for(auto &kv:items){
            auto &a=kv.second;
            if(a.expanded.ptr && (!oldest || a.last<oldest->last)) oldest=&a;
        }
        GGML_ASSERT(oldest);
        discard(*oldest,false);
    }
}

static const Expanded *expand(Item &a){
    GGML_ASSERT(a.candidate && a.format==80);
    a.last=++seq;
    if(a.expanded.ptr){++hits; return static_cast<Expanded *>(a.expanded.ptr);}
    ++misses;
    size_t needed=rounded(a.count*sizeof(Expanded));
    GGML_ASSERT(needed<=limit);
    trim(limit-needed);
    auto t=Timer::now();
    a.expanded.alloc(needed);
    auto *dest=static_cast<Expanded *>(a.expanded.ptr);
    auto *dict=reinterpret_cast<const uint16_t *>(a.tiles+a.count);
    for(size_t i=0;i<a.count;i++){
        __m512i planes[8];
        auto scale=expand80(a.tiles[i],dict,planes);
        _mm512_storeu_ps(dest[i].scale,scale);
        for(int k=0;k<8;k++){
            // V80 expansion uses reversed planes and origin 2. Convert to
            // original V42 (forward planes, origin 1) before caching.
            auto w=planes[k];
            auto index=_mm512_set1_epi8(3);
            auto plain=_mm512_setzero_si512();
            #pragma GCC unroll 4
            for(int h=0;h<4;h++){
                auto digit=_mm512_srli_epi16(w,2*(3-h))&index;
                digit=_mm512_sub_epi8(digit,_mm512_set1_epi8(1));
                plain|=_mm512_slli_epi16(digit,2*h);
            }
            _mm512_storeu_si512(dest[i].planes+64*k,plain);
        }
    }
    live+=needed;
    peak=std::max(peak,live);
    conversion_ns+=elapsed(t);
    return dest;
}

static void release(ggml_backend_buffer_t buffer){
    auto t=Timer::now();
    auto old=owners.at(buffer);
    for(auto it=items.begin();it!=items.end();){
        if(it->second.owner==buffer){
            discard(it->second,true);
            it=items.erase(it);
        }else ++it;
    }
    owners.erase(buffer);
    buffer->iface.free_buffer=old;
    if(old) old(buffer);
    fprintf(stderr,"FREE,%zu,%zu,%llu\n",items.size(),live,(unsigned long long)elapsed(t));
}

static size_t compact_size(const uint8_t *src,size_t groups){
    std::vector<bool> used(65536);
    size_t count=0;
    for(size_t i=0;i<groups;i++){
        auto v=get(src+28*i+26);
        if(!used[v]){used[v]=true; ++count;}
    }
    GGML_ASSERT(count>0 && count<=4096);
    return groups*27+2*(count+1);
}
} // namespace ram12

static void store_weights(ggml_tensor *t,const uint8_t *src,int rows,int ng){
    using namespace ram12;
    auto begin=Timer::now();
    auto buf=t->buffer;
    GGML_ASSERT(buf && rows%16==0 && t->data);
    if(!owners.count(buf)){
        owners.emplace(buf,buf->iface.free_buffer);
        buf->iface.free_buffer=release;
    }
    auto &a=items[t->data];
    GGML_ASSERT(!a.owner || a.owner==buf);
    discard(a,true);
    a.compact.reset();
    a.owner=buf;
    a.format=layout12(t);
    a.candidate=storage_mode()==Mode12::Cache && tail12(t->name);
    size_t groups=size_t(rows)*ng;
    a.count=groups/16;
    size_t reserved=groups*storage_width(t),used=reserved,dict=0;
    GGML_ASSERT(reserved>=ggml_nbytes(t));
    if(a.format==42) pack44(t->data,src,rows,ng,true);
    else if(a.format==57){
        auto *dest=static_cast<Pair49 *>(t->data);
        for(int r=0;r<rows;r++) for(int g=0;g<ng;g++){
            auto p=src+(size_t(r)*ng+g)*28;
            uint8_t u[128];
            unpack(p,u);
            auto &tile=dest[g*(rows/16)+r/16];
            encode49(tile,r%16,u);
            tile.scale[r%16]=get(p+26);
        }
    }else{
        void *target=t->data;
        if(storage_mode()==Mode12::Owned){
            used=compact_size(src,groups);
            a.compact.alloc(used);
            target=a.compact.ptr;
        }
        auto actual=pack80(target,src,rows,ng);
        GGML_ASSERT(actual<=reserved && (!a.compact.ptr || actual==used));
        used=actual;
        a.tiles=static_cast<const Tile74 *>(target);
        dict=used-27*groups;
    }
    fprintf(stderr,"STORE,%s,%d,%zu,%zu,%zu,%zu,%llu\n",t->name,a.format,reserved,
            used,dict,a.compact.bytes,(unsigned long long)elapsed(begin));
}

static bool execute_weights(ggml_compute_params *p,ggml_tensor *op){
    using namespace ram12;
    auto w=op->src[0],x=op->src[1];
    GGML_ASSERT(p->nth==1 && x->type==GGML_TYPE_F32 && x->ne[2]==1 && x->ne[3]==1);
    auto &a=items.at(w->data);
    GGML_ASSERT(w->buffer==a.owner);
    if(a.format==42) return apply39(p,op);
    if(a.format==80 && !(a.candidate && x->ne[1]==1)) return apply80(p,op,a.tiles);
    auto *q=static_cast<block_q8_0 *>(p->wdata);
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    int rows=w->ne[1],ng=w->ne[0]/128,nt=rows/16;
    GGML_ASSERT(x->nb[0]==4 && op->nb[0]==4 && x->ne[0]==w->ne[0]);
    for(int b=0;b<x->ne[1];){
        int n=(b+32<=x->ne[1]?32:b+16<=x->ne[1]?16:1);
        GGML_ASSERT(p->wsize>=n*ng*4*sizeof(*q));
        float *y[32];
        for(int j=0;j<n;j++){
            quant((const float *)((const char *)x->data+(b+j)*x->nb[1]),q+4*j*ng,x->ne[0]);
            y[j]=(float *)((char *)op->data+(b+j)*op->nb[1]);
            std::fill_n(y[j],rows,0.f);
        }
        if(a.format==80){
            GGML_ASSERT(n==1);
            auto *tiles=expand(a);
            for(int g=0;g<ng;g++) cached42<1>(tiles+g*nt,nt,q+4*g,4*ng,y);
        }else{
            for(int g=0;g<ng;g++){
                auto *t=static_cast<const Pair49 *>(w->data)+g*nt;
                if(n==32) prefill49<2>(t,nt,q+4*g,4*ng,y,n);
                else if(n==16) pair49<16>(t,nt,q+4*g,4*ng,y);
                else pair49<1>(t,nt,q+4*g,4*ng,y);
            }
        }
        b+=n;
    }
    return true;
}

static void observe_bank(const char *tag){
    using namespace ram12;
    if(storage_mode()==Mode12::Cache && !strcmp(tag,"end")){
        // Independent pressure test after the timed suite. Reduce the limit
        // temporarily, then pay the actual refill and measure it separately.
        auto start=Timer::now();
        trim(64ULL<<20);
        size_t low=live;
        for(auto &kv:items) if(kv.second.candidate) expand(kv.second);
        fprintf(stderr,"TOP,%zu,%zu,%llu\n",low,live,(unsigned long long)elapsed(start));
    }
    size_t mapped=0,compact=0,cache=0;
    for(auto &kv:items){
        auto &a=kv.second;
        mapped+=a.compact.bytes;
        if(!strcmp(tag,"loaded")) compact+=a.compact.resident();
        cache+=a.expanded.resident();
    }
    fprintf(stderr,"BANK,%s,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%llu,%llu,%llu\n",
            tag,items.size(),mapped,compact,live,cache,peak,ram12::hits,misses,evictions,invalidated,
            (unsigned long long)conversion_ns,(unsigned long long)evict_ns,(unsigned long long)invalid_ns);
}
