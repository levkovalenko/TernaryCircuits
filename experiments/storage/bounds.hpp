// Test translation unit only, never linked to the measured backend.
extern "C" __attribute__((visibility("default"))) void tc_bounds();
extern "C" void tc_bounds(){
    using namespace tc17;
    using namespace tc17::ram12;
    constexpr int rows=1024,ng=16,n=rows*ng;
    ggml_backend_buffer buffer{};
    ggml_tensor w{};
    strcpy(w.name,"output.weight");
    w.buffer=&buffer;
    w.type=GGML_TYPE_PTQ1_0;
    w.ne[0]=ng*128; w.ne[1]=rows; w.ne[2]=w.ne[3]=1;
    w.nb[0]=28; w.nb[1]=28*ng; w.nb[2]=w.nb[3]=n*28;
    GGML_ASSERT(ggml_nbytes(&w)==n*28);
    Region native,packed;
    native.alloc(n*28);
    w.data=native.ptr;
    std::vector<uint8_t> src(n*28);
    std::vector<Seven42> ref(n/16);
    for(int count:{1,4095,4096}){
        for(int i=0;i<n;++i){
            for(int j=0;j<26;j++) src[28*i+j]=uint8_t(i*107+j*193+count);
            uint16_t scale=0x3400+i%count;
            memcpy(src.data()+28*i+26,&scale,2);
        }
        pack44(ref.data(),src.data(),rows,ng,true);
        store_weights(&w,src.data(),rows,ng);
        auto &a=items.at(native.ptr);
        GGML_ASSERT(!a.expanded.ptr);
        auto used=compact_size(src.data(),n);
        GGML_ASSERT(used==size_t(27*n+2*(count+1)));
        // For 1 and 4095 entries the dictionary ends on the guard page
        // boundary. 4096 entries need two padding bytes for Tile74 alignment.
        auto slack=(4-used%4)%4;
        packed.alloc(used+slack);
        auto start=static_cast<uint8_t *>(packed.ptr)+packed.bytes-used-slack;
        GGML_ASSERT(uintptr_t(start)%alignof(Tile74)==0);
        GGML_ASSERT(pack80(start,src.data(),rows,ng)==used);
        GGML_ASSERT(!memcmp(start,native.ptr,used));
        a.tiles=reinterpret_cast<Tile74 *>(start);
        auto actual=expand(a);
        GGML_ASSERT(expand(a)==actual && live==n/16*sizeof(Expanded));
        for(size_t i=0;i<ref.size();i++){
            __m512i planes[8];
            expand42(ref[i],planes);
            GGML_ASSERT(!memcmp(actual[i].planes,planes,sizeof planes));
            for(int j=0;j<16;++j)
                GGML_ASSERT(actual[i].scale[j]==_cvtsh_ss(ref[i].scale[j]));
        }
        a.tiles=static_cast<Tile74 *>(native.ptr);
        packed.reset();
    }
    GGML_ASSERT(invalidated==2 && misses==3 && tc17::ram12::hits==3);
    trim(0);
    GGML_ASSERT(!live && evictions==1);
    (void)expand(items.at(native.ptr));
    buffer.iface.free_buffer(&buffer);
    GGML_ASSERT(!live && items.empty() && owners.empty() && !buffer.iface.free_buffer && invalidated==3);
    printf("REGISTRY,%zu,%zu,%zu,%zu\n",sizeof(Item),sizeof(decltype(items)::value_type),
           sizeof(decltype(owners)::value_type),sizeof(items)+sizeof(owners));
    puts("PASS dictionary limits, 49152 groups, replacement, eviction, refill, release");
}
