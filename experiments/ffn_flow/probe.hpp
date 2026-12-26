// Validation and timing only. Neither layer number nor request content selects a kernel.
static int probe(const Chain &chain){
    int layer=-1;
    GGML_ASSERT(sscanf(chain.t[0]->name,"ffn_gate-%d",&layer)==1);
    const int n=chain.n;
    bool timed=(layer==0 || layer==17 || layer==47);
    if(!timed && n!=1) return 0;
    auto *x=static_cast<float *>(chain.t[0]->src[1]->data);
    std::vector<float> input(x,x+D*n);
    auto restore=[&](){memcpy(x,input.data(),input.size()*4);};
    Capture ref(n),got(n);
    chain.execute(FULL,&ref);
    auto same=[&](const char *name,const auto &a,const auto &b,int method){
        auto bytes=a.size()*sizeof(a[0]);
        if(memcmp(a.data(),b.data(),bytes)){
            fprintf(stderr,"mismatch %s layer %d N %d method %d\n",name,layer,n,method);
            GGML_ABORT("FFN bit mismatch");
        }
    };
    for(int m=GLU;m<=STREAM;m++){
        restore();
        chain.execute(Plan(m),&got);
        same("swiglu",ref.z,got.z,m);
        same("rot",ref.rot,got.rot,m);
        same("q8",ref.q,got.q,m);
        same("out",ref.y,got.y,m);
    }
    static FILE *file=fopen("cache/values.bin","wb");
    GGML_ASSERT(file);
    auto save=[&](const auto &v){
        GGML_ASSERT(fwrite(v.data(),sizeof(v[0]),v.size(),file)==v.size());
    };
    save(input); save(ref.z); save(ref.rot); save(ref.q); save(ref.y);
    GGML_ASSERT(!fflush(file));
    fprintf(stderr,"FLOW,check,%d,%d,3\n",layer,n);
    if(timed){
        // Balanced forward and reverse rotations, every plan twice per slot.
        for(int round=0;round<8;round++) for(int slot=0;slot<4;slot++){
            int m=(round+(round<4?slot:3-slot))%4;
            restore();
            auto t=stamp(CLOCK_THREAD_CPUTIME_ID), begin=stamp(CLOCK_MONOTONIC);
            chain.execute(Plan(m));
            auto wall=stamp(CLOCK_MONOTONIC)-begin;
            auto cpu=stamp(CLOCK_THREAD_CPUTIME_ID)-t;
            GGML_ASSERT(!memcmp(ref.y.data(),chain.t[7]->data,4*D*n));
            fprintf(stderr,"FLOW,time,%d,%d,%d,%d,%s,%lld,%lld\n",layer,n,round,slot,
                names[m],(long long)wall,(long long)cpu);
        }
    }
    return 7;
}
