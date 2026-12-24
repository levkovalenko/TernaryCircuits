// Single model, one thread. Use v22's family classification and pending
// outputs. Check every original FP32 byte before returning a cached output.
static bool shared25(ggml_compute_params *params,ggml_tensor *op,Mode kind) {
    auto w=op->src[0],x=op->src[1];
    GGML_ASSERT(params->nth==1 && op->op==GGML_OP_MUL_MAT && x->type==GGML_TYPE_F32);
    GGML_ASSERT(x->ne[3]==1 && x->nb[0]==4 && op->nb[0]==4 && x->ne[0]==w->ne[0]);
    auto &reg=registry22();
    GGML_ASSERT(reg.weights.size()==401);
    Matrix22 *cur=nullptr;
    for(auto &v:reg.weights) if(v.ptr==w->data) {cur=&v; break;}
    GGML_ASSERT(cur && cur->rows==w->ne[1] && cur->name==w->name);
    const int ng=cur->ng,n=x->ne[1]*x->ne[2],f=cur->family,k=ng*128;
    GGML_ASSERT(f>=-1 && f<128 && n>0);
    static std::array<std::vector<float>,128> refs;
    auto input=[&](int j) {
        return (const float *)((const char *)x->data+(j%x->ne[1])*x->nb[1]+(j/x->ne[1])*x->nb[2]);
    };
    auto dest=[&](int j) {
        return (float *)((char *)op->data+(j%x->ne[1])*op->nb[1]+(j/x->ne[1])*op->nb[2]);
    };
    if(!cur->pending.empty()) {
        GGML_ASSERT(f>=0 && refs[f].size()==size_t(n)*k && cur->pending.size()==size_t(n)*cur->rows);
        for(int j=0;j<n;j++) {
            GGML_ASSERT(!memcmp(input(j),refs[f].data()+j*k,k*sizeof(float)));
            memcpy(dest(j),cur->pending.data()+j*cur->rows,cur->rows*sizeof(float));
        }
        cur->pending.clear();
        ++reg.hits;
    } else {
        ++reg.built;
        auto q=static_cast<block_q8_0 *>(params->wdata);
        GGML_ASSERT(params->wsize>=size_t(n)*4*ng*sizeof(*q));
        auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
        if(f>=0) refs[f].resize(size_t(n)*k);
        for(int j=0;j<n;j++) {
            quant(input(j),q+4*j*ng,k);
            if(f>=0) memcpy(refs[f].data()+j*k,input(j),k*sizeof(float));
        }
        for(auto &v:reg.weights) {
            if(&v!=cur) {
                if(f<0 || v.family!=f) continue;
                GGML_ASSERT(v.ng==ng && v.pending.empty());
                v.pending.resize(size_t(v.rows)*n);
            }
            int nt=v.rows/16;
            for(int j=0;j<n;) {
                int width=(kind==BLOCK25 && n-j>=5)?5:1;
                float *y[5];
                for(int b=0;b<width;b++) {
                    y[b]=&v==cur?dest(j+b):v.pending.data()+(j+b)*v.rows;
                    std::fill(y[b],y[b]+v.rows,0.f);
                }
                for(int g=0;g<ng;g++) {
                    auto a=q+4*(j*ng+g);
                    auto t=static_cast<const Tile *>(v.ptr)+g*nt;
                    if(width==5) multi25<5>(t,nt,a,4*ng,y);
                    else planes(t,a,y[0],0,nt);
                }
                j+=width;
            }
        }
    }
    if(++reg.calls==401) {
        GGML_ASSERT(reg.built==257 && reg.hits==144);
        for(auto &v:reg.weights) GGML_ASSERT(v.pending.empty());
        fprintf(stderr,"TC25 calls=401 built=257 reused=144\n");
        reg.calls=reg.built=reg.hits=0;
    }
    return true;
}
