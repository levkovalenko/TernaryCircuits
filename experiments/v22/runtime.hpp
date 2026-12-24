// One model per process, one inference thread. Tensor storage outlives all calls.
struct Matrix22 {
    std::string name;
    int rows,ng;
    void * ptr;
    std::vector<float> pending;
    int family;
};
static int family22(const char * name) {
    int b=-1;
    char field[64]={};
    if(sscanf(name,"blk.%d.%63[^.]",&b,field)!=2) return -1;
    if(!strcmp(field,"ffn_gate")||!strcmp(field,"ffn_up")) return 2*b;
    for(const char * f:{"attn_qkv","attn_gate","attn_q","attn_k","attn_v"})
        if(!strcmp(field,f)) return 2*b+1;
    return -1;
}
struct Registry22 {
    std::vector<Matrix22> weights;
    std::array<std::vector<block_q8_0>,128> inputs;
    int calls=0,built=0,hits=0;
};
static Registry22 & registry22() { static Registry22 r; return r; }

static int pack22(ggml_tensor * t,const void * data,size_t bytes,Mode kind) {
    int rows=t->ne[1],ng=t->ne[0]/128;
    GGML_ASSERT(bytes==size_t(rows)*ng*28 && rows%16==0 && t->data!=data);
    auto * src=static_cast<const uint8_t *>(data);
    for(int b=0;b<rows;b+=16) for(int g=0;g<ng;++g) {
        size_t id=(size_t(g)*rows+b)/16;
        for(int j=0;j<16;++j) {
            const uint8_t * p=src+(size_t(b+j)*ng+g)*28;
            alignas(64) uint8_t u[128];
            unpack(p,u);
            if(kind==BIT19) {
                auto & tile=static_cast<Bit22 *>(t->data)[id];
                tile.scale[j]=get(p+26);
                for(int h=0;h<4;++h) bit_encode22(tile,u+32*h,j,h);
            } else {
                auto & tile=static_cast<Dense22 *>(t->data)[id];
                tile.scale[j]=get(p+26);
                for(int h=0;h<4;++h) encode22(tile,u+32*h,j,h,big22(kind,rows,h));
            }
        }
    }
    registry22().weights.push_back({t->name,rows,ng,t->data,{},family22(t->name)});
    return 0;
}
static bool run22(ggml_compute_params * params,ggml_tensor * op,Mode kind) {
    auto w=op->src[0],x=op->src[1];
    GGML_ASSERT(params->nth==1 && op->op==GGML_OP_MUL_MAT && x->type==GGML_TYPE_F32);
    GGML_ASSERT(x->ne[3]==1 && x->nb[0]==4 && op->nb[0]==4 && x->ne[0]==w->ne[0]);
    auto & reg=registry22();
    GGML_ASSERT(reg.weights.size()==401);
    Matrix22 * cur=nullptr;
    for(auto & v:reg.weights) if(v.ptr==w->data) {cur=&v; break;}
    GGML_ASSERT(cur && cur->rows==w->ne[1] && cur->name==w->name);
    const int ng=cur->ng, ncol=x->ne[1]*x->ne[2], family=cur->family;
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    auto q=static_cast<block_q8_0 *>(params->wdata);
    GGML_ASSERT(params->wsize>=ncol*ng*4*sizeof(*q));
    auto dest=[&](int j) {
        return reinterpret_cast<float *>(static_cast<char *>(op->data)+
               (j%x->ne[1])*op->nb[1]+(j/x->ne[1])*op->nb[2]);
    };
    for(int j=0;j<ncol;++j) {
        auto in=(const float *)((const char *)x->data+(j%x->ne[1])*x->nb[1]+(j/x->ne[1])*x->nb[2]);
        quant(in,q+4*j*ng,x->ne[0]);
    }
    if(!cur->pending.empty()) {
        auto & ref=reg.inputs[family];
        GGML_ASSERT(ref.size()==size_t(ncol*ng*4) && !memcmp(ref.data(),q,ref.size()*sizeof(*q)));
        GGML_ASSERT(cur->pending.size()==size_t(ncol)*cur->rows);
        for(int j=0;j<ncol;++j) memcpy(dest(j),cur->pending.data()+j*cur->rows,cur->rows*4);
        cur->pending.clear();
        ++reg.hits;
    } else {
        ++reg.built;
        Matrix22 * mats[3]={cur,nullptr,nullptr};
        int count=1;
        if(family>=0 && kind!=BIT19) {
            reg.inputs[family].assign(q,q+ncol*4*ng);
            for(auto & v:reg.weights) if(&v!=cur && v.family==family) {
                GGML_ASSERT(count<3 && v.ng==ng && v.pending.empty());
                v.pending.resize(size_t(v.rows)*ncol);
                mats[count++]=&v;
            }
            GGML_ASSERT(count>=2);
        }
        for(int j=0;j<ncol;++j) {
            Part22 parts[3];
            for(int i=0;i<count;++i) {
                auto & mat=*mats[i];
                auto y=i==0?dest(j):mat.pending.data()+j*mat.rows;
                std::fill(y,y+mat.rows,0.f);
                parts[i]={static_cast<Dense22 *>(mat.ptr),y,mat.rows/16};
            }
            for(int g=0;g<ng;++g) {
                auto a=q+4*(j*ng+g);
                if(kind==BIT19) bit_run22(static_cast<Bit22 *>(w->data)+size_t(g)*parts[0].tiles,
                                            parts[0].tiles,a,parts[0].y);
                else if(kind==C20 || kind==W20) {
                    if(big22(kind,cur->rows,0)) group22<false,4>(parts,count,a,g);
                    else group22<false,0>(parts,count,a,g);
                } else if(cur->rows==5120) group22<true,0>(parts,count,a,g);
                else if(kind==C21) group22<true,1>(parts,count,a,g);
                else group22<true,4>(parts,count,a,g);
            }
        }
    }
    if(++reg.calls==401) {
        GGML_ASSERT(reg.built==(kind==BIT19?401:257) && reg.hits==(kind==BIT19?0:144));
        for(auto & v:reg.weights) GGML_ASSERT(v.pending.empty());
        fprintf(stderr,"TC22 calls=401 built=%d reused=%d\n",reg.built,reg.hits);
        reg.calls=reg.built=reg.hits=0;
    }
    return true;
}
