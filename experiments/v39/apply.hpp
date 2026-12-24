static bool apply39(ggml_compute_params *params,ggml_tensor *op){
    auto w=op->src[0],x=op->src[1];
    GGML_ASSERT(params->nth==1 && op->op==GGML_OP_MUL_MAT && x->type==GGML_TYPE_F32);
    GGML_ASSERT(x->ne[3]==1 && x->nb[0]==4 && op->nb[0]==4 && x->ne[0]==w->ne[0]);
    int rows=w->ne[1],ng=w->ne[0]/128;
    auto route=select39(rows,ng);
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    auto q=static_cast<block_q8_0 *>(params->wdata);
    for(int k=0;k<x->ne[2];k++) for(int b=0;b<x->ne[1];){
        int n=(b+5<=x->ne[1])?5:1;
        GGML_ASSERT(params->wsize>=n*ng*4*sizeof(*q));
        float *y[5];
        for(int j=0;j<n;j++){
            auto in=(const float *)((const char *)x->data+(b+j)*x->nb[1]+k*x->nb[2]);
            y[j]=(float *)((char *)op->data+(b+j)*op->nb[1]+k*op->nb[2]);
            quant(in,q+4*j*ng,x->ne[0]);
        }
        if(n==5) route39<5>(route,w->data,rows,ng,q,y);
        else route39<1>(route,w->data,rows,ng,q,y);
        b+=n;
    }
    static int calls=0;
    if(++calls==401){fprintf(stderr,"TC39 calls=401\n");calls=0;}
    return true;
}
