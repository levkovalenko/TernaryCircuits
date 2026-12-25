#pragma once
// Deduplicate complete Q8 rows within one projection. Never reuse state
// across layers, batches or prompts. No hashing or floating point tolerance.
static void tensor82(const Seven42 *t,int rows,int ng,block_q8_0 *q,float **y,int n,int lanes){
    int map[128],count=0;
    const size_t stride=4*ng;
    const size_t bytes=stride*sizeof(*q);
    for(int i=0;i<n;i++){
        int j=0;
        auto src=q+i*stride;
        for(;j<count;j++) if(!memcmp(src,q+j*stride,bytes)) break;
        if(j==count){
            if(j<i) memcpy(q+j*stride,src,bytes);
            ++count;
        }
        map[i]=j;
    }
    const int padded=(count+3)&~3;
    GGML_ASSERT(padded<=lanes && n<=128);
    if(padded>count) memset(q+count*stride,0,bytes*(padded-count));
    tensor81(t,rows,ng,q,y,padded);
    // map[i] <= i. Walk backwards so copies cannot destroy their sources.
    for(int i=n-1;i>=0;i--) if(map[i]!=i) memcpy(y[i],y[map[i]],rows*sizeof(float));
    if(count<n) fprintf(stderr,"REUSE82,%d,%d,%d,%d,%d\n",rows,ng,n,count,lanes-padded);
}
