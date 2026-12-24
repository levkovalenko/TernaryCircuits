static inline void pack44(void *dest,const uint8_t *src,int rows,int ng,bool small){
    for(int r=0;r<rows;r++) for(int g=0;g<ng;g++){
        const auto p=src+(size_t(r)*ng+g)*28;
        uint8_t u[128];
        unpack(p,u);
        size_t i=(size_t(g)*rows+r)/16;
        int j=r%16;
        if(small){
            auto &t=static_cast<Seven42 *>(dest)[i];
            encode42(t,j,u);
            t.scale[j]=get(p+26);
        }else{
            auto &t=static_cast<Joint43 *>(dest)[i];
            encode43(t,j,u);
            t.scale[j]=get(p+26);
        }
    }
}
enum Layout44 {DIRECT43,PREFIX43,SEVEN44,EIGHT44};
static unsigned long long hits=0,all=0,pairs=0;
template<int N> static void route44(bool small,const void *w,int rows,int ng,const block_q8_0 *q,float **y){

    int nt=rows/16;
    GGML_ASSERT(nt%2==0);
    for(int j=0;j<N;j++) std::fill_n(y[j],rows,0.f);
    if(small){
        for(int g=0;g<ng;g++) seven42<N>(static_cast<const Seven42 *>(w)+g*nt,nt,q+4*g,4*ng,y);
        return;
    }
    const char *name=std::getenv("TC_VARIANT");
    GGML_ASSERT(name);
    auto mode=!strcmp(name,"direct43")?DIRECT43:!strcmp(name,"prefix43")?PREFIX43:
              !strcmp(name,"seven44")?SEVEN44:EIGHT44;
    GGML_ASSERT(mode!=EIGHT44 || !strcmp(name,"eight44"));
    for(int g=0;g<ng;g++){
        auto t=static_cast<const Joint43 *>(w)+g*nt;
        int j=0;
        if(mode==SEVEN44 || mode==EIGHT44){
            for(;j+1<N;j+=2){
                auto a=q+4*(j*ng+g);
                if(mode==SEVEN44) pair44<true>(t,nt,a,a+4*ng,y[j],y[j+1]);
                else pair44<false>(t,nt,a,a+4*ng,y[j],y[j+1]);
                pairs++;
            }
        }
        for(;j<N;j++){
            auto a=q+4*(j*ng+g);
            if(mode==PREFIX43){
                hits+=joint43<true>(t,nt,a,y[j]);
                all+=8;
            }else joint43<false>(t,nt,a,y[j]);
        }
    }
    if(rows==248320){
        fprintf(stderr,"ROUTE44,%s,%llu,%llu,%llu\n",name,hits,all,pairs);
        hits=all=pairs=0;
    }
}
