static void verify35(){
    std::mt19937 rng(35);
    for(int test=0;test<64;test++) {
        block_q8_0 a[4]{};
        for(int h=0;h<4;h++) {
            a[h].d=_cvtss_sh((h+1)*0.051f,0);
            for(auto &x:a[h].qs) x=test==0?-128:test==1?127:int(rng()%256)-128;
        }
        alignas(64) int16_t t[96],u[288],z[96];
        make34<true>(t,a[0].qs);
        make34<false>(u,a[0].qs);
        make35(z,a[0].qs);
        for(int base=0;base<6561;base+=32){
            alignas(64) uint16_t code[32],f[32];
            alignas(64) int16_t got[4][32];
            for(int j=0;j<32;j++) {code[j]=(base+j)%6561;f[j]=field35(code[j]);}
            auto v=_mm512_load_si512(code),w=_mm512_load_si512(f);
            _mm512_store_si512(got[0],part34<true>(t,v));
            _mm512_store_si512(got[1],part34<false>(u,v));
            _mm512_store_si512(got[2],part35(z,w,_mm512_srli_epi16(w,5)));
            _mm512_store_si512(got[3],_mm512_add_epi16(one34(u,w),five34(u+32,_mm512_srli_epi16(w,5))));
            for(int j=0;j<32;j++){
                int sum=0;
                for(int i=0,n=code[j];i<8;i++,n/=3) sum+=(n%3-1)*a[0].qs[i];
                for(auto &row:got) assert(row[j]==sum);
            }
        }
        constexpr int tiles=34;
        Dense22 d[tiles]{},old[tiles]{};
        Packed35 p[tiles/2]{};
        for(int r=0;r<tiles*16;r++){
            auto scale=_cvtss_sh(0.01f*(1+rng()%80),0);
            d[r/16].scale[r%16]=old[r/16].scale[r%16]=p[r/32].scale[r%32]=scale;
            for(int h=0;h<4;h++){
                uint8_t x[32];
                for(auto &j:x) j=test<3?test:rng()%3;
                encode22(d[r/16],x,r%16,h,true);
                encode_old35(old[r/16],x,r%16,h);
                encode35(p[r/32].code[h],r%32,x);
            }
        }
        float ref[tiles*16],out[tiles*16];
        for(int i=0;i<tiles*16;i++) ref[i]=0.1f*(i%13);
        Part22 part={d,ref,tiles};
        group33(&part,1,a,0);
        auto check=[&](auto fn,const void *w){
            for(int i=0;i<tiles*16;i++) out[i]=0.1f*(i%13);
            part={static_cast<const Dense22 *>(w),out,tiles};
            fn(&part,1,a,0);
            assert(!memcmp(ref,out,sizeof(ref)));
        };
        check(group34<true>,d);check(group34<false>,d);check(group35<true>,p);
        check(group35<false>,p);check((group35<false,true>),old);
    }
    puts("6561 codes x 64 inputs vs scalar, 34816 scaled outputs per variant vs V33");
}
