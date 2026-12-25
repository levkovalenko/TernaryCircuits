#pragma once
struct State79 {
    std::vector<float> energy,previous,answer;
    int epoch=-1;
};
static std::unordered_map<const void *,State79> saved79;
static void prepare79(void *dest,const uint8_t *src,int rows,int ng){
    auto &st=saved79[dest];
    std::vector<double> e(ng);
    for(int r=0;r<rows;r++) for(int g=0;g<ng;g++){
        const auto p=src+(size_t(r)*ng+g)*28;
        uint8_t u[128];
        unpack(p,u);
        int count=0;
        for(auto v:u) count+=v!=1;
        double scale=_cvtsh_ss(get(p+26));
        e[g]+=scale*scale*count;
    }
    st.energy.assign(e.begin(),e.end());
    st.epoch=-1;
}
// All callers use one inference thread. A change of epoch invalidates history.
static void dynamic79(const Seven42 *t,int rows,int ng,block_q8_0 *q,
                      const float *x,float *y,const char *name,int epoch){
    auto &st=saved79.at(t);
    const int width=128*ng;
    const bool hist=!strcmp(name,"history");
    const int count=!strcmp(name,"one")?1:ng/8;
    GGML_ASSERT(ng<=136 && count>0 && int(st.energy.size())==ng);
    alignas(64) float residual[136*128];
    float alpha=0;
    if(hist && st.epoch==epoch){
        double cross=0,norm=0;
        for(int g=0;g<ng;g++){
            double a=0,b=0;
            for(int j=128*g;j<128*(g+1);j++){
                a+=x[j]*st.previous[j];
                b+=st.previous[j]*st.previous[j];
            }
            cross+=a*st.energy[g]; norm+=b*st.energy[g];
        }
        if(norm>0) alpha=float(cross/norm);
        for(int j=0;j<width;j++) residual[j]=x[j]-alpha*st.previous[j];
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(residual,q,width);
        for(int j=0;j<rows;j++) y[j]=alpha*st.answer[j];
    }else std::fill_n(y,rows,0.f);
    std::pair<float,int> scores[136];
    for(int g=0;g<ng;g++){
        float energy=0;
        for(int h=0;h<4;h++){
            const auto &v=q[4*g+h];
            int sum=0;
            for(int j=0;j<32;j++) sum+=int(v.qs[j])*v.qs[j];
            float d=_cvtsh_ss(v.d);
            energy+=d*d*sum;
        }
        scores[g]={energy*st.energy[g],g};
    }
    std::nth_element(scores,scores+count,scores+ng);
    bool skip[136]={};
    for(int j=0;j<count;j++) skip[scores[j].second]=true;
    for(int g=0;g<ng;g++) if(!skip[g])
        seven42<1>(t+g*(rows/16),rows/16,q+4*g,4*ng,&y);
    if(hist){
        st.previous.assign(x,x+width);
        st.answer.assign(y,y+rows);
        st.epoch=epoch;
    }
}
