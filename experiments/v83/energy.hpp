#pragma once
// Restrict omission to FFN projections. The same per-matrix cap
// and per-group importance formula apply to every prompt.
static void energy83(const Seven42 *t,int rows,int ng,const block_q8_0 *q,float *y){
    const auto &e=saved79.at(t).energy;
    std::pair<double,int> scores[136];
    double total=0;
    for(int g=0;g<ng;g++){
        double norm=0;
        for(int h=0;h<4;h++){
            auto &v=q[4*g+h];
            int sum=0;
            for(auto x:v.qs) sum+=int(x)*x;
            double d=_cvtsh_ss(v.d);
            norm+=d*d*sum;
        }
        scores[g]={norm*e[g],g};
        total+=scores[g].first;
    }
    int limit=ng/8;
    std::partial_sort(scores,scores+limit,scores+ng);
    double spent=0;
    bool skip[136]={};
    for(int j=0;j<limit;j++){
        spent+=scores[j].first;
        if(spent>total*cap83/1000) break;
        skip[scores[j].second]=true;
    }
    std::fill_n(y,rows,0.f);
    for(int g=0;g<ng;g++) if(!skip[g])
        seven42<1>(t+g*(rows/16),rows/16,q+4*g,4*ng,&y);
}
