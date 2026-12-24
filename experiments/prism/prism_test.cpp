#include "kernels.hpp"
#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml-alloc.h>
#include <cstring>
ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type();
extern "C" int bonsai_gate_up(const int8_t*,int,float*);
constexpr int D=K*G;
int main(){
 ggml_cpu_init();
 Data dat;
 auto ctx=ggml_init({32<<20,nullptr,false});
 auto wc=ggml_init({1<<20,nullptr,true});
 auto rep=ggml_backend_cpu_repack_buffer_type();
 auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,D,1);
 auto gf=ggml_new_graph(ctx);
 ggml_tensor *w[2],*y[2];
 for(int j:{0,1}) w[j]=ggml_new_tensor_2d(wc,GGML_TYPE_PQ2_0,D,M);
 auto buf=ggml_backend_alloc_ctx_tensors_from_buft(wc,rep);
 for(int j:{0,1}){
    if(!w[j]->extra) throw runtime_error("no repack");
    ifstream f(j?"up.bin":"gate.bin",ios::binary);
    vector<uint8_t> in(ggml_row_size(GGML_TYPE_PTQ1_0,D)*M),pq(ggml_nbytes(w[j]));
    if(!f.read((char*)in.data(),in.size())) throw runtime_error("input");
    auto src=ggml_get_type_traits(GGML_TYPE_PTQ1_0),dst=ggml_get_type_traits(GGML_TYPE_PQ2_0);
    vector<float> a(D),b(D);
    for(int r=0;r<M;r++){
       src->to_float(in.data()+r*in.size()/M,a.data(),D);
       auto p=pq.data()+r*pq.size()/M;
       dst->from_float_ref(a.data(),p,D);
       dst->to_float(p,b.data(),D);
       if(a!=b) throw runtime_error("different weights");
    }
    ggml_backend_tensor_set(w[j],pq.data(),0,pq.size());
    y[j]=ggml_mul_mat(ctx,w[j],x);
    ggml_build_forward_expand(gf,y[j]);
 }
 auto plan=ggml_graph_plan(gf,1,nullptr);
 vector<uint8_t> work(plan.work_size);plan.work_data=work.data();
 cerr<<ggml_backend_buft_name(rep)<<" work_size "<<work.size()<<" nthreads "<<plan.n_threads<<endl;
 vector<int8_t> xi(D);
 vector<float> v(N),lut(N);
 mt19937 gen(1777);
 vector<int> order{0,1,2};
 vector<double> times[3]; double worst[2]={};
 for(int it=-3;it<41;it++){
   for(int k=0;k<D;k++) ((float*)x->data)[k]=xi[k]=k%32?int(gen()%255)-127:-127;
   shuffle(order.begin(),order.end(),gen);
   for(auto op:order){
     auto st=chrono::steady_clock::now();
     if(op==0){if(ggml_graph_compute(gf,&plan)!=GGML_STATUS_SUCCESS)abort();}
     if(op==1)run_q2(dat,xi.data(),v.data(),N);
     if(op==2 && bonsai_gate_up(xi.data(),1,lut.data()))abort();
     if(it>=0)times[op].push_back(chrono::duration<double,milli>(chrono::steady_clock::now()-st).count());
   }
   for(int op:{0,1}){
     double diff=0,base=0;
     for(int k=0;k<N;k++){
       double z=((float*)y[k/M]->data)[k%M],d=z-(op?lut[k]:v[k]);
       diff+=d*d;base+=z*z;
     }
     if(!isfinite(diff/base))abort();
     worst[op]=max(worst[op],sqrt(diff/base));
   }
 }
 for(auto &t:times){sort(t.begin(),t.end()); cout<<t[10]<<" "<<t[20]<<" "<<t[30]<<endl;}
 cout<<"errors "<<worst[0]<<" "<<worst[1]<<endl;
 ggml_backend_buffer_free(buf);ggml_free(wc);ggml_free(ctx);
}
