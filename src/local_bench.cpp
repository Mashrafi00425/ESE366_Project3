#include "cpu.hpp"
#include <iostream>
#include <random>
#include <iomanip>
#include <array>
#include <numeric>
#include <omp.h>
static float q(float v){return float((_Float16)v);}
struct Engine {
 const Model &m; int b; bool half; std::array<std::vector<float>,6> a; std::vector<float> w1,w2,tmp;
 Engine(const Model&mm,int bb,bool hh):m(mm),b(bb),half(hh),w1(m.w1),w2(m.w2),tmp(b*D){int n[]={D,m.h,m.h,C,C,C};for(int i=0;i<6;i++)a[i].resize(b*n[i]);if(half){for(auto&v:w1)v=q(v);for(auto&v:w2)v=q(v);}}
 void stage(int i){auto *in=a[i].data();auto*out=a[i+1].data();if(i==0||i==2){int k=i==0?D:m.h,n=i==0?m.h:C;if(half){for(int j=0;j<b*k;j++)tmp[j]=q(in[j]);in=tmp.data();}cpu_mm(in,i==0?w1.data():w2.data(),out,b,n,k);}else cpu_element(i,in,i==1?m.b1.data():m.b2.data(),out,b,m.h);}
 void run(){for(int i=0;i<5;i++)stage(i);}
};
static double med(std::vector<double> v){std::sort(v.begin(),v.end());return v[v.size()/2];}
int main(){omp_set_num_threads(3);omp_set_dynamic(0);std::cout<<std::setprecision(10)<<"h,batch,precision,median_ms,gemm1_ms,relu_ms,gemm2_ms,bias_ms,softmax_ms,samples,agreement,max_probability_error,mean_abs_probability_error,max_sum_error\n";for(int h:{64,128,256}){auto m=load_model("models/h"+std::to_string(h)+".bin");for(int b:{1,16,64}){Engine f(m,b,false),g(m,b,true);std::mt19937 rng(366);std::uniform_int_distribution<int> u(0,255);int samples=256,match=0;double maxerr=0,mae=0,sumerr=0;for(int offset=0;offset<samples;offset+=b){for(auto&v:f.a[0])v=u(rng)/255.f;g.a[0]=f.a[0];f.run();g.run();for(int j=0;j<b;j++){auto x=f.a[5].begin()+j*C,y=g.a[5].begin()+j*C;match+=std::max_element(x,x+C)-x==std::max_element(y,y+C)-y;double sum=0;for(int k=0;k<C;k++){double e=std::abs(x[k]-y[k]);maxerr=std::max(maxerr,e);mae+=e;sum+=y[k];if(!std::isfinite(y[k]))return 2;}sumerr=std::max(sumerr,std::abs(sum-1));}}
 for(auto *eng:{&f,&g}){std::vector<double> full;std::array<std::vector<double>,5> stage;for(int r=0;r<5;r++)eng->run();for(int r=0;r<41;r++){double t=now_ms();eng->run();full.push_back(now_ms()-t);for(int i=0;i<5;i++){t=now_ms();eng->stage(i);stage[i].push_back(now_ms()-t);}}std::cout<<h<<','<<b<<','<<(eng->half?"FP16_operands_FP32_accum":"FP32")<<','<<med(full);for(auto&v:stage)std::cout<<','<<med(v);std::cout<<','<<samples<<','<<(eng->half?double(match)/samples:1)<<','<<(eng->half?maxerr:0)<<','<<(eng->half?mae/(samples*C):0)<<','<<(eng->half?sumerr:0)<<'\n';}}}}
