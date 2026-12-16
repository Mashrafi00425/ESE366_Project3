// P3 inference partitioner; original P2 kernels are included without changing their source.
#define main project2_main
#include "../baseline/fnn_cuda.cu"
#undef main
#undef CHECK
#define CHECK(call) do { cudaError_t _ce=(call); if(_ce!=cudaSuccess) throw std::runtime_error(std::string(cudaGetErrorString(_ce))+" at "+__FILE__+":"+std::to_string(__LINE__)); } while(0)
#include <cuda_fp16.h>
#include "cpu.hpp"
#include <sstream>
#include <thread>
#include <future>
#include <memory>
#include <tuple>

struct Config{int mask=31,tile=16,threads=256,grid=100,unroll=1,fast=1,half=0,baseline=0;};
static int divup(int n,int d){return (n+d-1)/d;}
__global__ void to_half(const float*x,__half*y,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]=__float2half_rn(x[i]);}
__device__ inline float val(float x){return x;}
__device__ inline float val(__half x){return __half2float(x);}
// Flattened logical tile grid, physical grid-stride scheduling. All threads reach barriers.
template<int T,bool U,typename V> __global__ void tiled(const V*a,const V*w,float*z,int b,int n,int k){
 __shared__ V A[T][T],W[T][T]; int nx=(n+T-1)/T, total=nx*((b+T-1)/T);
 for(int q=blockIdx.x;q<total;q+=gridDim.x){int row=(q/nx)*T+threadIdx.y,col=(q%nx)*T+threadIdx.x;float sum=0;
  for(int base=0;base<k;base+=T){int ak=base+threadIdx.x,wk=base+threadIdx.y;
   A[threadIdx.y][threadIdx.x]=(row<b&&ak<k)?a[row*k+ak]:V(0.0f);
   W[threadIdx.y][threadIdx.x]=(wk<k&&col<n)?w[wk*n+col]:V(0.0f);
   __syncthreads();if(U){
    #pragma unroll
    for(int j=0;j<T;j++)sum+=val(A[threadIdx.y][j])*val(W[j][threadIdx.x]);
   }else{
    #pragma unroll 1
    for(int j=0;j<T;j++)sum+=val(A[threadIdx.y][j])*val(W[j][threadIdx.x]);}
   __syncthreads();}
  if(row<b&&col<n)z[row*n+col]=sum;
 }
}
__global__ void elements(int s,const float*a,const float*bias,float*z,int b,int h,bool fast){
 int n=s==1?h:C, count=s==4?b:b*n;
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=gridDim.x*blockDim.x){
  if(s==4){float mx=-INFINITY,sum=0;for(int j=0;j<C;j++)mx=fmaxf(mx,a[i*C+j]);for(int j=0;j<C;j++){float x=a[i*C+j]-mx;float e=fast?__expf(x):expf(x);z[i*C+j]=e;sum+=e;}for(int j=0;j<C;j++)z[i*C+j]/=sum;}
  else{float v=a[i]+bias[i%n];z[i]=s==1?fmaxf(v,0):v;}
 }
}
struct Resource{int regs=0,shared=0,active=0,threads=0,blocks=0,barriers=0;};
template<int T,bool U,typename V> Resource launch_mm(const V*a,const V*w,float*z,int b,int n,int k,const Config&c,cudaStream_t st,bool query){
 int logical=divup(b,T)*divup(n,T),blocks=std::max(1,divup(logical*c.grid,100));
 if(!query){tiled<T,U,V><<<blocks,dim3(T,T),0,st>>>(a,w,z,b,n,k);CHECK(cudaGetLastError());return {};}
 cudaFuncAttributes f{};int active=0;CHECK(cudaFuncGetAttributes(&f,tiled<T,U,V>));CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,tiled<T,U,V>,T*T,0));return {f.numRegs,int(f.sharedSizeBytes),active,T*T,blocks,2*divup(k,T)*divup(logical,blocks)};
}
template<typename V> Resource dispatch(const V*a,const V*w,float*z,int b,int n,int k,const Config&c,cudaStream_t st,bool q=false){
 #define CASE(T) case T: return c.unroll?launch_mm<T,true,V>(a,w,z,b,n,k,c,st,q):launch_mm<T,false,V>(a,w,z,b,n,k,c,st,q)
 switch(c.tile){CASE(6);CASE(8);CASE(10);CASE(12);CASE(16);CASE(20);CASE(24);CASE(32);default:throw std::runtime_error("unsupported tile");}
 #undef CASE
}
struct Engine{
 const Model&m;int b;Config c;cudaStream_t st{};float *g[6]{},*gw1{},*gb1{},*gw2{},*gb2{};__half *hw1{},*hw2{},*ha{};
 std::vector<float> host[6],qw1,qw2,tmp;int n[6];bool gpu;
 Engine(const Model&model,int batch,Config conf):m(model),b(batch),c(conf),gpu(conf.mask!=0){
  n[0]=b*D;n[1]=n[2]=b*m.h;n[3]=n[4]=n[5]=b*C;for(int i=0;i<6;i++)host[i].resize(n[i]);
  if(c.half){qw1=m.w1;qw2=m.w2;for(float&v:qw1)v=__half2float(__float2half_rn(v));for(float&v:qw2)v=__half2float(__float2half_rn(v));tmp.resize(std::max(n[0],n[2]));}
  if(!gpu)return;CHECK(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));for(int i=0;i<6;i++)CHECK(cudaMalloc((void**)&g[i],n[i]*sizeof(float)));
  auto upload=[&](float*&p,const std::vector<float>&v){CHECK(cudaMalloc((void**)&p,v.size()*4));CHECK(cudaMemcpy(p,v.data(),v.size()*4,cudaMemcpyHostToDevice));};
  upload(gw1,m.w1);upload(gb1,m.b1);upload(gw2,m.w2);upload(gb2,m.b2);
  if(c.half){CHECK(cudaMalloc((void**)&hw1,m.w1.size()*2));CHECK(cudaMalloc((void**)&hw2,m.w2.size()*2));CHECK(cudaMalloc((void**)&ha,std::max(n[0],n[2])*2));to_half<<<divup(m.w1.size(),256),256,0,st>>>(gw1,hw1,m.w1.size());to_half<<<divup(m.w2.size(),256),256,0,st>>>(gw2,hw2,m.w2.size());sync();}
 }
 ~Engine(){if(!gpu)return;for(auto p:g)cudaFree(p);for(void*p:{(void*)gw1,(void*)gb1,(void*)gw2,(void*)gb2,(void*)hw1,(void*)hw2,(void*)ha})if(p)cudaFree(p);cudaStreamDestroy(st);}
 void sync(){if(gpu)CHECK(cudaStreamSynchronize(st));}
 void move(int i,bool toGPU){if(toGPU)CHECK(cudaMemcpyAsync(g[i],host[i].data(),n[i]*4,cudaMemcpyHostToDevice,st));else{CHECK(cudaMemcpyAsync(host[i].data(),g[i],n[i]*4,cudaMemcpyDeviceToHost,st));sync();}}
 void cpu(int s){const float*a=host[s].data();float*z=host[s+1].data();if(s==0||s==2){int k=s==0?D:m.h,out=s==0?m.h:C;const float*w=s==0?m.w1.data():m.w2.data();if(c.half){for(int i=0;i<n[s];i++)tmp[i]=__half2float(__float2half_rn(a[i]));a=tmp.data();w=s==0?qw1.data():qw2.data();}cpu_mm(a,w,z,b,out,k);}else cpu_element(s,a,s==1?m.b1.data():m.b2.data(),z,b,m.h);}
 void dev(int s){if(s==0||s==2){int k=s==0?D:m.h,out=s==0?m.h:C;float*w=s==0?gw1:gw2;if(c.baseline)gemm(g[s],w,g[s==2?4:s+1],b,out,k,false,false,16,true,st);else if(c.half){to_half<<<divup(n[s],256),256,0,st>>>(g[s],ha,n[s]);dispatch(ha,s==0?hw1:hw2,g[s+1],b,out,k,c,st);}else dispatch(g[s],w,g[s+1],b,out,k,c,st);}
  else if(c.baseline&&s==1)reluBias<<<divup(n[2],256),256,0,st>>>(g[1],gb1,g[2],n[2],m.h);
  else if(c.baseline&&s==3){addBias<<<divup(n[4],256),256,0,st>>>(g[4],gb2,n[4],C);}
  else if(c.baseline&&s==4)softmaxVariant<false><<<divup(b,128),128,0,st>>>(g[4],g[5],b);
  else{int logical=divup(s==4?b:n[s+1],c.threads);int blocks=std::max(1,divup(logical*c.grid,100));elements<<<blocks,c.threads,0,st>>>(s,g[s],s==1?gb1:gb2,g[s+1],b,m.h,c.fast);}CHECK(cudaGetLastError());}
 Resource resource(int s){if(s==0||s==2){int k=s==0?D:m.h,out=s==0?m.h:C;return c.half?dispatch((__half*)nullptr,(__half*)nullptr,nullptr,b,out,k,c,st,true):dispatch((float*)nullptr,(float*)nullptr,nullptr,b,out,k,c,st,true);}cudaFuncAttributes f{};int active=0;CHECK(cudaFuncGetAttributes(&f,elements));CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,elements,c.threads,0));return {f.numRegs,int(f.sharedSizeBytes),active,c.threads,std::max(1,divup(divup(s==4?b:n[s+1],c.threads)*c.grid,100)),0};}
 const std::vector<float>& run(const float*x){std::copy(x,x+n[0],host[0].begin());bool prev=false;for(int s=0;s<5;s++){bool next=(c.mask>>s)&1;if(prev!=next)move(s,next);if(next)dev(s);else cpu(s);prev=next;}if(prev)move(5,false);return host[5];}
 // Exact P2 forward-only GPU timing: no copies, no softmax. Zero input as P2.
 double original_forward(){DeviceNetwork net(m.h,b,42);return inferenceMs(net,b,16,20);}
};
static Config read_config(char**v){Config c;c.mask=std::stoi(v[0]);c.tile=std::stoi(v[1]);c.threads=std::stoi(v[2]);c.grid=std::stoi(v[3]);c.unroll=std::stoi(v[4]);c.fast=std::stoi(v[5]);c.half=std::stoi(v[6]);c.baseline=std::stoi(v[7]);return c;}
static double median(std::vector<double>v){std::sort(v.begin(),v.end());return v[v.size()/2];}
static void profile(Engine&e){
 // Correct intermediate inputs from one CPU pass. Time each stage on resident operands.
 std::fill(e.host[0].begin(),e.host[0].end(),.25f);for(int s=0;s<5;s++)e.cpu(s);for(int s=0;s<6;s++)e.move(s,true);e.sync();
 cudaEvent_t a,z;CHECK(cudaEventCreate(&a));CHECK(cudaEventCreate(&z));
 for(int s=0;s<5;s++){std::vector<double> cpu,gpu;auto r=e.resource(s);e.dev(s);e.sync();for(int i=0;i<3;i++){double t=now_ms();e.cpu(s);cpu.push_back(now_ms()-t);CHECK(cudaEventRecord(a,e.st));for(int j=0;j<8;j++)e.dev(s);CHECK(cudaEventRecord(z,e.st));CHECK(cudaEventSynchronize(z));float ms;CHECK(cudaEventElapsedTime(&ms,a,z));gpu.push_back(ms/8);}
 std::cout<<"NODE,"<<s<<","<<median(cpu)<<","<<median(gpu)<<","<<r.regs<<","<<r.shared<<","<<r.active<<","<<r.threads<<","<<r.blocks<<","<<r.barriers<<"\n";}
 for(int s=0;s<6;s++){std::vector<double>up,down;for(int i=0;i<5;i++){double t=now_ms();e.move(s,true);e.sync();up.push_back(now_ms()-t);t=now_ms();e.move(s,false);down.push_back(now_ms()-t);}std::cout<<"EDGE,"<<s<<","<<e.n[s]*4<<","<<median(up)<<","<<median(down)<<"\n";}
 CHECK(cudaEventDestroy(a));CHECK(cudaEventDestroy(z));
}
int main(int argc,char**argv){try{
 if(argc==2&&std::string(argv[1])=="device"){int id;CHECK(cudaGetDevice(&id));cudaDeviceProp p{};CHECK(cudaGetDeviceProperties(&p,id));std::cout<<p.name<<","<<p.major<<","<<p.minor<<","<<p.multiProcessorCount<<","<<p.warpSize<<","<<p.maxThreadsPerMultiProcessor<<","<<p.regsPerMultiprocessor<<","<<p.sharedMemPerMultiprocessor<<","<<p.l2CacheSize<<","<<p.integrated<<","<<p.maxThreadsPerBlock<<","<<p.sharedMemPerBlock<<"\n";return 0;}
 if(argc<12)throw std::runtime_error("mode model batch mask tile threads grid unroll fast half baseline [data count offset workers]");
 std::string mode=argv[1];Model m=load_model(argv[2]);int b=std::stoi(argv[3]);Config c=read_config(argv+4);if(b<=0||b>1024||c.mask<0||c.mask>31||c.threads<=0||c.threads>1024||c.grid<=0||c.grid>200)throw std::runtime_error("invalid parameters");
 if(mode=="profile"){c.mask=31;Engine e(m,b,c);profile(e);return 0;}
 if(mode=="resident"){c.mask=31;Engine e(m,b,c);std::fill(e.host[0].begin(),e.host[0].end(),.25f);e.move(0,true);e.sync();for(int s=0;s<4;s++)e.dev(s);e.sync();cudaEvent_t a,z;CHECK(cudaEventCreate(&a));CHECK(cudaEventCreate(&z));CHECK(cudaEventRecord(a,e.st));for(int i=0;i<30;i++)for(int s=0;s<4;s++)e.dev(s);CHECK(cudaEventRecord(z,e.st));CHECK(cudaEventSynchronize(z));float ms;CHECK(cudaEventElapsedTime(&ms,a,z));CHECK(cudaEventDestroy(a));CHECK(cudaEventDestroy(z));std::cout<<"RESIDENT,"<<ms/30<<"\n";return 0;}
 if(mode=="old"){c.mask=31;Engine e(m,b,c);std::cout<<"OLD,"<<e.original_forward()<<"\n";return 0;}
 if(mode=="check"){std::vector<float>x(b*D);for(size_t i=0;i<x.size();i++)x[i]=float(i%251)/250;Config cc=c;cc.mask=0;Engine cpu(m,b,cc);auto ref=cpu.run(x.data());Engine e(m,b,c);auto p=e.run(x.data());float maxerr=0;for(size_t i=0;i<p.size();i++){if(!std::isfinite(p[i]))return 2;maxerr=std::max(maxerr,std::abs(p[i]-ref[i]));}std::cout<<"CHECK,"<<maxerr<<"\n";return maxerr>0.005f?3:0;}
 if(mode!="run"||argc<16)throw std::runtime_error("run requires data count offset workers");int count=std::stoi(argv[13]),offset=std::stoi(argv[14]),workers=std::stoi(argv[15]);if(count<b||count%b||workers<1||workers>2||count/b<workers)throw std::runtime_error("count must be a positive multiple of batch; workers 1 or 2");auto data=load_images(argv[12],count,offset);int jobs=count/b;
 std::vector<std::unique_ptr<Engine>> engines;for(int i=0;i<workers;i++){engines.emplace_back(new Engine(m,b,c));engines.back()->run(data.x.data());engines.back()->run(data.x.data());}
 auto work=[&](int lane){Engine&e=*engines[lane];std::vector<double> lat;int correct=0;double loss=0;double start=now_ms();for(int q=lane;q<jobs;q+=workers){double t=now_ms();auto&p=e.run(data.x.data()+size_t(q)*b*D);lat.push_back(now_ms()-t);for(int i=0;i<b;i++){auto first=p.begin()+i*C;int pred=std::max_element(first,first+C)-first,y=data.y[q*b+i];correct+=(pred==y);loss-=std::log(std::max(p[i*C+y],1e-12f));}}return std::make_tuple(lat,correct,loss,now_ms()-start);};
 // Allocation and warmup are excluded. Wall time spans all workers and includes CPU evaluation.
 std::vector<double> lat;int correct=0;double loss=0,elapsed=0; double wall=now_ms();if(workers==1){std::tie(lat,correct,loss,elapsed)=work(0);}else{auto f=std::async(std::launch::async,work,0);auto r=work(1);auto l=f.get();lat=std::get<0>(l);auto&v=std::get<0>(r);lat.insert(lat.end(),v.begin(),v.end());correct=std::get<1>(l)+std::get<1>(r);loss=std::get<2>(l)+std::get<2>(r);elapsed=std::max(std::get<3>(l),std::get<3>(r));} elapsed=now_ms()-wall;
 std::cout<<"RUN,"<<median(lat)<<","<<count/elapsed*1000<<","<<double(correct)/count<<","<<loss/count<<","<<count<<","<<elapsed<<"\n";return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
