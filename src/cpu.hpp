#pragma once
#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <fstream>
#include <cstring>
#include <cstdint>
#include <string>
#include <chrono>
constexpr int D=3072,C=10;
struct Model { int h; std::vector<float> w1,b1,w2,b2; };
inline Model load_model(const std::string& file) {
 std::ifstream f(file,std::ios::binary); char magic[8]{}; uint32_t d=0,h=0,c=0;
 f.read(magic,8); f.read((char*)&d,4); f.read((char*)&h,4); f.read((char*)&c,4);
 if(!f || std::memcmp(magic,"E366FNN",8) || d!=D || c!=C || h==0 || h>4096) throw std::runtime_error("Invalid checkpoint "+file);
 Model m{int(h),std::vector<float>(D*h),std::vector<float>(h),std::vector<float>(h*C),std::vector<float>(C)};
 for(auto p:{&m.w1,&m.b1,&m.w2,&m.b2}) { f.read((char*)p->data(),p->size()*4); if(!f) throw std::runtime_error("Truncated checkpoint"); }
 if(f.peek()!=EOF) throw std::runtime_error("Unexpected checkpoint bytes"); return m;
}
struct Images { std::vector<float> x; std::vector<int> y; };
inline Images load_images(const std::string& path,int n,int offset=0) {
 std::ifstream f(path,std::ios::binary); if(!f) throw std::runtime_error("Missing "+path);
 f.seekg((long long)offset*(D+1)); Images a; a.x.resize(size_t(n)*D); a.y.resize(n); unsigned char r[D+1];
 for(int i=0;i<n;i++){ f.read((char*)r,D+1); if(!f || r[0]>=C) throw std::runtime_error("Bad CIFAR record"); a.y[i]=r[0]; for(int j=0;j<D;j++) a.x[size_t(i)*D+j]=r[j+1]/255.f; } return a;
}
// Row-major i-k-j order for contiguous access to W and output. Parallelism is across independent rows.
inline void cpu_mm(const float*a,const float*w,float*z,int b,int n,int k) {
 #pragma omp parallel for if(b>=8) schedule(static)
 for(int i=0;i<b;i++){ float* row=z+i*n; std::fill(row,row+n,0.f); for(int t=0;t<k;t++){ float v=a[i*k+t]; const float* wr=w+t*n;
 #pragma omp simd
 for(int j=0;j<n;j++) row[j]+=v*wr[j]; }}
}
inline void cpu_element(int s,const float*a,const float*bias,float*z,int b,int h) {
 int n=s==1?h:C;
 for(int i=0;i<b;i++) { if(s==4){float mx=*std::max_element(a+i*C,a+(i+1)*C),sum=0;for(int j=0;j<C;j++){z[i*C+j]=std::exp(a[i*C+j]-mx);sum+=z[i*C+j];}for(int j=0;j<C;j++) z[i*C+j]/=sum;}
 else for(int j=0;j<n;j++){float v=a[i*n+j]+bias[j];z[i*n+j]=s==1?std::max(v,0.f):v;}}
}
inline double now_ms(){ return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
