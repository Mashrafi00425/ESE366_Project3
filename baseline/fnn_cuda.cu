// ESE 366 - CUDA feedforward image classification and performance experiments.
// Matrix multiplication is adapted from the author's ESE 366 Project 1.
// Main deliverable: CIFAR-10 image classification. Music experiment is separate.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess) { \
  std::cerr << "CUDA error: " << cudaGetErrorString(e) << " at " << __FILE__ \
            << ":" << __LINE__ << std::endl; std::exit(EXIT_FAILURE); } } while(0)

namespace fs = std::filesystem;
constexpr int INPUT=3072, CLASSES=10;
constexpr const char* CLASS_NAME[10]={"airplane","automobile","bird","cat","deer",
    "dog","frog","horse","ship","truck"};

// Row-major: logical A is M x K, B is K x N; optional transposes are views,
// not temporary matrix copies. Adapted from the original Project 1 16x16 tile.
__global__ void gemmNaive(const float* A,const float* B,float* C,
                          int M,int N,int K,bool transA,bool transB) {
    int row=blockIdx.y*blockDim.y+threadIdx.y;
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    if(row<M && col<N) {
        float sum=0.0f;
        for(int k=0;k<K;++k) {
            float a=transA?A[k*M+row]:A[row*K+k];
            float b=transB?B[col*K+k]:B[k*N+col];
            sum+=a*b;
        }
        C[row*N+col]=sum;
    }
}

template<int TILE,bool UNROLL>
__global__ void gemmTiled(const float* A,const float* B,float* C,
                          int M,int N,int K,bool transA,bool transB) {
    __shared__ float As[TILE][TILE], Bs[TILE][TILE];
    int row=blockIdx.y*TILE+threadIdx.y;
    int col=blockIdx.x*TILE+threadIdx.x;
    float sum=0.0f;
    for(int t=0;t<(K+TILE-1)/TILE;++t) {
        int ak=t*TILE+threadIdx.x, bk=t*TILE+threadIdx.y;
        As[threadIdx.y][threadIdx.x]=(row<M && ak<K)?
            (transA?A[ak*M+row]:A[row*K+ak]):0.0f;
        Bs[threadIdx.y][threadIdx.x]=(bk<K && col<N)?
            (transB?B[col*K+bk]:B[bk*N+col]):0.0f;
        __syncthreads();
        if(UNROLL) {
            #pragma unroll
            for(int k=0;k<TILE;++k) sum+=As[threadIdx.y][k]*Bs[k][threadIdx.x];
        } else {
            #pragma unroll 1
            for(int k=0;k<TILE;++k) sum+=As[threadIdx.y][k]*Bs[k][threadIdx.x];
        }
        __syncthreads();
    }
    if(row<M && col<N) C[row*N+col]=sum;
}

void gemm(const float* a,const float* b,float* c,int M,int N,int K,
          bool ta=false,bool tb=false,int tile=16,bool unroll=true,cudaStream_t stream=0) {
    if(tile==8) {
        dim3 bdim(8,8),gdim((N+7)/8,(M+7)/8);
        if(unroll) gemmTiled<8,true><<<gdim,bdim,0,stream>>>(a,b,c,M,N,K,ta,tb);
        else gemmTiled<8,false><<<gdim,bdim,0,stream>>>(a,b,c,M,N,K,ta,tb);
    } else if(tile==32) {
        dim3 bdim(32,32),gdim((N+31)/32,(M+31)/32);
        if(unroll) gemmTiled<32,true><<<gdim,bdim,0,stream>>>(a,b,c,M,N,K,ta,tb);
        else gemmTiled<32,false><<<gdim,bdim,0,stream>>>(a,b,c,M,N,K,ta,tb);
    } else {
        dim3 bdim(16,16),gdim((N+15)/16,(M+15)/16);
        if(unroll) gemmTiled<16,true><<<gdim,bdim,0,stream>>>(a,b,c,M,N,K,ta,tb);
        else gemmTiled<16,false><<<gdim,bdim,0,stream>>>(a,b,c,M,N,K,ta,tb);
    }
    CHECK(cudaGetLastError());
}

__global__ void reluBias(const float* z,const float* bias,float* a,int n,int cols) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) a[i]=fmaxf(z[i]+bias[i%cols],0.0f);
}
__global__ void addBias(float* z,const float* bias,int n,int cols) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) z[i]+=bias[i%cols];
}
// Uses numerically stabilized softmax; gradient averaged over the mini-batch.
__global__ void softmaxLoss(const float* logits,const unsigned char* labels,
                            float* dz,float* losses,int* correct,int rows) {
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r>=rows) return;
    float high=-1e30f; int argmax=0;
    for(int j=0;j<CLASSES;++j) if(logits[r*CLASSES+j]>high) {
        high=logits[r*CLASSES+j]; argmax=j;
    }
    float denom=0.0f;
    for(int j=0;j<CLASSES;++j) denom+=__expf(logits[r*CLASSES+j]-high);
    int label=(int)labels[r];
    float prob=fmaxf(__expf(logits[r*CLASSES+label]-high)/denom,1e-12f);
    losses[r]=-logf(prob);
    correct[r]=(argmax==label)?1:0;
    for(int j=0;j<CLASSES;++j) {
        float p=__expf(logits[r*CLASSES+j]-high)/denom;
        dz[r*CLASSES+j]=(p-(j==label?1.0f:0.0f))/rows;
    }
}
__global__ void reluBackward(float* dz,const float* a,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && a[i]<=0.0f) dz[i]=0.0f;
}
__global__ void weightSGD(float* w,const float* dw,int n,float lr) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) w[i]-=lr*dw[i];
}
__global__ void biasSGD(float* b,const float* dz,int rows,int cols,float lr) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<cols) {
        float sum=0.0f;
        for(int r=0;r<rows;++r) sum+=dz[r*cols+j];
        b[j]-=lr*sum;
    }
}

template<bool FAST>
__global__ void softmaxVariant(const float* logits,float* probs,int rows) {
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r>=rows) return;
    float high=-1e30f;
    for(int j=0;j<CLASSES;++j) high=fmaxf(high,logits[r*CLASSES+j]);
    float denom=0;
    for(int j=0;j<CLASSES;++j) {
        float x=logits[r*CLASSES+j]-high;
        denom+=FAST?__expf(x):expf(x);
    }
    for(int j=0;j<CLASSES;++j) {
        float x=logits[r*CLASSES+j]-high;
        probs[r*CLASSES+j]=(FAST?__expf(x):expf(x))/denom;
    }
}

struct DataSet {
    std::vector<float> x;
    std::vector<unsigned char> y;
    size_t count() const { return y.size(); }
};
// CIFAR-10 binary records = 1 label + 3072 channel-first pixel bytes.
void appendCifar(DataSet& d,const std::string& file,int target) {
    std::ifstream in(file,std::ios::binary);
    if(!in) throw std::runtime_error("Missing CIFAR-10 file: "+file);
    std::array<unsigned char,INPUT+1> record{};
    while((int)d.count()<target && in.read((char*)record.data(),record.size())) {
        if(record[0]>=CLASSES) throw std::runtime_error("Invalid label in "+file);
        d.y.push_back(record[0]);
        for(int i=0;i<INPUT;++i) d.x.push_back(record[i+1]/255.0f);
    }
}
DataSet loadCifarTraining(const std::string& dir,int target) {
    DataSet d;
    d.x.reserve((size_t)target*INPUT); d.y.reserve(target);
    for(int file=1;file<=5 && (int)d.count()<target;++file)
        appendCifar(d,dir+"/data_batch_"+std::to_string(file)+".bin",target);
    if((int)d.count()!=target) throw std::runtime_error("Not enough CIFAR training examples");
    return d;
}
DataSet loadCifarTest(const std::string& dir,int target) {
    DataSet d;d.x.reserve((size_t)target*INPUT);d.y.reserve(target);
    appendCifar(d,dir+"/test_batch.bin",target);
    if((int)d.count()!=target) throw std::runtime_error("Not enough CIFAR test examples");
    return d;
}

struct Prediction {int actual, predicted;float confidence;};
struct Evaluation {
    int confusion[CLASSES][CLASSES]{};
    std::vector<Prediction> predictions;
};
struct CheckpointHeader {char magic[8];uint32_t input,hidden,classes;};

struct DeviceNetwork {
    int hidden,batch;
    float *x{},*w1{},*b1{},*w2{},*b2{},*z1{},*a1{},*logits{};
    float *dz2{},*dz1{},*dw1{},*dw2{},*loss{};
    unsigned char *labels{};
    int *correct{};
    std::vector<float> hloss, hlogits;
    std::vector<int> hcorrect;

    DeviceNetwork(int h,int maxbatch,int seed):hidden(h),batch(maxbatch),
        hloss(maxbatch),hlogits((size_t)maxbatch*CLASSES),hcorrect(maxbatch) {
        auto alloc=[](float*&p,size_t n){ CHECK(cudaMalloc((void**)&p,n*sizeof(float))); };
        alloc(x,(size_t)batch*INPUT);alloc(w1,(size_t)INPUT*hidden);alloc(b1,hidden);
        alloc(w2,(size_t)hidden*CLASSES);alloc(b2,CLASSES);
        alloc(z1,(size_t)batch*hidden);alloc(a1,(size_t)batch*hidden);
        alloc(logits,(size_t)batch*CLASSES);alloc(dz2,(size_t)batch*CLASSES);
        alloc(dz1,(size_t)batch*hidden);alloc(dw1,(size_t)INPUT*hidden);
        alloc(dw2,(size_t)hidden*CLASSES);alloc(loss,batch);
        CHECK(cudaMalloc((void**)&labels,batch*sizeof(unsigned char)));
        CHECK(cudaMalloc((void**)&correct,batch*sizeof(int)));
        std::mt19937 random(seed);std::normal_distribution<float> normal(0.0f,1.0f);
        std::vector<float> init1((size_t)INPUT*hidden),init2((size_t)hidden*CLASSES);
        for(float&v:init1) v=normal(random)*std::sqrt(2.0f/INPUT);
        for(float&v:init2) v=normal(random)*std::sqrt(1.0f/hidden);
        CHECK(cudaMemcpy(w1,init1.data(),init1.size()*sizeof(float),cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(w2,init2.data(),init2.size()*sizeof(float),cudaMemcpyHostToDevice));
        CHECK(cudaMemset(b1,0,hidden*sizeof(float))); CHECK(cudaMemset(b2,0,CLASSES*sizeof(float)));
    }
    ~DeviceNetwork() {
        for(void*p:{(void*)x,(void*)w1,(void*)b1,(void*)w2,(void*)b2,(void*)z1,
                    (void*)a1,(void*)logits,(void*)dz2,(void*)dz1,(void*)dw1,
                    (void*)dw2,(void*)loss,(void*)labels,(void*)correct}) if(p) cudaFree(p);
    }
    DeviceNetwork(const DeviceNetwork&)=delete;
    DeviceNetwork& operator=(const DeviceNetwork&)=delete;
    void forward(int B,int tile=16) {
        gemm(x,w1,z1,B,hidden,INPUT,false,false,tile);
        reluBias<<<(B*hidden+255)/256,256>>>(z1,b1,a1,B*hidden,hidden);
        gemm(a1,w2,logits,B,CLASSES,hidden,false,false,tile);
        addBias<<<(B*CLASSES+255)/256,256>>>(logits,b2,B*CLASSES,CLASSES);
        CHECK(cudaGetLastError());
    }
    // Returns mini-batch mean loss / fraction correct; optional full predictions.
    std::pair<double,double> step(const float* hostX,const unsigned char* hostY,
                                  int B,bool training,float lr,int tile,
                                  Evaluation* detail=nullptr) {
        CHECK(cudaMemcpy(x,hostX,(size_t)B*INPUT*sizeof(float),cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(labels,hostY,B*sizeof(unsigned char),cudaMemcpyHostToDevice));
        forward(B,tile);
        softmaxLoss<<<(B+63)/64,64>>>(logits,labels,dz2,loss,correct,B);
        if(training) {
            // Forward: Z1=XW1+b1, A1=ReLU(Z1), Z2=A1W2+b2.
            // Backprop: dZ2=(softmax(Z2)-onehot(Y))/B.
            // dW2=A1^T dZ2, dZ1=(dZ2 W2^T) .* ReLU'(Z1), dW1=X^T dZ1.
            gemm(a1,dz2,dw2,hidden,CLASSES,B,true,false,tile);
            gemm(dz2,w2,dz1,B,hidden,CLASSES,false,true,tile);
            reluBackward<<<(B*hidden+255)/256,256>>>(dz1,a1,B*hidden);
            gemm(x,dz1,dw1,INPUT,hidden,B,true,false,tile);
            weightSGD<<<((size_t)INPUT*hidden+255)/256,256>>>(w1,dw1,INPUT*hidden,lr);
            weightSGD<<<(hidden*CLASSES+255)/256,256>>>(w2,dw2,hidden*CLASSES,lr);
            biasSGD<<<(hidden+255)/256,256>>>(b1,dz1,B,hidden,lr);
            biasSGD<<<(CLASSES+255)/256,256>>>(b2,dz2,B,CLASSES,lr);
        }
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(hloss.data(),loss,B*sizeof(float),cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(hcorrect.data(),correct,B*sizeof(int),cudaMemcpyDeviceToHost));
        if(detail) CHECK(cudaMemcpy(hlogits.data(),logits,(size_t)B*CLASSES*sizeof(float),cudaMemcpyDeviceToHost));
        double losses=0;int nCorrect=0;
        for(int i=0;i<B;++i) {
            losses+=hloss[i];nCorrect+=hcorrect[i];
            if(detail) {
                float best=-1e30f;int argmax=0;
                for(int j=0;j<CLASSES;++j) if(hlogits[(size_t)i*CLASSES+j]>best) {
                    best=hlogits[(size_t)i*CLASSES+j];argmax=j;
                }
                double s=0;
                for(int j=0;j<CLASSES;++j) s+=std::exp(hlogits[(size_t)i*CLASSES+j]-best);
                float confidence=1.0f/(float)s;
                ++detail->confusion[hostY[i]][argmax];
                detail->predictions.push_back({hostY[i],argmax,confidence});
            }
        }
        return {losses/B,(double)nCorrect/B};
    }
    std::array<float,CLASSES> predict(const float* single,int tile) {
        CHECK(cudaMemcpy(x,single,INPUT*sizeof(float),cudaMemcpyHostToDevice));
        forward(1,tile);
        std::array<float,CLASSES> raw{};
        CHECK(cudaMemcpy(raw.data(),logits,sizeof(float)*CLASSES,cudaMemcpyDeviceToHost));
        float high=*std::max_element(raw.begin(),raw.end()), sum=0.0f;
        for(float&f:raw) {f=std::exp(f-high);sum+=f;}
        for(float&f:raw) f/=sum;
        return raw;
    }
    void save(const std::string& file) {
        std::ofstream out(file,std::ios::binary);
        if(!out) throw std::runtime_error("Cannot write checkpoint: "+file);
        CheckpointHeader header{};
        std::memcpy(header.magic,"E366FNN",8);
        header.input=INPUT;header.hidden=hidden;header.classes=CLASSES;
        out.write((char*)&header,sizeof(header));
        auto writeD=[&](float*dev,size_t n){
            std::vector<float> v(n);
            CHECK(cudaMemcpy(v.data(),dev,n*sizeof(float),cudaMemcpyDeviceToHost));
            out.write((char*)v.data(),n*sizeof(float));
        };
        writeD(w1,(size_t)INPUT*hidden);writeD(b1,hidden);
        writeD(w2,(size_t)hidden*CLASSES);writeD(b2,CLASSES);
        if(!out) throw std::runtime_error("Checkpoint write failed: "+file);
    }
    void load(const std::string& file) {
        std::ifstream in(file,std::ios::binary);
        if(!in) throw std::runtime_error("Cannot open checkpoint: "+file);
        CheckpointHeader header{};in.read((char*)&header,sizeof(header));
        if(!in || std::memcmp(header.magic,"E366FNN",8)!=0 || header.input!=INPUT ||
           header.hidden!=(unsigned)hidden || header.classes!=CLASSES)
            throw std::runtime_error("Checkpoint architecture mismatch or corrupt file");
        auto readD=[&](float*dev,size_t n){
            std::vector<float> v(n);
            in.read((char*)v.data(),n*sizeof(float));
            if(!in) throw std::runtime_error("Checkpoint truncated");
            CHECK(cudaMemcpy(dev,v.data(),n*sizeof(float),cudaMemcpyHostToDevice));
        };
        readD(w1,(size_t)INPUT*hidden);readD(b1,hidden);
        readD(w2,(size_t)hidden*CLASSES);readD(b2,CLASSES);
    }
};

struct EpochStat {double loss,accuracy,seconds;};
EpochStat runEpoch(DeviceNetwork& nn,const DataSet& ds,size_t start,size_t length,
                   bool training,float lr,int tile,std::mt19937& rng,Evaluation* detail=nullptr) {
    if(length==0 || start+length>ds.count()) throw std::runtime_error("Invalid dataset segment");
    std::vector<size_t> order(length);
    std::iota(order.begin(),order.end(),start);
    if(training) std::shuffle(order.begin(),order.end(),rng);
    std::vector<float> hostX((size_t)nn.batch*INPUT);
    std::vector<unsigned char> hostY(nn.batch);
    double totalLoss=0,totalCorrect=0;
    auto begin=std::chrono::steady_clock::now();
    for(size_t pos=0;pos<length;pos+=nn.batch) {
        int B=(int)std::min((size_t)nn.batch,length-pos);
        for(int i=0;i<B;++i) {
            size_t index=order[pos+i];
            std::memcpy(hostX.data()+(size_t)i*INPUT,ds.x.data()+index*INPUT,INPUT*sizeof(float));
            hostY[i]=ds.y[index];
        }
        auto batchStats=nn.step(hostX.data(),hostY.data(),B,training,lr,tile,detail);
        totalLoss+=batchStats.first*B;totalCorrect+=batchStats.second*B;
    }
    CHECK(cudaDeviceSynchronize());
    double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
    return {totalLoss/length,totalCorrect/length,seconds};
}

struct Args {
    std::string mode="train",data="data/cifar-10-batches-bin",output="results";
    std::string checkpoint="",image="";
    int train=10000,val=2000,test=2000,hidden=128,batch=64,epochs=4,extraEpochs=2;
    int tile=16,maxMatrix=1024,seed=42;
    float lr=0.03f;
};
void help() {
    std::cout<<"ESE 366 CUDA FNN, CIFAR-10\n"
             <<"Usage: ./fnn_cuda [--train|--benchmark|--sfu|--overlap|--selftest|--predict] [options]\n"
             <<" --data DIR         CIFAR binary folder (5 data batches and test_batch.bin)\n"
             <<" --out DIR          output folder (auto-created)\n"
             <<" --train-count N    number of training images (max 50000, default 10000)\n"
             <<" --val-count N      disjoint validation images (default 2000)\n"
             <<" --test-count N     official test images (default 2000)\n"
             <<" --hidden N         hidden neurons, default 128\n"
             <<" --batch N          mini-batch size, default 64\n"
             <<" --epochs N         initial epochs, default 4\n"
             <<" --extra-epochs N   continued-training epochs, default 2\n"
             <<" --tile N           CUDA tile size 8,16,32\n"
             <<" --lr X             SGD learning rate, default 0.03\n"
             <<" --max-matrix N     upper matrix benchmark size\n"
             <<" --checkpoint PATH  checkpoint path for --predict\n"
             <<" --image PATH       P6 PPM 32x32 RGB for --predict\n"
             <<" --seed N           random seed\n";
}
Args parseArgs(int argc,char**argv) {
    Args a;
    for(int i=1;i<argc;++i) {
        std::string s=argv[i];
        if(s=="--help") {help();std::exit(0);}
        if(s=="--train") a.mode="train";
        else if(s=="--benchmark") a.mode="benchmark";
        else if(s=="--sfu") a.mode="sfu";
        else if(s=="--overlap") a.mode="overlap";
        else if(s=="--selftest") a.mode="selftest";
        else if(s=="--predict") a.mode="predict";
        else {
            if(i+1>=argc) throw std::runtime_error("Missing value after "+s);
            std::string value=argv[++i];
            if(s=="--data") a.data=value;
            else if(s=="--out") a.output=value;
            else if(s=="--train-count") a.train=std::stoi(value);
            else if(s=="--val-count") a.val=std::stoi(value);
            else if(s=="--test-count") a.test=std::stoi(value);
            else if(s=="--hidden") a.hidden=std::stoi(value);
            else if(s=="--batch") a.batch=std::stoi(value);
            else if(s=="--epochs") a.epochs=std::stoi(value);
            else if(s=="--extra-epochs") a.extraEpochs=std::stoi(value);
            else if(s=="--tile") a.tile=std::stoi(value);
            else if(s=="--lr") a.lr=std::stof(value);
            else if(s=="--max-matrix") a.maxMatrix=std::stoi(value);
            else if(s=="--seed") a.seed=std::stoi(value);
            else if(s=="--checkpoint") a.checkpoint=value;
            else if(s=="--image") a.image=value;
            else throw std::runtime_error("Unknown argument: "+s);
        }
    }
    if(a.train<10 || a.train+a.val>50000 || a.val<1 || a.test<1 || a.test>10000 ||
       a.batch<1 || a.batch>4096 || a.hidden<1 || a.hidden>2048 || a.epochs<1 ||
       a.extraEpochs<1 || !(a.lr>0.0f) || a.maxMatrix<64 ||
       (a.tile!=8 && a.tile!=16 && a.tile!=32))
        throw std::runtime_error("Invalid options; use --help");
    return a;
}
void printDevice() {
    int id; CHECK(cudaGetDevice(&id));cudaDeviceProp p{};
    CHECK(cudaGetDeviceProperties(&p,id));
    std::cout<<"Device: "<<p.name<<"; CC "<<p.major<<"."<<p.minor
             <<"; SMs "<<p.multiProcessorCount<<"; RAM MiB "<<p.totalGlobalMem/(1024*1024)
             <<"; warp size "<<p.warpSize<<"; max threads/block "<<p.maxThreadsPerBlock<<"\n";
}
void writeConfusion(const std::string& folder,const Evaluation& e) {
    std::ofstream cm(folder+"/confusion.csv"),pr(folder+"/predictions.csv");
    cm<<"actual\\predicted";
    for(auto s:CLASS_NAME) cm<<","<<s;
    cm<<"\n";
    for(int i=0;i<CLASSES;++i) {
        cm<<CLASS_NAME[i];
        for(int j=0;j<CLASSES;++j) cm<<","<<e.confusion[i][j];
        cm<<"\n";
    }
    pr<<"sample_index,actual,predicted,confidence\n";
    for(size_t i=0;i<e.predictions.size();++i) {
        auto p=e.predictions[i];
        pr<<i<<","<<CLASS_NAME[p.actual]<<","<<CLASS_NAME[p.predicted]<<","<<p.confidence<<"\n";
    }
}
// GPU-only forward runtime: sample input is already on GPU. No host transfer or argmax.
double inferenceMs(DeviceNetwork& nn,int B,int tile,int repetitions=20) {
    cudaEvent_t begin,end;CHECK(cudaEventCreate(&begin));CHECK(cudaEventCreate(&end));
    CHECK(cudaMemset(nn.x,0,(size_t)B*INPUT*sizeof(float)));
    nn.forward(B,tile);CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(begin));
    for(int i=0;i<repetitions;++i) nn.forward(B,tile);
    CHECK(cudaEventRecord(end));CHECK(cudaEventSynchronize(end));
    float ms=0;CHECK(cudaEventElapsedTime(&ms,begin,end));
    CHECK(cudaEventDestroy(begin));CHECK(cudaEventDestroy(end));
    return (double)ms/repetitions;
}
void train(const Args& a) {
    DataSet ds=loadCifarTraining(a.data,a.train+a.val);
    DeviceNetwork nn(a.hidden,a.batch,a.seed);
    std::mt19937 rng(a.seed);
    size_t initial=(a.train*8)/10,additional=a.train-initial;
    std::cout<<"Initial training: "<<initial<<", new examples later: "<<additional
             <<", validation: "<<a.val<<", official final test: "<<a.test<<"\n";
    std::ofstream csv(a.output+"/training.csv");
    if(!csv) throw std::runtime_error("Could not open training.csv");
    csv<<"phase,epoch,train_loss,train_accuracy,val_loss,val_accuracy,epoch_seconds\n";
    auto valNow=[&](){return runEpoch(nn,ds,a.train,a.val,false,a.lr,a.tile,rng);};
    auto first=valNow();
    csv<<"untrained,0,,,"<<first.loss<<","<<first.accuracy<<",0\n";
    std::cout<<"Initial validation acc: "<<first.accuracy<<"\n";
    for(int e=1;e<=a.epochs;++e) {
        auto tr=runEpoch(nn,ds,0,initial,true,a.lr,a.tile,rng);
        auto vl=valNow();
        csv<<"initial,"<<e<<","<<tr.loss<<","<<tr.accuracy<<","<<vl.loss<<","<<vl.accuracy<<","<<tr.seconds<<"\n";
        std::cout<<"Initial epoch "<<e<<": train acc="<<tr.accuracy
                 <<" val acc="<<vl.accuracy<<" ("<<tr.seconds<<" s)\n";
    }
    nn.save(a.output+"/initial_model.bin");
    auto before=valNow();
    for(int e=1;e<=a.extraEpochs;++e) {
        // New samples are introduced only now, while replaying the old samples.
        // Optimizer state is the same learned network; weights are NOT reset.
        auto tr=runEpoch(nn,ds,0,a.train,true,a.lr,a.tile,rng);
        auto vl=valNow();
        csv<<"incremental,"<<e<<","<<tr.loss<<","<<tr.accuracy<<","<<vl.loss<<","<<vl.accuracy<<","<<tr.seconds<<"\n";
        std::cout<<"Incremental epoch "<<e<<": train acc="<<tr.accuracy
                 <<" val acc="<<vl.accuracy<<" ("<<tr.seconds<<" s)\n";
    }
    nn.save(a.output+"/final_model.bin");
    auto after=valNow();
    // Keep the official test dataset separate until model development is finished.
    DataSet test=loadCifarTest(a.data,a.test);
    Evaluation detail;
    auto final=runEpoch(nn,test,0,test.count(),false,a.lr,a.tile,rng,&detail);
    writeConfusion(a.output,detail);
    double ms1=inferenceMs(nn,1,a.tile);
    double msBatch=inferenceMs(nn,std::min(a.batch,64),a.tile);
    std::ofstream summary(a.output+"/final_metrics.txt");
    summary<<std::fixed<<std::setprecision(6)
           <<"Dataset=CIFAR-10 binary\nTraining images="<<a.train<<"\nValidation images="<<a.val
           <<"\nTest images="<<a.test<<"\nInitial validation accuracy="<<before.accuracy
           <<"\nAfter incremental validation accuracy="<<after.accuracy
           <<"\nFinal test accuracy="<<final.accuracy<<"\nFinal test loss="<<final.loss
           <<"\nGPU-only batch1 inference ms="<<ms1
           <<"\nGPU-only batched inference ms="<<msBatch
           <<"\nBatched inference images="<<std::min(a.batch,64)<<"\n"
           <<"Hidden neurons="<<a.hidden<<"\nTile size="<<a.tile<<"\n";
    std::cout<<std::fixed<<std::setprecision(4)
             <<"Validation before additional data="<<before.accuracy
             <<", after="<<after.accuracy<<"\n"
             <<"FINAL held-out test accuracy="<<final.accuracy
             <<"; GPU-only inference batch1="<<ms1<<" ms\n";
}

std::vector<float> readPPM(const std::string& file) {
    std::ifstream in(file,std::ios::binary);
    if(!in) throw std::runtime_error("Cannot open PPM: "+file);
    auto token=[&](){
        std::string v;
        while(in>>v) {
            if(v.size() && v[0]=='#') {in.ignore(std::numeric_limits<std::streamsize>::max(),'\n');continue;}
            return v;
        }
        throw std::runtime_error("Invalid PPM header");
    };
    if(token()!="P6") throw std::runtime_error("Only binary P6 PPM supported");
    int w=std::stoi(token()),h=std::stoi(token()),maxval=std::stoi(token());
    if(w!=32 || h!=32 || maxval!=255) throw std::runtime_error("Image must be 32x32 P6 PPM, max 255");
    in.get(); // consume one whitespace byte after maxval (P6 spec)
    std::array<unsigned char,INPUT> raw{};
    in.read((char*)raw.data(),INPUT);
    if(!in) throw std::runtime_error("PPM image data is incomplete");
    std::vector<float> planar(INPUT);
    for(int i=0;i<1024;++i) for(int c=0;c<3;++c)
        planar[c*1024+i]=raw[3*i+c]/255.0f;
    return planar;
}
void predictImage(const Args& a) {
    if(a.checkpoint.empty() || a.image.empty())
        throw std::runtime_error("--predict requires --checkpoint and --image");
    DeviceNetwork nn(a.hidden,1,a.seed);nn.load(a.checkpoint);
    auto input=readPPM(a.image);auto probabilities=nn.predict(input.data(),a.tile);
    std::array<int,CLASSES> indices{};std::iota(indices.begin(),indices.end(),0);
    std::sort(indices.begin(),indices.end(),[&](int x,int y){return probabilities[x]>probabilities[y];});
    std::cout<<"Predictions for "<<a.image<<"\n";
    for(int i=0;i<3;++i)
        std::cout<<"  "<<CLASS_NAME[indices[i]]<<": "<<100.0f*probabilities[indices[i]]<<"%\n";
}

float eventMs(const float* A,const float* B,float* C,int n,int tile,bool unroll,bool naive,int repeats=5) {
    cudaEvent_t begin,end;CHECK(cudaEventCreate(&begin));CHECK(cudaEventCreate(&end));
    auto launch=[&](){
        if(naive) {dim3 blk(16,16),grd((n+15)/16,(n+15)/16);
            gemmNaive<<<grd,blk>>>(A,B,C,n,n,n,false,false);
            CHECK(cudaGetLastError());
        } else gemm(A,B,C,n,n,n,false,false,tile,unroll);
    };
    launch();CHECK(cudaDeviceSynchronize());CHECK(cudaEventRecord(begin));
    for(int i=0;i<repeats;++i) launch();
    CHECK(cudaEventRecord(end));CHECK(cudaEventSynchronize(end));
    float ms=0;CHECK(cudaEventElapsedTime(&ms,begin,end));
    CHECK(cudaEventDestroy(begin));CHECK(cudaEventDestroy(end));
    return ms/repeats;
}
template<int TILE,bool UNROLL>
cudaFuncAttributes kernelAttributes() {
    cudaFuncAttributes attrs{};
    CHECK(cudaFuncGetAttributes(&attrs,gemmTiled<TILE,UNROLL>));
    return attrs;
}
template<int TILE,bool UNROLL>
int activeBlocks() {
    int result=0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&result,gemmTiled<TILE,UNROLL>,TILE*TILE,0));
    return result;
}
void benchmark(const Args& a) {
    std::ofstream csv(a.output+"/matrix_benchmark.csv");
    csv<<"n,kernel,tile,threads_per_block,grid_blocks,shared_bytes,registers_per_thread,"
          "active_blocks_per_sm,barriers_per_block,elapsed_ms,gflops\n";
    // Nonmultiples of a tile help expose edge predication/warp divergence costs.
    for(int n:{64,127,128,255,256,511,512,1024,2048,4096,8192}) {
        if(n>a.maxMatrix) continue;
        size_t freeBytes=0,totalBytes=0;CHECK(cudaMemGetInfo(&freeBytes,&totalBytes));
        size_t mem=3ULL*n*n*sizeof(float);
        if(mem>freeBytes/2) {std::cout<<"Skip n="<<n<<" (GPU memory guard)\n";continue;}
        float *A=nullptr,*B=nullptr,*C=nullptr;
        CHECK(cudaMalloc((void**)&A,(size_t)n*n*sizeof(float)));
        CHECK(cudaMalloc((void**)&B,(size_t)n*n*sizeof(float)));
        CHECK(cudaMalloc((void**)&C,(size_t)n*n*sizeof(float)));
        // Deterministic values, but the kernel does normal arithmetic.
        CHECK(cudaMemset(A,0,(size_t)n*n*sizeof(float)));
        CHECK(cudaMemset(B,0,(size_t)n*n*sizeof(float)));
        for(int tile:{8,16,32}) for(bool unroll:{false,true}) {
            cudaFuncAttributes attr{};int occ=0;
            if(tile==8) {attr=unroll?kernelAttributes<8,true>():kernelAttributes<8,false>();
                occ=unroll?activeBlocks<8,true>():activeBlocks<8,false>();}
            else if(tile==16) {attr=unroll?kernelAttributes<16,true>():kernelAttributes<16,false>();
                occ=unroll?activeBlocks<16,true>():activeBlocks<16,false>();}
            else {attr=unroll?kernelAttributes<32,true>():kernelAttributes<32,false>();
                occ=unroll?activeBlocks<32,true>():activeBlocks<32,false>();}
            float ms=eventMs(A,B,C,n,tile,unroll,false);
            double flops=2.0*double(n)*n*n/(ms*1e6);
            int grid=((n+tile-1)/tile)*((n+tile-1)/tile);
            csv<<n<<","<<(unroll?"tiled_unrolled":"tiled_loop")<<","<<tile<<","<<tile*tile
               <<","<<grid<<","<<attr.sharedSizeBytes<<","<<attr.numRegs<<","<<occ
               <<","<<2*((n+tile-1)/tile)<<","<<ms<<","<<flops<<"\n";
            std::cout<<"n="<<n<<" tile="<<tile<<" unroll="<<unroll<<" ms="<<ms<<"\n";
        }
        if(n<=256) {
            float ms=eventMs(A,B,C,n,16,false,true,3);
            csv<<n<<",naive,16,256,"<<((n+15)/16)*((n+15)/16)
               <<",0,NA,NA,0,"<<ms<<","<<2.0*double(n)*n*n/(ms*1e6)<<"\n";
        }
        CHECK(cudaFree(A));CHECK(cudaFree(B));CHECK(cudaFree(C));
    }
    std::cout<<"Wrote matrix_benchmark.csv\n";
}

void sfuBenchmark(const Args& a) {
    const int rows=8192, repeats=100;
    std::mt19937 rng(a.seed);std::uniform_real_distribution<float> dist(-6,6);
    std::vector<float> host((size_t)rows*CLASSES);
    for(float&v:host) v=dist(rng);
    float *in=nullptr,*fast=nullptr,*accurate=nullptr;
    size_t bytes=host.size()*sizeof(float);
    CHECK(cudaMalloc((void**)&in,bytes));CHECK(cudaMalloc((void**)&fast,bytes));
    CHECK(cudaMalloc((void**)&accurate,bytes));
    CHECK(cudaMemcpy(in,host.data(),bytes,cudaMemcpyHostToDevice));
    auto launchFast=[&](){softmaxVariant<true><<<(rows+127)/128,128>>>(in,fast,rows);};
    auto launchAcc=[&](){softmaxVariant<false><<<(rows+127)/128,128>>>(in,accurate,rows);};
    auto bench=[&](bool isFast){
        cudaEvent_t first,last;CHECK(cudaEventCreate(&first));CHECK(cudaEventCreate(&last));
        if(isFast)launchFast();else launchAcc();CHECK(cudaDeviceSynchronize());
        CHECK(cudaEventRecord(first));
        for(int i=0;i<repeats;++i) {if(isFast)launchFast();else launchAcc();}
        CHECK(cudaEventRecord(last));CHECK(cudaEventSynchronize(last));
        float ms=0;CHECK(cudaEventElapsedTime(&ms,first,last));
        CHECK(cudaEventDestroy(first));CHECK(cudaEventDestroy(last));return ms/repeats;
    };
    float fastms=bench(true),accms=bench(false);
    std::vector<float> a1(host.size()),a2(host.size());
    CHECK(cudaMemcpy(a1.data(),fast,bytes,cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(a2.data(),accurate,bytes,cudaMemcpyDeviceToHost));
    double largest=0,average=0;
    for(size_t i=0;i<host.size();++i) {
        double delta=std::abs((double)a1[i]-a2[i]);
        largest=std::max(largest,delta);average+=delta;
    }
    average/=host.size();
    std::ofstream csv(a.output+"/sfu_benchmark.csv");
    csv<<"method,rows,classes,ms,max_abs_prob_difference,mean_abs_prob_difference\n";
    csv<<"__expf,"<<rows<<","<<CLASSES<<","<<fastms<<","<<largest<<","<<average<<"\n";
    csv<<"expf,"<<rows<<","<<CLASSES<<","<<accms<<","<<largest<<","<<average<<"\n";
    std::cout<<"Fast __expf "<<fastms<<" ms; expf "<<accms<<" ms; max difference "<<largest<<"\n";
    CHECK(cudaFree(in));CHECK(cudaFree(fast));CHECK(cudaFree(accurate));
}

// Uses pinned buffers + asynchronous copies so the host can perform independent
// preprocessing while the GPU loads/multiplies matrices. This measures CPU/GPU
// overlap, not a claim about overlapping different GPU kernels.
void overlapBenchmark(const Args& a) {
    const int n=512,rounds=5,cpuRepeats=15;
    size_t count=(size_t)n*n,bytes=count*sizeof(float);
    float *ha=nullptr,*hb=nullptr,*da=nullptr,*db=nullptr,*dc=nullptr;
    CHECK(cudaMallocHost((void**)&ha,bytes));CHECK(cudaMallocHost((void**)&hb,bytes));
    for(size_t i=0;i<count;++i) {ha[i]=(i%17)*0.002f;hb[i]=(i%13)*0.003f;}
    CHECK(cudaMalloc((void**)&da,bytes));CHECK(cudaMalloc((void**)&db,bytes));
    CHECK(cudaMalloc((void**)&dc,bytes));
    cudaStream_t stream;CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    volatile double keep=0.0;
    auto hostWork=[&](){
        double sum=0;
        for(int j=0;j<cpuRepeats;++j)
            for(size_t k=0;k<count;++k) sum+=ha[k]*hb[k];
        keep=sum;
    };
    auto gpuWork=[&](){
        CHECK(cudaMemcpyAsync(da,ha,bytes,cudaMemcpyHostToDevice,stream));
        CHECK(cudaMemcpyAsync(db,hb,bytes,cudaMemcpyHostToDevice,stream));
        gemm(da,db,dc,n,n,n,false,false,16,true,stream);
    };
    // warm-up includes a CPU pass to minimize first-run confounders
    gpuWork();CHECK(cudaStreamSynchronize(stream));hostWork();
    auto measure=[&](bool overlap) {
        double total=0;
        for(int r=0;r<rounds;++r) {
            auto start=std::chrono::steady_clock::now();
            gpuWork();
            if(overlap) {hostWork();CHECK(cudaStreamSynchronize(stream));}
            else {CHECK(cudaStreamSynchronize(stream));hostWork();}
            total+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        }
        return total/rounds;
    };
    double sequential=measure(false),parallel=measure(true);
    std::ofstream csv(a.output+"/cpu_gpu_overlap.csv");
    csv<<"mode,matrix_size,host_repetitions,wall_time_ms\n"
       <<"sequential,"<<n<<","<<cpuRepeats<<","<<sequential<<"\n"
       <<"overlapped,"<<n<<","<<cpuRepeats<<","<<parallel<<"\n";
    std::cout<<"CPU+GPU sequential "<<sequential<<" ms, overlapped "<<parallel
             <<" ms; sink="<<keep<<"\n";
    CHECK(cudaStreamDestroy(stream));CHECK(cudaFree(da));CHECK(cudaFree(db));
    CHECK(cudaFree(dc));CHECK(cudaFreeHost(ha));CHECK(cudaFreeHost(hb));
}

void selftest() {
    float largest=0;int checked=0;
    for(int M:{1,5,33}) for(int N:{3,7}) {
        int K=19;
        for(bool ta:{false,true}) for(bool tb:{false,true}) {
            std::vector<float> A((size_t)M*K),B((size_t)K*N),reference((size_t)M*N,0);
            for(size_t i=0;i<A.size();++i) A[i]=((int)(i%13)-6)*0.025f;
            for(size_t i=0;i<B.size();++i) B[i]=((int)(i%17)-8)*0.018f;
            for(int i=0;i<M;++i) for(int j=0;j<N;++j)
                for(int k=0;k<K;++k) reference[i*N+j]+=
                    (ta?A[k*M+i]:A[i*K+k])*(tb?B[j*K+k]:B[k*N+j]);
            float *dA=nullptr,*dB=nullptr,*dC=nullptr;
            CHECK(cudaMalloc((void**)&dA,A.size()*sizeof(float)));
            CHECK(cudaMalloc((void**)&dB,B.size()*sizeof(float)));
            CHECK(cudaMalloc((void**)&dC,reference.size()*sizeof(float)));
            CHECK(cudaMemcpy(dA,A.data(),A.size()*sizeof(float),cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(dB,B.data(),B.size()*sizeof(float),cudaMemcpyHostToDevice));
            for(int tile:{8,16,32}) {
                gemm(dA,dB,dC,M,N,K,ta,tb,tile);
                std::vector<float> output(reference.size());
                CHECK(cudaMemcpy(output.data(),dC,output.size()*sizeof(float),cudaMemcpyDeviceToHost));
                for(size_t z=0;z<output.size();++z) largest=std::max(largest,std::fabs(output[z]-reference[z]));
                ++checked;
            }
            CHECK(cudaFree(dA));CHECK(cudaFree(dB));CHECK(cudaFree(dC));
        }
    }
    std::cout<<"GEMM selftest "<<checked<<" configurations; max abs error="<<largest<<"\n";
    if(largest>1e-4f) throw std::runtime_error("CUDA vs CPU GEMM mismatch");
    // Minimal end-to-end GPU sanity check for backprop, separate from CIFAR.
    // Synthetic records are never used for reported CIFAR accuracy.
    DataSet toy;
    constexpr int count=100;
    toy.x.assign((size_t)count*INPUT,0.0f);
    toy.y.resize(count);
    for(int i=0;i<count;++i) {
        int cls=i%CLASSES;
        toy.y[i]=(unsigned char)cls;
        toy.x[(size_t)i*INPUT+cls*113]=8.0f;
        toy.x[(size_t)i*INPUT+1500+cls*73]=3.0f;
    }
    DeviceNetwork nn(32,50,11);
    std::mt19937 rng(11);
    auto before=runEpoch(nn,toy,0,count,false,0.2f,16,rng);
    for(int epoch=0;epoch<35;++epoch)
        runEpoch(nn,toy,0,count,true,0.2f,16,rng);
    auto after=runEpoch(nn,toy,0,count,false,0.2f,16,rng);
    std::cout<<"GPU synthetic learning test: initial loss "<<before.loss
             <<", final loss "<<after.loss<<"\n";
    if(!std::isfinite(after.loss) || after.loss>=before.loss*0.9)
        throw std::runtime_error("GPU backprop test did not reduce synthetic loss");
    std::cout<<"SELFTEST PASS\n";
}

int main(int argc,char**argv) {
    try {
        Args a=parseArgs(argc,argv);
        fs::create_directories(a.output);
        printDevice();
        if(a.mode=="selftest") selftest();
        else if(a.mode=="benchmark") benchmark(a);
        else if(a.mode=="sfu") sfuBenchmark(a);
        else if(a.mode=="overlap") overlapBenchmark(a);
        else if(a.mode=="predict") predictImage(a);
        else train(a);
    } catch(const std::exception& e) {
        std::cerr<<"Error: "<<e.what()<<"\n";return 1;
    }
    return 0;
}
