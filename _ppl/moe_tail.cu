// Score the same true suffix at every precision. No sampling, top-k truncation or CPU backend.
#include "llama.h"
#include "ggml-backend.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n",__LINE__,#x); std::exit(2); } } while (0)
#define GPU(x) CHECK((x)==cudaSuccess)
constexpr int total = 32640, start = 32256, width = 256;

struct score { double nll, kl; int ref_id, pred_id; };

// A single block reduces the complete vocabulary in double precision. Lowest ID wins ties.
__global__ void metric(const float * ref, const float * pred, int n, int truth, score * out) {
    __shared__ int a[width], b[width];
    __shared__ double z[width], y[width], d[width];
    const int t = threadIdx.x;
    int ai=t,bi=t;
    for (int j=t+width;j<n;j+=width) {
        if (ref[j]>ref[ai]) ai=j;
        if (pred[j]>pred[bi]) bi=j;
    }
    a[t]=ai; b[t]=bi;
    __syncthreads();
    for (int step=width/2;step;step/=2) {
        if (t<step) {
            int u=a[t+step],v=b[t+step];
            if (ref[u]>ref[ai] || (ref[u]==ref[ai] && u<ai)) ai=u;
            if (pred[v]>pred[bi] || (pred[v]==pred[bi] && v<bi)) bi=v;
            a[t]=ai; b[t]=bi;
        }
        __syncthreads();
    }
    const double ma=ref[a[0]],mb=pred[b[0]];
    double za=0,zb=0,delta=0;
    for (int j=t;j<n;j+=width) {
        const double x=double(ref[j])-ma,w=double(pred[j])-mb,p=exp(x);
        za+=p; zb+=exp(w); delta+=p*(x-w);
    }
    z[t]=za; y[t]=zb; d[t]=delta;
    __syncthreads();
    for (int step=width/2;step;step/=2) {
        if (t<step) { z[t]+=z[t+step]; y[t]+=y[t+step]; d[t]+=d[t+step]; }
        __syncthreads();
    }
    if (t==0) *out = {log(y[0])+mb-double(pred[truth]), d[0]/z[0]+log(y[0])-log(z[0]), a[0], b[0]};
}

struct scorer {
    float * a, * b;
    score * result;
    int n;
    explicit scorer(int size):n(size) {
        CHECK(n>=width);
        GPU(cudaMalloc(&a,n*sizeof(float)));
        GPU(cudaMalloc(&b,n*sizeof(float)));
        GPU(cudaMalloc(&result,sizeof(score)));
    }
    ~scorer() { cudaFree(result); cudaFree(b); cudaFree(a); }
    score run(const float * ref,const float * pred,int truth) {
        GPU(cudaMemcpy(a,ref,n*sizeof(float),cudaMemcpyHostToDevice));
        GPU(cudaMemcpy(b,pred,n*sizeof(float),cudaMemcpyHostToDevice));
        metric<<<1,width>>>(a,b,n,truth,result);
        GPU(cudaGetLastError());
        score s;
        GPU(cudaMemcpy(&s,result,sizeof(s),cudaMemcpyDeviceToHost));
        CHECK(std::isfinite(s.nll) && std::isfinite(s.kl) && s.kl>=-1e-10);
        return s;
    }
};

static void test() {
    // P=(3/4,1/4), Q=(1/5,4/5). Reversing the KL arguments must fail this check.
    scorer m(130561);
    std::vector<float> p(m.n,-1e6f),q(m.n,-1e6f);
    p[511]=float(std::log(3.0)); p.back()=0;
    q[511]=1000; q.back()=1000+float(std::log(4.0));
    auto r=m.run(p.data(),q.data(),511);
    double kl=0.75*std::log(0.75/0.2)+0.25*std::log(0.25/0.8);
    CHECK(r.ref_id==511 && r.pred_id==m.n-1 && std::abs(r.nll-std::log(5.0))<5e-5 && std::abs(r.kl-kl)<5e-5);
    p[511]=0;
    r=m.run(p.data(),p.data(),m.n-1);
    CHECK(r.ref_id==511 && r.pred_id==511 && std::abs(r.kl)<1e-12 && std::abs(r.nll-std::log(2.0))<1e-12);
    std::puts("CUDA metric: asymmetric distributions, ties, identity, non-aligned vocabulary OK");
}

int main(int argc,char ** argv) {
    GPU(cudaSetDevice(0));
    if (argc==2 && !std::strcmp(argv[1],"--test")) { test(); return 0; }
    CHECK(argc==6); // model, profile or f16, ids, reference, create|score
    const bool f16=!std::strcmp(argv[2],"f16"), create=!std::strcmp(argv[5],"create");
    CHECK(create ? f16 : !std::strcmp(argv[5],"score"));
    ggml_backend_load_all(); llama_backend_init();
    ggml_backend_dev_t devices[]={ggml_backend_dev_by_name("CUDA0"),nullptr}; CHECK(devices[0]);
    llama_model_tensor_buft_override overrides[]={{"token_embd.weight",ggml_backend_dev_buffer_type(devices[0])},{nullptr,nullptr}};
    auto mp=llama_model_default_params(); mp.n_gpu_layers=99; mp.devices=devices; mp.tensor_buft_overrides=overrides;
    auto * model=llama_model_load_from_file(argv[1],mp); CHECK(model);
    int n=llama_vocab_n_tokens(llama_model_get_vocab(model)); CHECK(n>=width);
    std::fprintf(stderr,"TAIL_VOCAB=%d\n",n);
    std::ifstream file(argv[3]);
    std::vector<llama_token> ids(total);
    for (auto & id:ids) CHECK((file>>id) && id>=0 && id<n);
    file>>std::ws; CHECK(file.eof());
    auto cp=llama_context_default_params(); cp.n_ctx=32768; cp.n_batch=cp.n_ubatch=512; cp.n_seq_max=1;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.offload_kqv=true;
    cp.type_k=cp.type_v=GGML_TYPE_F16;
    if (!f16) cp.ap_profile=argv[2];
    auto * ctx=llama_init_from_model(model,cp); CHECK(ctx);
    auto * batch=llama_batch_ext_init(ctx); CHECK(batch);
    FILE * ref=std::fopen(argv[4],create?"wb":"rb"); CHECK(ref);
    std::vector<float> base(n);
    scorer m(n);
    std::puts("index,truth,nll,kl,ref_top,pred_top");
    // Prefill through position start-2. Position start-1 already uses one-token decode.
    for (int pos=0;pos<total-1;) {
        const int count=pos<start-1?std::min(512,start-1-pos):1;
        llama_batch_ext_clear(batch);
        for(int i=0;i<count;++i) {
            llama_pos at=pos+i;
            CHECK(llama_batch_ext_add_token(batch,0,ids[at])==i);
            CHECK(llama_batch_ext_set_pos(batch,i,&at));
            CHECK(llama_batch_ext_set_output_logits(batch,i,i==count-1));
        }
        CHECK(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch));
        pos+=count;
        if (pos<start) continue;
        CHECK(count==1);
        const float * pred=llama_get_logits_ith(ctx,-1); CHECK(pred);
        if (create) CHECK(std::fwrite(pred,sizeof(float),n,ref)==size_t(n));
        else CHECK(std::fread(base.data(),sizeof(float),n,ref)==size_t(n));
        const auto r=m.run(create?pred:base.data(),pred,ids[pos]);
        std::printf("%d,%d,%.17g,%.17g,%d,%d\n",pos,ids[pos],r.nll,r.kl,r.ref_id,r.pred_id);
    }
    if (!create) CHECK(std::fgetc(ref)==EOF && !std::ferror(ref));
    CHECK(!std::fclose(ref));
    llama_batch_ext_free(batch); llama_free(ctx); llama_model_free(model); llama_backend_free();
}
