// Standalone MiniCPM5 probe, using the public ggml evaluation callback. The
// shadow tensors are for diagnosis only; no data is written into model tensors.
#include <cuda_runtime.h>
#include "llama.h"
#define GGML_COMMON_DECL_CUDA
#include "ggml-cuda/hrs-cuda.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"check %d: %s\n",__LINE__,#x); std::exit(1); } } while (0)
#define GPU(x) do { cudaError_t e_=(x); if(e_!=cudaSuccess) { fprintf(stderr,"CUDA %d: %s\n",__LINE__,cudaGetErrorString(e_)); std::exit(1); } } while (0)
constexpr int cap=4096, layers=28, heads=32, dim=128, width=256;
struct Span { int begin, end; };
struct Stats { float mass, a, quant, qa, ref2, k2, v2, both2, fa2, diff2; };

template<int bits, class Block>
__device__ float unpack(const Block * b, int i) {
    const Block & x=b[i/32];
    return __half2float(x.d)*hrs_dev_cb(bits)[hrs_dev_unpack_idx(x.qs,bits,i%32)];
}

__device__ float sum(float x) {
    for (int s=16;s;s/=2) x+=__shfl_xor_sync(0xffffffff,x,s);
    return x;
}

// Directly compare the two token spans' attention mass, using all visible
// tokens as the softmax denominator. Q and upstream hidden states are fixed.
__global__ void scores(const float * q, const float * k, const block_hrs_ina * packed,
                       float2 * logits, int n, float scale) {
    int h=blockIdx.y, pos=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
    if (pos>=n) return;
    float raw=0, quant=0;
    for (int j=lane;j<dim;j+=32) {
        int ix=pos*width+h/16*dim+j;
        float z=q[h*dim+j];
        raw+=z*k[ix];
        quant+=z*unpack<3>(packed,ix);
    }
    raw=sum(raw); quant=sum(quant);
    if (!lane) logits[h*cap+pos]=make_float2(raw*scale,quant*scale);
}

__global__ void softmax(float2 * logits, int n, Span target, Span a, Stats * stats) {
    int h=blockIdx.x, lane=threadIdx.x;
    float2 * row=logits+h*cap;
    float x=-INFINITY,y=-INFINITY;
    for (int i=lane;i<n;i+=32) { x=fmaxf(x,row[i].x); y=fmaxf(y,row[i].y); }
    for (int s=16;s;s/=2) {
        x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,s));
        y=fmaxf(y,__shfl_xor_sync(0xffffffff,y,s));
    }
    float u=0,v=0;
    for (int i=lane;i<n;i+=32) {
        float2 w=make_float2(expf(row[i].x-x),expf(row[i].y-y));
        row[i]=w; u+=w.x; v+=w.y;
    }
    u=sum(u); v=sum(v);
    float t0=0,a0=0,t1=0,a1=0;
    for (int i=lane;i<n;i+=32) {
        float2 w=make_float2(row[i].x/u,row[i].y/v);
        row[i]=w;
        if (i>=target.begin && i<target.end) { t0+=w.x; t1+=w.y; }
        if (i>=a.begin && i<a.end) { a0+=w.x; a1+=w.y; }
    }
    t0=sum(t0); a0=sum(a0); t1=sum(t1); a1=sum(a1);
    if (!lane) { stats[h].mass=t0; stats[h].a=a0; stats[h].quant=t1; stats[h].qa=a1; }
}

template<int bits, class Block>
__global__ void compare(const float2 * weights, int n, const float * v, const Block * packed,
                       const float * fa, Stats * stats) {
    int h=blockIdx.x, j=threadIdx.x;
    float ref=0,k=0,val=0,both=0;
    for (int i=0;i<n;++i) {
        int ix=i*width+h/16*dim+j;
        float2 p=weights[h*cap+i];
        float f=v[ix], b=unpack<bits>(packed,ix);
        ref+=p.x*f; k+=p.y*f; val+=p.x*b; both+=p.y*b;
    }
    float actual=fa[h*dim+j];
    float r[]={ref,k-ref,val-ref,both-ref,actual,both-actual};
    __shared__ float partial[6][4];
    for (int i=0;i<6;++i) {
        float z=sum(r[i]*r[i]);
        if (j%32==0) partial[i][j/32]=z;
    }
    __syncthreads();
    if (!j) {
        for (int i=0;i<6;++i) r[i]=partial[i][0]+partial[i][1]+partial[i][2]+partial[i][3];
        Stats & s=stats[h];
        s.ref2=r[0]; s.k2=r[1]; s.v2=r[2]; s.both2=r[3]; s.fa2=r[4]; s.diff2=r[5];
    }
}

struct Probe {
    float * shadow=nullptr;
    float2 * logits=nullptr;
    Stats * results=nullptr;
    int off=0, count=0, il=0, phase=0;
    bool last=false, active=false;
    Span target{}, distractor{};
    void * cache[2]{};
    float * raw(int side) { return shadow+(2*il+side)*cap*width; }
    Probe() {
        GPU(cudaMalloc(&shadow,2*layers*cap*width*sizeof(float)));
        GPU(cudaMalloc(&logits,heads*cap*sizeof(float2)));
        GPU(cudaMalloc(&results,layers*heads*sizeof(Stats)));
    }
    ~Probe() { cudaFree(results); cudaFree(logits); cudaFree(shadow); }
    static bool callback(ggml_tensor * t, bool ask, void * user) {
        Probe & p=*static_cast<Probe *>(user);
        if (ask) return p.active && (t->op==GGML_OP_FLASH_ATTN_EXT ||
                (t->op==GGML_OP_SET_ROWS && (t->type==GGML_TYPE_HRS_INA || t->type==GGML_TYPE_HRS_VEM)));
        CHECK(p.il<layers);
        if (t->op==GGML_OP_SET_ROWS) p.capture(t);
        else {
            CHECK(p.phase==2);
            if (p.last) p.inspect(t);
            p.phase=0; ++p.il;
        }
        return true;
    }
    void capture(ggml_tensor * t) {
        auto * src=t->src[0]; auto * ids=t->src[1];
        CHECK(phase<2 && t->op_params[0]==3+phase && src->type==GGML_TYPE_F32);
        CHECK(src->ne[0]==width && src->ne[1]==count && src->nb[0]==4);
        CHECK(t->ne[0]==width && t->ne[1]==cap && t->nb[1]==ggml_row_size(t->type,width));
        CHECK(ids->ne[0]==count && ids->type==GGML_TYPE_I64 && ids->nb[0]==8);
        int64_t positions[512];
        GPU(cudaMemcpy(positions,ids->data,count*8,cudaMemcpyDeviceToHost));
        for(int i=0;i<count;++i) CHECK(positions[i]==off+i);
        GPU(cudaMemcpy2D(raw(phase)+off*width,width*4,src->data,src->nb[1],width*4,count,cudaMemcpyDeviceToDevice));
        cache[phase++]=t->data;
    }
    void inspect(ggml_tensor * t) {
        auto * q=t->src[0]; auto * k=t->src[1]; auto * v=t->src[2];
        CHECK(t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0]==dim && t->ne[1]==heads && t->ne[2]==count);
        CHECK(q->type==GGML_TYPE_F32 && q->ne[0]==dim && q->ne[1]==count && q->ne[2]==heads && q->nb[2]==dim*4);
        CHECK(k->data==cache[0] && v->data==cache[1] && k->type==GGML_TYPE_HRS_INA);
        CHECK(v->type==GGML_TYPE_HRS_INA || v->type==GGML_TYPE_HRS_VEM);
        CHECK(k->nb[1]==ggml_row_size(k->type,width) && v->nb[1]==ggml_row_size(v->type,width));
        float params[3]; std::memcpy(params,t->op_params,sizeof(params));
        CHECK(params[0]>0 && !params[1] && !params[2] && !t->src[4] && !t->src[5]);
        int n=off+count;
        const float * query=(const float *)((const char *)q->data+(count-1)*q->nb[1]);
        const float * output=(const float *)t->data+(count-1)*heads*dim;
        Stats * result=results+il*heads;
        scores<<<dim3((n+3)/4,heads),128>>>(query,raw(0),(const block_hrs_ina *)k->data,logits,n,params[0]);
        softmax<<<heads,32>>>(logits,n,target,distractor,result);
        if (v->type==GGML_TYPE_HRS_INA) compare<3><<<heads,dim>>>(logits,n,raw(1),(const block_hrs_ina *)v->data,output,result);
        else compare<2><<<heads,dim>>>(logits,n,raw(1),(const block_hrs_vem *)v->data,output,result);
        GPU(cudaGetLastError()); GPU(cudaDeviceSynchronize());
    }
};

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    std::vector<llama_token> tokens(cap);
    int n=llama_tokenize(vocab,text.data(),(int)text.size(),tokens.data(),cap,true,true);
    CHECK(n>0 && n<cap-8); tokens.resize(n); return tokens;
}

static Span digits(const llama_vocab * vocab, const std::string & text, const std::vector<llama_token> & tokens, const char * label) {
    std::string mark=std::string("Archive ")+label+": passkey ";
    size_t at=text.find(mark); CHECK(at!=std::string::npos);
    at+=mark.size(); CHECK(text.at(at+5)=='.');
    auto prefix=[&](size_t end) {
        auto part=tokenize(vocab,text.substr(0,end));
        CHECK(part.size()<tokens.size() && std::equal(part.begin(),part.end(),tokens.begin()));
        return (int)part.size();
    };
    Span s{prefix(at),prefix(at+5)}; CHECK(s.end>s.begin); return s;
}

int main(int argc,char ** argv) {
    CHECK(argc>=4);
    ggml_backend_load_all(); llama_backend_init(); GPU(cudaSetDevice(0));
    ggml_backend_dev_t devices[]={ggml_backend_dev_by_name("CUDA0"),nullptr}; CHECK(devices[0]);
    llama_model_tensor_buft_override overrides[]={{"token_embd.weight",ggml_backend_dev_buffer_type(devices[0])},{nullptr,nullptr}};
    auto mp=llama_model_default_params(); mp.n_gpu_layers=99; mp.devices=devices; mp.tensor_buft_overrides=overrides;
    auto * model=llama_model_load_from_file(argv[1],mp); CHECK(model);
    auto * vocab=llama_model_get_vocab(model);
    Probe p;
    auto cp=llama_context_default_params(); cp.n_ctx=cap; cp.n_batch=cp.n_ubatch=512; cp.n_seq_max=1;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.offload_kqv=true; cp.ap_profile=argv[2];
    cp.cb_eval=Probe::callback; cp.cb_eval_user_data=&p;
    auto * ctx=llama_init_from_model(model,cp); CHECK(ctx);
    auto * batch=llama_batch_ext_init(ctx); CHECK(batch);
    auto * sampler=llama_sampler_init_greedy();
    for (int c=3;c<argc;++c) {
        std::ifstream input(argv[c],std::ios::binary); CHECK(input);
        std::string text((std::istreambuf_iterator<char>(input)),{});
        auto tokens=tokenize(vocab,text);
        const int n=(int)tokens.size();
        p.target=digits(vocab,text,tokens,"FINCH"); p.distractor=digits(vocab,text,tokens,"A");
        llama_memory_clear(llama_get_memory(ctx),true);
        std::string answer;
        for (p.off=0;p.off<n+3;p.off+=p.count) {
            p.count=p.off<n?std::min(512,n-p.off):1;
            p.last=p.off+p.count>=n; p.active=p.off<=n; p.il=p.phase=0;
            llama_batch_ext_clear(batch);
            for(int i=0;i<p.count;++i) {
                llama_pos pos=p.off+i;
                int idx=llama_batch_ext_add_token(batch,0,tokens.at(pos)); CHECK(idx==i);
                CHECK(llama_batch_ext_set_pos(batch,idx,&pos));
                CHECK(llama_batch_ext_set_output_logits(batch,idx,i==p.count-1));
            }
            CHECK(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch));
            llama_synchronize(ctx);
            if (p.active) CHECK(p.il==layers && !p.phase);
            if (!p.last) continue;
            llama_token id=llama_sampler_sample(sampler,ctx,-1);
            char piece[256]; int len=llama_token_to_piece(vocab,id,piece,sizeof(piece),0,false); CHECK(len>=0);
            std::string part(piece,len);
            if (p.active) {
                std::vector<Stats> out(layers*heads);
                GPU(cudaMemcpy(out.data(),p.results,out.size()*sizeof(Stats),cudaMemcpyDeviceToHost));
                for (int i=0;i<layers*heads;++i) {
                    auto s=out[i];
                    printf("HEAD,%d,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",
                           c-3,p.off+p.count-n,i/heads,i%heads,s.mass,s.a,s.quant,s.qa,s.ref2,s.k2,s.v2,s.both2,s.fa2,s.diff2);
                }
            }
            if (p.off<n) printf("FIRST,%d,%d,%d,%d,%d,%d,%d\n",c-3,n,p.target.begin,p.target.end,p.distractor.begin,p.distractor.end,part==" ");
            tokens.push_back(id); answer+=part;
        }
        printf("ANSWER,%d,%s\n",c-3,answer.c_str()); fflush(stdout);
    }
    llama_sampler_free(sampler); llama_batch_ext_free(batch); llama_free(ctx); llama_model_free(model); llama_backend_free();
}
