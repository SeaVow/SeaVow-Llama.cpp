// Test the installed ggml CUDA backend, comparing 4-warp single-row writes
// against batched 1-warp writes. Include non-monotone slots and untouched rows.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr,"failed: %s line %d\n",#cond,__LINE__); std::exit(1); } } while (0)

template<class I>
static void verify(ggml_backend_t backend, ggml_type type, int encoder, int pct, int steps, int guard, int norm) {
    constexpr int n=96, dim=256;
    ggml_context * ctx = ggml_init({8*1024*1024,nullptr,true});
    CHECK(ctx);
    std::mt19937 rng(47);
    std::normal_distribution<float> normal;
    std::vector<float> x(n*dim),q(n*4096);
    for (auto & v : x) v = normal(rng);
    for (auto & v : q) v = normal(rng);
    std::fill_n(x.data(),dim,0.0f);
    std::fill_n(x.data()+dim,dim,1.0f);
    for (int j=2*dim;j<3*dim;++j) x[j] = j%32==3 ? 2.0f : 0.0f;
    std::vector<I> ids(n);
    for (int j=0;j<n;++j) ids[j]=(j*17)%n+1;
    ggml_tensor * src = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,dim,n);
    ggml_tensor * aux = ggml_new_tensor_3d(ctx,GGML_TYPE_F32,128,32,n);
    ggml_tensor * idx = ggml_new_tensor_1d(ctx,sizeof(I)==8?GGML_TYPE_I64:GGML_TYPE_I32,n);
    ggml_tensor * a = ggml_new_tensor_2d(ctx,type,dim,n+2);
    ggml_tensor * b = ggml_dup_tensor(ctx,a);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    auto append = [&](ggml_tensor * dst,int i,int count) {
        auto * row = ggml_view_2d(ctx,src,dim,count,src->nb[1],i*src->nb[1]);
        auto * slots = ggml_view_1d(ctx,idx,count,i*sizeof(I));
        auto * op = ggml_set_rows(ctx,dst,row,slots);
        op->op_params[0]=encoder;
        op->op_params[1]=pct;
        op->op_params[3]=guard;
        op->op_params[5]=steps;
        op->op_params[6]=norm;
        if (pct || guard) op->src[3] = ggml_view_3d(ctx,aux,128,32,count,aux->nb[1],aux->nb[2],i*aux->nb[2]);
        ggml_build_forward_expand(graph,op);
    };
    append(a,0,n);
    for (int j=0;j<n;++j) append(b,j,1);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx,backend);
    CHECK(buffer);
    ggml_backend_buffer_clear(buffer,0xa5);
    ggml_backend_tensor_set(src,x.data(),0,ggml_nbytes(src));
    ggml_backend_tensor_set(aux,q.data(),0,ggml_nbytes(aux));
    ggml_backend_tensor_set(idx,ids.data(),0,ggml_nbytes(idx));
    CHECK(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
    std::vector<unsigned char> first(ggml_nbytes(a)),second(ggml_nbytes(b));
    ggml_backend_tensor_get(a,first.data(),0,first.size());
    ggml_backend_tensor_get(b,second.data(),0,second.size());
    for (size_t i=0;i<first.size();++i) {
        if (first[i]!=second[i]) {
            std::fprintf(stderr,"%s encoder %d steps %d byte %zu: %u != %u\n",ggml_type_name(type),encoder,steps,i,first[i],second[i]);
            std::exit(2);
        }
        if (i<a->nb[1] || i>=first.size()-a->nb[1]) CHECK(first[i]==0xa5);
    }
    CHECK(first[a->nb[1]]==0);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main() {
    auto backend = ggml_backend_cuda_init(0);
    CHECK(backend);
    for (ggml_type t : {GGML_TYPE_HRS_ORI,GGML_TYPE_HRS_VER,GGML_TYPE_HRS_RAT,GGML_TYPE_HRS_INA,GGML_TYPE_HRS_VEM}) {
        for (int steps : {0,4,10,16}) {
            verify<int32_t>(backend,t,1,25,steps,0,0);
            verify<int64_t>(backend,t,2,0,steps,0,0);
            verify<int64_t>(backend,t,3,25,steps,16,0);
            verify<int32_t>(backend,t,4,0,steps,0,50);
        }
        std::printf("%s: 16 configurations, 12288 blocks identical\n",ggml_type_name(t));
    }
    ggml_backend_free(backend);
}
