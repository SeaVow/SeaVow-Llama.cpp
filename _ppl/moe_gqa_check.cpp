// Direct ggml CUDA packed-cache attention check. Run with GQA disabled/enabled in separate processes.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <vector>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr,"failed %s:%d\n",#c,__LINE__); std::exit(1); } } while(0)

static void sample(ggml_backend_t gpu, ggml_type kt, ggml_type vt, int n, FILE * out) {
    auto * ctx = ggml_init({4*1024*1024,nullptr,true});
    auto * q = ggml_new_tensor_3d(ctx,GGML_TYPE_F32,128,1,32);
    auto * mask = ggml_new_tensor_2d(ctx,GGML_TYPE_F16,n,1);
    auto * k = ggml_new_tensor_3d(ctx,kt,128,2,n);
    auto * v = ggml_new_tensor_3d(ctx,vt,128,2,n);
    auto * op = ggml_flash_attn_ext(ctx,q,ggml_permute(ctx,k,0,2,1,3),ggml_permute(ctx,v,0,2,1,3),mask,0.08838834765f,0,0);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,op);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx,gpu);
    CHECK(buffer && ggml_backend_supports_op(gpu,op));
    std::mt19937 rng(n*13+kt);
    std::vector<float> queries(4096),res(4096);
    for (float & a: queries) a=(int(rng()%2048)-1024)/512.f;
    ggml_backend_tensor_set(q,queries.data(),0,ggml_nbytes(q));
    for (auto * t : {k,v}) {
        std::vector<unsigned short> values(ggml_nbytes(t)/2);
        for (auto & a:values) a=rng();
        for (size_t i=0;i<values.size();i+=t->nb[0]/2) values[i]=rng()%11 ? 0x3700+rng()%5000 : 0;
        ggml_backend_tensor_set(t,values.data(),0,ggml_nbytes(t));
    }
    for (int mode=0;mode<4;++mode) {
        std::vector<unsigned short> masks(n,0);
        for (int i=0;i<n;i++) {
            if (mode==1 && i>=n-97) masks[i]=0xfc00;
            if (mode==2) masks[i]=i%11 ? 0xfc00 : 0xb800;
            if (mode==3) masks[i]=0xfc00;
        }
        ggml_backend_tensor_set(mask,masks.data(),0,ggml_nbytes(mask));
        CHECK(ggml_backend_graph_compute(gpu,graph)==GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(op,res.data(),0,ggml_nbytes(op));
        for (auto a:res) CHECK(std::isfinite(a) && (mode!=3 || a==0));
        CHECK(std::fwrite(res.data(),sizeof(float),4096,out)==4096);
        if (mode==1 && n==32768) {
            for (int trial=0;trial<3;trial++) {
                auto start=std::chrono::steady_clock::now();
                for(int i=0;i<100;i++) CHECK(ggml_backend_graph_compute_async(gpu,graph)==GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(gpu);
                double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/100;
                std::printf("%s-%s %d %.3f\n",ggml_type_name(kt),ggml_type_name(vt),trial,us);
            }
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main(int argc,char ** argv) {
    CHECK(argc==2);
    auto * gpu=ggml_backend_cuda_init(0);
    CHECK(gpu);
    auto * out=std::fopen(argv[1],"wb");
    CHECK(out);
    for(auto type:{GGML_TYPE_HRS_ORI,GGML_TYPE_HRS_RAT,GGML_TYPE_HRS_INA}) {
        for(int i:{0,1}) for(int n:{8192,16640,32768}) sample(gpu,type,ggml_type(int(type)+i),n,out);
    }
    CHECK(!std::fclose(out));
    ggml_backend_free(gpu);
}
