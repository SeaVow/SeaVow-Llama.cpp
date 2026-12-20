#include "ggml-cuda/hrs-decode.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>

#define GPU_OK(x) do { cudaError_t err=(x); if (err!=cudaSuccess) { fprintf(stderr,"%d: %s\n",__LINE__,cudaGetErrorString(err)); exit(1); } } while(0)

constexpr int count = 65536;
constexpr int stride = count + 3;

template<typename T>
__global__ void reference(const float * x, T * out) {
    const int i = blockDim.x*blockIdx.x+threadIdx.x;
    if constexpr (std::is_same_v<T,block_hrs_ori>) quantize_f32_hrs_ori_block(x+i*32,out+i);
    else if constexpr (std::is_same_v<T,block_hrs_ver>) quantize_f32_hrs_ver_block(x+i*32,out+i);
    else quantize_f32_hrs_rat_block(x+i*32,out+i);
}

template<int bits, typename T, typename I>
void compare(const float * x) {
    I * index;
    I row = 1;
    T * truth, * result;
    const size_t bytes = 3*stride*sizeof(T);
    GPU_OK(cudaMalloc(&truth,bytes));
    GPU_OK(cudaMalloc(&result,bytes));
    GPU_OK(cudaMalloc(&index,sizeof(I)));
    GPU_OK(cudaMemcpy(index,&row,sizeof(I),cudaMemcpyHostToDevice));
    GPU_OK(cudaMemset(truth,0xa5,bytes));
    GPU_OK(cudaMemset(result,0xa5,bytes));
    reference<<<count/128,128>>>(x,truth+stride);
    GPU_OK(cudaGetLastError());
    hrs_decode_row<bits,T,I><<<count,32>>>(x,index,result,stride);
    GPU_OK(cudaGetLastError());
    std::vector<unsigned char> a(bytes),b(bytes);
    GPU_OK(cudaMemcpy(a.data(),truth,bytes,cudaMemcpyDeviceToHost));
    GPU_OK(cudaMemcpy(b.data(),result,bytes,cudaMemcpyDeviceToHost));
    int diffs = 0;
    for (size_t i=0;i<bytes;++i) if (a[i]!=b[i]) {
        if (diffs<3) printf("block %lld byte %zu: %u vs %u\n",(long long)(i/sizeof(T))-stride,i%sizeof(T),a[i],b[i]);
        ++diffs;
    }
    printf("bits=%d index=%zu blocks=%d differing bytes=%d\n",bits,sizeof(I)*8,count,diffs);
    if (diffs) exit(2);
    GPU_OK(cudaFree(index)); GPU_OK(cudaFree(truth)); GPU_OK(cudaFree(result));
}

int main() {
    std::vector<float> input(count*32);
    unsigned seed = 43;
    for (int i=0;i<count;++i) for (int j=0;j<32;++j) {
        seed = seed*1664525u+1013904223u;
        float v = float(seed>>8)/8388608.0f-1.0f;
        if (i%17==0) v=0;
        if (i%17==1) v=1e-12f;
        if (i%17==2) v=j==i%32 ? 1.0f : 0.0f;
        if (i%17==3) v=j%2 ? -1.0f : 1.0f;
        if (i%17==4) v*=1e-7f;
        if (i%17==5) v*=1000.0f;
        input[i*32+j]=v;
    }
    float * x;
    GPU_OK(cudaMalloc(&x,input.size()*sizeof(float)));
    GPU_OK(cudaMemcpy(x,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice));
    compare<4,block_hrs_rat,int32_t>(x);
    compare<4,block_hrs_rat,int64_t>(x);
    compare<5,block_hrs_ver,int32_t>(x);
    compare<5,block_hrs_ver,int64_t>(x);
    compare<6,block_hrs_ori,int32_t>(x);
    compare<6,block_hrs_ori,int64_t>(x);
    GPU_OK(cudaFree(x));
}
