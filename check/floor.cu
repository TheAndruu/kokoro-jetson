// Memory floor: driver context + weights + scratch + one real kernel
#include <cuda_runtime.h>
#include <cstdio>
static float *W,*S; static size_t nw,ns;
__global__ void fill(float*p,size_t n,float v){size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;for(;i<n;i+=(size_t)gridDim.x*blockDim.x)p[i]=v;}
__global__ void saxpy(const float*a,float*b,size_t n){size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;for(;i<n;i+=(size_t)gridDim.x*blockDim.x)b[i]+=2*a[i];}
#define C(x) do{cudaError_t e=(x);if(e){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e));return 1;}}while(0)
extern "C" int floor_ctx(){C(cudaFree(0));return 0;}
extern "C" int floor_alloc(size_t w,size_t s){nw=w/4;ns=s/4;C(cudaMalloc(&W,w));C(cudaMalloc(&S,s));fill<<<256,256>>>(W,nw,1);fill<<<256,256>>>(S,ns,3);C(cudaDeviceSynchronize());return 0;}
extern "C" int floor_run(float*o){size_t n=nw<ns?nw:ns;saxpy<<<256,256>>>(W,S,n);C(cudaDeviceSynchronize());C(cudaMemcpy(o,S+n-1,4,cudaMemcpyDeviceToHost));return 0;}
