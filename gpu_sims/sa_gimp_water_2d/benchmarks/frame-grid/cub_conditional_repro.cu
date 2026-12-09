#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cstdio>
#include <cstdlib>
#define CK(x) do { auto e=(x); if(e!=cudaSuccess) {std::fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e));return 1;} } while(0)
__global__ void init(unsigned long long* keys,int* ids,int* iterations,int n) {
 int k=blockIdx.x*blockDim.x+threadIdx.x;
 if(k<n){keys[k]=n-k;ids[k]=k;} if(k==0)*iterations=0;
}
__global__ void finish(cudaGraphConditionalHandle h,int* iterations) {
 ++*iterations;cudaGraphSetConditional(h,*iterations<3);
}
int main(int argc,char**) {
 constexpr int n=4096; unsigned long long *keys,*out; int *ids,*sorted,*iterations;
 CK(cudaMalloc(&keys,n*sizeof(*keys)));CK(cudaMalloc(&out,n*sizeof(*out)));
 CK(cudaMalloc(&ids,n*sizeof(int)));CK(cudaMalloc(&sorted,n*sizeof(int)));CK(cudaMalloc(&iterations,sizeof(int)));
 init<<<n/256,256>>>(keys,ids,iterations,n);CK(cudaDeviceSynchronize());
 size_t bytes=0;CK(cub::DeviceRadixSort::SortPairs(nullptr,bytes,keys,out,ids,sorted,n));
 void* temp;CK(cudaMalloc(&temp,bytes));cudaStream_t stream;CK(cudaStreamCreate(&stream));
 cudaGraph_t sort;CK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
 CK(cub::DeviceRadixSort::SortPairs(temp,bytes,keys,out,ids,sorted,n,0,64,stream));
 CK(cudaStreamEndCapture(stream,&sort));
 cudaGraph_t graph=sort;
 if(argc==1){
  CK(cudaGraphCreate(&graph,0));cudaGraphConditionalHandle loop;CK(cudaGraphConditionalHandleCreate(&loop,graph,1,cudaGraphCondAssignDefault));
  cudaGraphNodeParams p{};p.type=cudaGraphNodeTypeConditional;p.conditional.handle=loop;p.conditional.type=cudaGraphCondTypeWhile;p.conditional.size=1;
  cudaGraphNode_t node;CK(cudaGraphAddNode(&node,graph,nullptr,nullptr,0,&p));
  auto body=p.conditional.phGraph_out[0];cudaGraphNode_t child;
  CK(cudaGraphAddChildGraphNode(&child,body,nullptr,0,sort));
  void* args[]={&loop,&iterations};cudaKernelNodeParams kp{};kp.func=(void*)finish;kp.gridDim=dim3(1);kp.blockDim=dim3(1);kp.kernelParams=args;
  CK(cudaGraphAddKernelNode(&node,body,&child,1,&kp));
 }
 cudaGraphExec_t exec;CK(cudaGraphInstantiate(&exec,graph,0));
 for(int i=0;i<(argc==1?1:3);++i)CK(cudaGraphLaunch(exec,stream));
 CK(cudaStreamSynchronize(stream));unsigned long long host[n];CK(cudaMemcpy(host,out,sizeof(host),cudaMemcpyDeviceToHost));
 for(int i=0;i<n;++i)if(host[i]!=(unsigned long long)i+1)return 2;
 std::puts("PASS sorted output");return 0;
}
