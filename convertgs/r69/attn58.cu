#include <cuda_runtime.h>
#include <math.h>
// One row per warp, k=8. Packed q(4), k(4), v(24). Edges are immutable.
// Graph indices are int32. FP32 score and accumulator even for small logits.
constexpr unsigned mask58=0xffffffffu;
__device__ inline float reduce58(float s){
#pragma unroll
 for(int d=16;d;d>>=1)s+=__shfl_down_sync(mask58,s,d);
 return __shfl_sync(mask58,s,0);
}
__global__ void forward58(int N,const int* idx,const float* bias,const float* x,float* out,float* w){
 int t=blockIdx.x*blockDim.x+threadIdx.x,i=t/32,l=t&31;
 if(i>=N)return;
 int j=(l<8)?idx[i*8+l]:0;
 float s=-1.e30f;
 if(l<8){
   float4 q=reinterpret_cast<const float4*>(x+32*i)[0],k=reinterpret_cast<const float4*>(x+32*j)[1];
   s=.5f*(q.x*k.x+q.y*k.y+q.z*k.z+q.w*k.w)+bias[8*i+l];
 }
 float m=s;
#pragma unroll
 for(int z=4;z;z>>=1)m=fmaxf(m,__shfl_xor_sync(mask58,m,z));
 float a=__expf(s-__shfl_sync(mask58,m,0)),e=a;
#pragma unroll
 for(int z=4;z;z>>=1)e+=__shfl_xor_sync(mask58,e,z);
 a=a/__shfl_sync(mask58,e,0);
 if(l<8)w[8*i+l]=a;
 float y=0;
#pragma unroll
 for(int p=0;p<8;p++){
   int b=__shfl_sync(mask58,j,p);
   float r=__shfl_sync(mask58,a,p);
   if(l<24)y+=r*x[32*b+8+l];
 }
 if(l<24)out[24*i+l]=y;
}
__global__ void backward58(int N,const int* idx,const float* x,const float* w,const float* out,
                           const float* dy,float* dx){
 int t=blockIdx.x*blockDim.x+threadIdx.x,i=t/32,l=t&31;
 if(i>=N)return;
 int j=(l<8)?idx[i*8+l]:0;
 float a=(l<8)?w[i*8+l]:0, q=(l<4)?x[i*32+l]:0;
 float v=(l<24)?dy[i*24+l]:0,y=(l<24)?out[i*24+l]:0,g=0;
#pragma unroll
 for(int p=0;p<8;p++){
   int b=__shfl_sync(mask58,j,p);
   float r=__shfl_sync(mask58,a,p);
   float d=reduce58(l<24?(x[b*32+8+l]-y)*v:0.f)*r*.5f;
   if(l<4){
     g+=d*x[32*b+4+l];
     atomicAdd(dx+32*b+4+l,d*q);
   }
   if(l<24)atomicAdd(dx+32*b+8+l,r*v);
 }
 if(l<4)dx[32*i+l]=g;
}
extern "C" int attend58(cudaStream_t st,int n,const int* idx,const float* bias,const float* x,float* out,float* w){
 forward58<<<(n+7)/8,256,0,st>>>(n,idx,bias,x,out,w);
 return int(cudaGetLastError());
}
extern "C" int grad58(cudaStream_t st,int n,const int* idx,const float* x,const float* w,const float* out,const float* dy,float* dx){
 backward58<<<(n+7)/8,256,0,st>>>(n,idx,x,w,out,dy,dx);
 return int(cudaGetLastError());
}
