// Weighted row action on the fixed 8-neighbor graph. Signed coefficients are read-only features.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
__global__ void avg18(int n,const half* x,const int* ids,const float* bias,const float* mass,half* y,float temp){
 int t=blockIdx.x*blockDim.x+threadIdx.x,i=t/32,l=t&31;if(i>=n)return;
 float p=0;int j=0;
 if(l<8){
    j=ids[i*8+l];p=expf(bias[i*8+l]*temp);
    if(mass && mass[i*8+l]<=0.f)p=0.f;
 }
 float sum=p;
 #pragma unroll
 for(int s=4;s>=1;s/=2)sum+=__shfl_xor_sync(0xffffffffu,sum,s);
 p*=1.f/fmaxf(sum,1.e-12f);
 float a=0,b=0,c=0;
 #pragma unroll
 for(int k=0;k<8;k++){
    float w=__shfl_sync(0xffffffffu,p,k);int r=__shfl_sync(0xffffffffu,j,k);
    a+=w*__half2float(x[r*75+l]);b+=w*__half2float(x[r*75+l+32]);
    if(l<11)c+=w*__half2float(x[r*75+l+64]);
 }
 y[i*75+l]=__float2half(a);y[i*75+l+32]=__float2half(b);
 if(l<11)y[i*75+l+64]=__float2half(c);
}
extern "C" int average18(cudaStream_t st,int n,const half* x,const int* ids,const float* prior,const float* mass,half* out,float temp){
   avg18<<<(n+7)/8,256,0,st>>>(n,x,ids,prior,mass,out,temp);
   return int(cudaGetLastError());
}
