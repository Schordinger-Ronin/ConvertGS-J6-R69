// Fused descriptor of the frozen field17 weights. Uses the rounded half response
// tensors also consumed by the motion layer. The original implementation computes
// several descriptor reductions before rounding; compare both before deploying.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
namespace F20 {
__device__ float log1(float v){return logf(fmaxf(v,1.e-10f))*.23f;}
__device__ float log2p(float v){return log1pf(fmaxf(v,0.f)*240.f)*.31f;}
__device__ float sum16(float x){
 #pragma unroll
 for(int s=8;s>=1;s/=2)x+=__shfl_xor_sync(0xffffu,x,s,16);
 return x;
}
__device__ float max16(float x){
 #pragma unroll
 for(int s=8;s>=1;s/=2)x=fmaxf(x,__shfl_xor_sync(0xffffu,x,s,16));
 return x;
}
__constant__ int seg[13]={0,3,6,7,11,14,23,38,59,60,63,68,75};
__global__ void kernel(int n,const float* pos,const float* G,const float* B,const float* units,const float* median,
                       const half* z,const half* vote,const half* proposal,const half* lag,const half* prev,
                       const float* env,const float* hi,const float* band,half* result,float scale,int j){
 int t=blockDim.x*blockIdx.x+threadIdx.x,i=t/32,l=t&31;if(i>=n)return;
 const float* p=pos+i*75;const float* g=G+i*48;const float* b=B+i*256;
 float u=units[2*i],d=units[2*i+1];
 half* x=result+i*128;
 // Build the 32-element photometric and share descriptor.
 float val=0.f,ms[4],avg=0.f,peak=0.f;
 if(l<16){
    float diag[4];float corr=0.f;
    #pragma unroll
    for(int a=0;a<4;a++){
        float xx=b[128+4*l+a];
        ms[a]=sum16(xx)/16.f;
        diag[a]=xx+.11f*ms[a]+scale*(a==3?.55f:1.4f);
        if(a<3){float v=b[192+4*l+a];corr+=(v/diag[a])*v;}
    }
    float r=fminf(1.f,fmaxf(0.f,1.f-fmaxf(diag[3]-corr,1.e-10f)/fmaxf(diag[3],1.e-10f)));
    avg=sum16(r)/16.f;peak=max16(r);
 }
 avg=__shfl_sync(0xffffffffu,avg,0);peak=__shfl_sync(0xffffffffu,peak,0);
 #pragma unroll
 for(int a=0;a<4;a++)ms[a]=__shfl_sync(0xffffffffu,ms[a],0);
 float mass=fmaxf(g[39],1.e-9f);
 if(l==0)val=.28f*(logf(u)-*median);
 else if(l<4)val=.30f*(p[l+2]-logf(u));
 else if(l==4)val=.33f*p[6];
 else if(l<8)val=.5f*p[6+l];
 else if(l<11||l==12){
    float a=0.f;
    for(int s=0;s<15;s++){
        float f=l==12?p[60+s]:p[6+l+s*3];a+=f*f;
    }
    val=l==12?sqrtf(a/15.f)/d:.18f*logf(a/15.f+1.e-10f);
 }
 else if(l==11)val=.40f*logf(d);
 else if(l==13)val=log1(mass);
 else if(l==14)val=g[40]/mass;
 else if(l==15)val=log1(g[41]/mass);
 else if(l==16)val=g[42]/mass;
 else if(l==17)val=log1(g[43]/mass);
 else if(l==18)val=log1(g[44]/mass);
 else if(l==19)val=log1(g[45]);
 else if(l==20)val=mass*mass/(g[46]*g[45]+.000002f);
 else if(l==21)val=g[47]/mass;
 else if(l==22)val=avg;
 else if(l==23)val=peak;
 else if(l<27){
    const float* h=g+20+6*(l-24);
    val=log2p((h[0]+h[1]+h[2])/3.f);
 }
 else if(l==27)val=log2p(g[38]);
 else val=log2p(ms[l-28]);
 x[l]=__float2half(fminf(5.f,fmaxf(-5.f,val)));
 if(l<12){
    int start=seg[l],hiend=seg[l+1];
    float zsum=0.f,msum=0.f,usum=0.f,lsum=0.f,par=0.f,p2=0.f,pz=0.f;
    for(int k=start;k<hiend;k++){
        int id=i*75+k;
        float a=__half2float(z[id]),v=__half2float(proposal[id])/hi[k],h=__half2float(lag[id])/env[k];
        msum+=__half2float(vote[id]);
        zsum+=a*a;usum+=v*v;lsum+=h*h;par+=a*h;
        if(prev){float d0=__half2float(prev[id])/band[k];p2+=d0*d0;pz+=d0*a;}
    }
    float factor=1.f/float(hiend-start);
    float Z=sqrtf(factor*zsum),L=sqrtf(factor*lsum),P=sqrtf(factor*p2);
    x[32+l]=__float2half(msum*factor*2.3f);x[44+l]=__float2half(Z*2.7f);
    x[56+l]=__float2half(sqrtf(usum*factor)*3.f);
    x[68+l]=__float2half(fminf(6.f,log1pf(6.f*L)));
    x[80+l]=__float2half(par*factor/(Z*L+.002f));
    x[96+l]=__float2half(pz*factor/(.001f+P*Z));x[108+l]=__float2half(log1pf(6.f*P));
 }
 if(l<4)x[92+l]=z[i*75+l];
 if(l<8)x[120+l]=__float2half(l==0?float(j==0):l==1?1.f/float(1+j):l==2?log1pf(float(min(j,8)))*.45f:l==3?float(j>=3):0.f);
}
}
extern "C" int descriptors20(cudaStream_t s,int n,const float* pos,const float* G,const float* B,const float* units,const float* med,
                       const half* z,const half* vote,const half* proposal,const half* lag,const half* prev,
                       const float* env,const float* hi,const float* band,half* result,float scale,int j){
 F20::kernel<<<(n+3)/4,128,0,s>>>(n,pos,G,B,units,med,z,vote,proposal,lag,prev,env,hi,band,result,scale,j);
 return int(cudaGetLastError());
}
