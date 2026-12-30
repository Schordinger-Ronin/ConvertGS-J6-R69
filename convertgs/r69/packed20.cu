// CUDA evaluation of field17, preserving its weights, projections and limits.
// The input scatter and the image-space GT calculation are unchanged.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
namespace P20 {
__device__ __forceinline__ float sq(float v){return v*v;}
__device__ __forceinline__ float sat1(float v,float b){return v*rsqrtf(1.f+sq(v/b));}
struct Term{float z,a,d;};
__device__ __forceinline__ Term term(float g,float v,float h,float noise2,float f2,float candidate){
    float e=g*g,f=h*noise2+f2;
    return {g*rsqrtf(.86f*e+3.f*v+f),(e-v)/(e+v+f),candidate};
}
__device__ __forceinline__ void put(half* dest,int plane,int k,Term term,float hi){
    dest[k]=__float2half(term.z);
    dest[plane+k]=__float2half(term.a);
    dest[plane*2+k]=__float2half(sat1(term.d,hi));
}
__device__ __forceinline__ float3 inverse3(const float* H,const float* rhs,float offset){
    float a=H[0],b=H[1],c=H[2],x=H[3],y=H[4],z=H[5];
    float adj=(a+b+c)*(.083f/3.f)+offset;a+=adj;b+=adj;c+=adj;
    float f=b*c-z*z,l=x*z-b*y,m=y*z-c*x;
    float det=fmaxf(a*f+x*m+y*l,1.e-27f);
    float u=rhs[0],v=rhs[1],w=rhs[2];
    return make_float3((f*u+m*v+l*w)/det,(m*u+(a*c-y*y)*v+(x*y-a*z)*w)/det,(l*u+(x*y-a*z)*v+(a*b-x*x)*w)/det);
}
__device__ __forceinline__ float4 tangent(const float* q,float x,float y,float z){
    return make_float4(-.5f*(x*q[1]+y*q[2]+z*q[3]), .5f*(q[0]*x+y*q[3]-z*q[2]),
        .5f*(q[0]*y+z*q[1]-x*q[3]),.5f*(q[0]*z+x*q[2]-y*q[1]));
}
__global__ void evidence(int n,const float* G,const float* B,const float* now,const float* start,const float* unit,
        const float* hi,const float* order,half* out,float a,float sigma2,float f2){
 int tid=blockDim.x*blockIdx.x+threadIdx.x;
 int i=tid/32,l=tid&31;if(i>=n)return;
 const float* x=now+i*75;const float* base=start+i*75;
 half* dest=out+i*75;int plane=n*75;
 #pragma unroll
 for(int k=l;k<75;k+=32){
    float t=x[k]-base[k];if(k<3)t/=unit[i*2];if(k>=59)t/=unit[i*2+1];
    dest[3*plane+k]=__float2half(t);
 }
 const float* g=G+i*48;
 if(l<16){
    const float* b=B+i*256+4*l;
    float weight=order[l];
    #pragma unroll
    for(int k=0;k<4;k++){
        float d=b[128+k]*weight;
        #pragma unroll
        for(int j=8;j>=1;j/=2)d+=__shfl_xor_sync(0xffffu,d,j,16);
        float cand=b[k]*weight/(d+a*(k==3?.003f:.004f));
        int off=k==3?59+l:11+l*3+k;
        put(dest,plane,off,term(b[k],b[64+k],b[128+k],sigma2,f2,cand),hi[off]);
    }
 }else if(l<19){
    int group=l-16;
    const float *v=g+3*group,*h=g+20+6*group;
    float3 step=inverse3(h,v,a*(group==0?.0014f:(group==1?.0012f:.0035f)));
    Term xx=term(v[0],v[10],h[0],sigma2,f2,step.x);
    Term yy=term(v[1],v[11],h[1],sigma2,f2,step.y);
    Term zz=term(v[2],v[12],h[2],sigma2,f2,step.z);
    if(group<2){
        put(dest,plane,3*group,xx,hi[3*group]);
        put(dest,plane,3*group+1,yy,hi[3*group+1]);
        put(dest,plane,3*group+2,zz,hi[3*group+2]);
    }else{
        float4 zv=tangent(x+7,xx.z,yy.z,zz.z);
        float4 dv=tangent(x+7,xx.d,yy.d,zz.d);
        float conf=(xx.a+yy.a+zz.a)/3.f;
        put(dest,plane,7,{zv.x,conf,dv.x},hi[7]);
        put(dest,plane,8,{zv.y,conf,dv.y},hi[8]);
        put(dest,plane,9,{zv.z,conf,dv.z},hi[9]);
        put(dest,plane,10,{zv.w,conf,dv.w},hi[10]);
    }
 }else if(l==19){
    put(dest,plane,6,term(g[9],g[19],g[38],sigma2,f2,g[9]/(g[38]+.0007f*a)),hi[6]);
 }
}
struct Options{float mo,gain,memory,anchor,coherence,fraction,projection,cap,interaction;};
__device__ __forceinline__ int band(int k){
    if(k<11)return k<3?0:k<6?1:k<7?2:3;
    if(k<59)return k<14?4:k<23?5:k<38?6:7;
    return k<60?8:k<63?9:k<68?10:11;
}
__global__ void move(int n,const half* z,const half* vote,const half* cand,const half* lag,const half* v,
        const half* peer,const float* gain,int heads,const float* r,const float* env,float* d,Options args){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    int i=t/32,l=t&31;if(i>=n)return;
    int j=l%12,loc=i*heads+j;
    float a=r[j],u=r[j+12],b=r[j+24],k=r[j+36],m=0.f;
    if(gain){
        a*=expf(1.65f*tanhf(gain[loc]));
        u*=expf(1.5f*tanhf(gain[loc+12]));
        float f=tanhf(gain[loc+24]);
        b+=((f>0.f)?(.943f-b):(b-.03f))*f;
        k*=expf(1.8f*tanhf(gain[loc+36]));
        if(heads==60&&peer)m=.88f*args.interaction*tanhf(gain[loc+48]);
    }
    b=fminf(.95f,fmaxf(0.f,b*args.memory))-args.mo;
    #pragma unroll
    for(int h=0;h<3;h++){
        int p=l+32*h;int cls=band(p);
        float live=__shfl_sync(0xffffffffu,a,cls);
        float obs=__shfl_sync(0xffffffffu,u,cls);
        float carry=__shfl_sync(0xffffffffu,b,cls);
        float keep=__shfl_sync(0xffffffffu,k,cls);
        float exchange=__shfl_sync(0xffffffffu,m,cls);
        if(p<75){
            int o=i*75+p;
            float pair=__half2float(vote[o]);
            float ww=1.f+.82f*args.coherence*pair;
            float x=__half2float(z[o])-(peer?exchange*__half2float(peer[o]):0.f);
            float step=args.gain*ww*(args.fraction*live*x+args.projection*obs*__half2float(cand[o]));
            step-=__half2float(lag[o])*args.anchor*keep*(.68f-.54f*pair);
            if(v)step+=__half2float(v[o])*carry;
            float cap=.28f*args.cap*env[p];
            d[o]=cap*tanhf(step/cap);
        }
    }
}
}
extern "C" int basis20(cudaStream_t s,int n,const float* G,const float* B,const float* current,const float* base,const float* unit,
        const float* hi,const float* order,half* out,float scale,float sigma2,float floor2){
 P20::evidence<<<(n+7)/8,256,0,s>>>(n,G,B,current,base,unit,hi,order,out,scale,sigma2,floor2);
 return int(cudaGetLastError());
}
extern "C" int motion20(cudaStream_t s,int n,const half* z,const half* vote,const half* cand,const half* lag,const half* v,
        const half* peer,const float* gain,int heads,const float* r,const float* env,float* d,P20::Options options){
 P20::move<<<(n+7)/8,256,0,s>>>(n,z,vote,cand,lag,v,peer,gain,heads,r,env,d,options);
 return int(cudaGetLastError());
}
