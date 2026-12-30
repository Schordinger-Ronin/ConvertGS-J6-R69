// Use the Stage 1 forward passes, no approximation of the support rule.
// Only compute image derivatives here. No per-scene optimization is performed.
#include "measure.cu"
#include <cuda_runtime.h>
struct Tune {
 float xy,scale,rot,opacity,dc,rest,weight,wrest;
 float l1,l2,ssim,charb,b1,b2,eps,decay;
};
__constant__ float blur42[11]={0.00102838008448f,0.00759875813524f,0.0360007721284f,
 0.10936068951f,0.21300553771f,0.26601172486f,0.21300553771f,0.10936068951f,
 0.0360007721284f,0.00759875813524f,0.00102838008448f};
__device__ inline V3 cross3(V3 a,V3 b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
__device__ inline V3 xyz4(float4 a){return {a.x,a.y,a.z};}
__device__ inline float4 p4(V3 a,float w){return make_float4(a.x,a.y,a.z,w);}
__device__ inline float4 sum4(float4 a,float4 b){return make_float4(a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w);}
__device__ inline float4 prod4(float4 a,float b){return make_float4(a.x*b,a.y*b,a.z*b,a.w*b);}
__device__ inline void zero4(float4&a){a=make_float4(0.f,0.f,0.f,0.f);}
__global__ void normalize42(const float4 *im,float* rgb,int p,float bg){
 int i=idx1(); if(i>=p)return;
 float4 a=im[i];float t=1.f/(a.w+bg);
 rgb[i]=a.x*t;rgb[p+i]=a.y*t;rgb[2*p+i]=a.z*t;
}
// PLANAR buffer: [5,3,H,W] for horizontal preblur, [3,3,H,W] for partials.
__global__ void horizontal42(const float* rgb,const half* target,float* temp,int w,int h){
 const int i=idx1(),n=w*h*3; if(i>=n)return;
 int x=i%w;float m[5]={};
 #pragma unroll
 for(int k=-5;k<=5;k++){
  if((unsigned)(x+k)>=(unsigned)w)continue;
  float l=blur42[k+5],a=sat(rgb[i+k],0.f,1.f),b=__half2float(target[i+k]);
  m[0]+=l*a;m[1]+=l*b;m[2]+=l*a*a;m[3]+=l*a*b;m[4]+=l*b*b;
 }
 #pragma unroll
 for(int j=0;j<5;j++)temp[i+n*j]=m[j];
}
__global__ void vertical42(const float* temp,float* partial,int w,int h,float* report){
 const int i=idx1(),n=w*h*3;float ss=0.f;
 if(i<n){
  int y=(i/w)%h;float m[5]={};
  #pragma unroll
  for(int k=-5;k<=5;k++){
   if((unsigned)(y+k)>=(unsigned)h)continue;
   #pragma unroll
   for(int j=0;j<5;j++)m[j]+=blur42[k+5]*temp[i+n*j+k*w];
  }
  float x=m[0],b=m[1],A=2*x*b+.0001f,B=2*(m[3]-x*b),C=x*x+b*b+.0001f,D=m[2]+m[4]-x*x-b*b+.0009f;
  B+=.0009f;
  float inv=1.f/(C*D); ss=A*B*inv;
  partial[i]=b*(B-A)*inv+x*ss*(C-D)*inv;
  partial[i+n]=-ss/D;
  partial[i+n*2]=A*inv;
 }
 if(report){
  float v=sumWarp(i<n?1.f-ss:0.f);
  if(!(i&31))atomicAdd(report+1,v/(float)n);
 }
}
__global__ void blurvert42(const float* input,float* dst,int w,int h){
 const int i=idx1();if(i>=9*w*h)return;
 int y=i/w%h; float v=0.f;
 #pragma unroll
 for(int k=-5;k<=5;k++)if((unsigned)(y+k)<(unsigned)h)v+=input[i+k*w]*blur42[k+5];
 dst[i]=v;
}
__global__ void end42(Tune t,const float* temp,const float4 *im,const float* rgb,const half* gt,float4* adj,int w,int h,float bg,float* report){
 int i=idx1(),p=w*h,n=3*p;
 float total=0.f,sq=0.f,db=0.f;
 if(i<p){
  int x=i%w;
  float grad[3];
  #pragma unroll
  for(int j=0;j<3;j++){
   int a=i+j*p;
   float raw=rgb[a],z=sat(raw,0.f,1.f),y=__half2float(gt[a]),d=z+.02f*(raw-z)-y;
   float ch=sqrtf(d*d+t.charb*t.charb);
   float l=t.l1*d/fmaxf(1.e-20f,ch)+2.f*t.l2*d;
   if(t.ssim!=0.f){
    float f[3]={};
    #pragma unroll
    for(int k=-5;k<=5;k++){
     if((unsigned)(x+k)>=(unsigned)w)continue;
     #pragma unroll
     for(int b=0;b<3;b++)f[b]+=temp[a+k+b*n]*blur42[k+5];
    }
    grad[j]=raw==z?l-2*t.ssim*(f[0]+z*f[1]+y*f[2]):.02f*l;
   }else grad[j]=raw==z?l:.02f*l;
   total+=t.l1*ch+t.l2*d*d;sq+=(z-y)*(z-y);
  }
  float4 a=im[i];float inv=1.f/(a.w+bg);
  V3 da=read3(grad)*inv;
  db=-d3(da,un(a))*inv;
  adj[i]=p4(da,db);
 }
 if(report){
  total=sumWarp(total);db=sumWarp(db);sq=sumWarp(sq);
  if(!(i&31)){atomicAdd(report,total/n);atomicAdd(report+2,db);atomicAdd(report+4,sq/n);}
 }
}
__global__ void collect42(Cam c,const Item* items,const int2* jobs,const int* count,const float4* adj,float* grad){
 if(count[1])return;
 int idx=idx1(),lane=idx&31;
 for(int job=idx/32;job<count[0];job+=gridDim.x*(blockDim.x/32)){
  const int2 key=jobs[job];const Item e=items[key.x];
  int end=min(e.len,key.y+pixelsPerJob);
  float a[10]={};
  for(int i=key.y+lane;i<end;i+=32){
   int row=i/e.width,x=e.left+i-row*e.width,y=e.top+row;
   float dx=x-e.p.x,dy=y-e.p.y,alpha=qpixel(e.p,dx,dy);
   if(alpha<1.f/255.f)continue;
   float4 d=adj[x+y*c.w];float q=alpha*e.vi;
   float sx=dx*e.p.a+dy*e.p.b,sy=dx*e.p.b+dy*e.p.c;
   float g=q*(d3(un(d),e.col)+d.w);
   a[0]+=d.x*q;a[1]+=d.y*q;a[2]+=d.z*q;a[3]+=g;
   a[4]+=sx*g;a[5]+=sy*g;
   a[6]+=sx*sx*g;a[7]+=sx*sy*g;a[8]+=sy*sy*g;
   a[9]+=q;
  }
  #pragma unroll
  for(int j=0;j<10;j++){
   float u=sumWarp(a[j]);
   if(!lane)atomicAdd(grad+key.x*10+j,u);
  }
 }
}
struct Raw42{V3 x,s;float logit;float step;float4 q;};
static_assert(sizeof(Raw42)==48);
struct Moments{Raw42 m,v;};
struct SHmom{float4 m,v;};
struct Buffer42{
 Loc* geo;
 float4* sh;
 const Item* items;
 const int2* jobs;
 const int* count;
 Raw42* raw;
 Moments* state;
 SHmom* shstate;
 const float2* units;
 const float *grad;
 float *output;
 float4 *shout;
};
__device__ inline V3 clipped_col(const Item& e,const float*g){
 return {e.col.x>0?g[0]:0.f,e.col.y>0?g[1]:0.f,e.col.z>0?g[2]:0.f};
}
__device__ inline V3 dbasis42(const float4* sh,V3 d,float4 grad){
 float s[16];
 #pragma unroll
 for(int j=0;j<16;j++)s[j]=d3(un(sh[j]),un(grad))+sh[j].w*grad.w;
 float x=d.x,y=d.y,z=d.z;V3 a={-.48860251190292f*s[3],-.48860251190292f*s[1],.48860251190292f*s[2]};
 a.x+=1.0925484305920792f*(y*s[4]-z*s[7]+x*s[8])-.63078313050504f*x*s[6];
 a.y+=1.0925484305920792f*(x*s[4]-z*s[5]-y*s[8])-.63078313050504f*y*s[6];
 a.z+=1.26156626101008f*z*s[6]-1.0925484305920792f*(x*s[7]+y*s[5]);
 float b=-.59004358992664f,h=2.890611442640554f,j=-.457045799464466f,k=.3731763325901154f,l=1.445305721320277f;
 float X=x*x,Y=y*y,Z=z*z;
 a.x+=b*(6*x*y*s[9]+3*(X-Y)*s[15])+h*y*z*s[10]+j*((4*Z-3*X-Y)*s[13]-2*x*y*s[11])-6*k*x*z*s[12]+2*l*x*z*s[14];
 a.y+=b*(3*(X-Y)*s[9]-6*x*y*s[15])+h*x*z*s[10]+j*((4*Z-X-3*Y)*s[11]-2*x*y*s[13])-6*k*y*z*s[12]-2*l*y*z*s[14];
 a.z+=h*x*y*s[10]+8*j*z*(y*s[11]+x*s[13])+k*(6*Z-3*(X+Y))*s[12]+l*(X-Y)*s[14];
 return a-d*d3(a,d);
}
__global__ void spatial42(Cam c,float sigma,Tune t,Buffer42 b,float* report){
 if(b.count[1])return;
 for(int k=idx1();k<b.count[0];k+=gridDim.x*blockDim.x){
  int2 key=b.jobs[k];if(key.y)continue;
  int id=key.x;const float* g=b.grad+id*10;
  if(g[9]<=0)continue;
  Raw42 r=b.raw[id];
  const Item e=b.items[id];const Loc p=b.geo[id];
  float iz=1.f/e.p.z;
  float rx=(e.p.x-.5f*(c.w-1))/c.fx,ry=(e.p.y-.5f*(c.h-1))/c.fy;
  float limx=.65f*c.w/c.fx,limy=.65f*c.h/c.fy;
  V3 Z=read3(c.R+8),X=read3(c.R),Y=read3(c.R+4);
  V3 ex=(X-Z*sat(rx,-limx,limx))*(c.fx*iz),ey=(Y-Z*sat(ry,-limy,limy))*(c.fy*iz);
  V3 du=e.u*g[6]+e.v*g[7],dv=e.u*g[7]+e.v*g[8];
  V3 gu=unlocal(p,du),gv=unlocal(p,dv);
  float ux=(g[4]-(fabsf(rx)<limx?d3(gu,Z)*iz:0.f))*c.fx*iz;
  float uy=(g[5]-(fabsf(ry)<limy?d3(gv,Z)*iz:0.f))*c.fy*iz;
  float uz=-(d3(du,e.u)+d3(dv,e.v))*iz-ux*rx-uy*ry-g[3]/(sigma-e.p.z);
  V3 dx=X*ux+Y*uy+Z*uz;
  V3 ds={du.x*e.u.x+dv.x*e.v.x,du.y*e.u.y+dv.y*e.v.y,du.z*e.u.z+dv.z*e.v.z};
  V3 torque=cross3(gu,ex)+cross3(gv,ey);
  V3 qv={r.q.y,r.q.z,r.q.w};
  V3 drv=(torque*r.q.x+cross3(torque,qv))*2.f;
  float4 dq={-2.f*d3(torque,qv),drv.x,drv.y,drv.z};
  float doo=g[3]*(1.f-e.p.amp);
  if(report)atomicAdd(report+3,g[3]*e.p.z/(sigma*(sigma-e.p.z)));
  {
    float4 dc=p4(clipped_col(e,g),g[3]*(1-e.p.z/sigma)/e.vi);
    V3 vec=p.x-read3(c.center);
    dx=dx+dbasis42(b.sh+16*id,e.dir,dc)*rsqrtf(fmaxf(d3(vec,vec),1.e-12f));
    float *out=b.output+id*11;
    out[0]+=dx.x;out[1]+=dx.y;out[2]+=dx.z;
    out[3]+=ds.x;out[4]+=ds.y;out[5]+=ds.z;
    out[6]+=dq.x;out[7]+=dq.y;out[8]+=dq.z;out[9]+=dq.w;out[10]+=doo;
  }
 }
}
__global__ void coeff42(float sigma,Tune t,Buffer42 b){
 if(b.count[1])return;
 for(int k=idx1();k<b.count[0]*16;k+=gridDim.x*blockDim.x){
  int2 key=b.jobs[k/16];if(key.y)continue;
  int id=key.x,j=k&15;const float* g=b.grad+id*10;
  if(g[9]<=0)continue;
  int m=id*16+j;
  const Item& e=b.items[id];float h[16];basis(e.dir,h);
  float4 a=prod4(p4(clipped_col(e,g),g[3]*(1.f-e.p.z/sigma)/e.vi),h[j]);
   b.shout[m]=sum4(b.shout[m],a);
 }
}
extern "C" int adjoint42(cudaStream_t st,int n,Cam c,Params p,Tune t,Buffer42 b,
 const float4* img,half* target,float* rgb,float* temp,float* partial,float4* adj,float* report,int update){
 int pix=c.w*c.h;
 normalize42<<<(pix+255)/256,256,0,st>>>(img,rgb,pix,p.wb);
 if(t.ssim!=0.f){
  horizontal42<<<(3*pix+255)/256,256,0,st>>>(rgb,target,temp,c.w,c.h);
  vertical42<<<(3*pix+255)/256,256,0,st>>>(temp,partial,c.w,c.h,report);
  blurvert42<<<(9*pix+255)/256,256,0,st>>>(partial,temp,c.w,c.h);
 }
 end42<<<(pix+255)/256,256,0,st>>>(t,temp,img,rgb,target,adj,c.w,c.h,p.wb,report);
 cudaMemsetAsync((void*)b.grad,0,n*10*sizeof(float),st);
 collect42<<<12288,128,0,st>>>(c,b.items,b.jobs,b.count,adj,(float*)b.grad);
 if(update)return int(cudaErrorInvalidValue);
 {
  spatial42<<<2048,128,0,st>>>(c,p.sigma,t,b,report);
  coeff42<<<4096,128,0,st>>>(p.sigma,t,b);
 }
 return (int)cudaGetLastError();
}
