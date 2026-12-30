// WSR local response: preserve RGB-weight coupling and orientation within shape blocks.
// No gradients, moments, or state are applied to scene tensors. Outputs feed a neural network.
// The optical derivative convention (piecewise constant support and SH ray).
#include "projection.cuh"
__device__ inline void m12outer(float f, float a,float b,float c,float* v){
    v[0]+=f*a*a;v[1]+=f*b*b;v[2]+=f*c*c;
    v[3]+=f*a*b;v[4]+=f*a*c;v[5]+=f*b*c;
}
__global__ void probe12(Cam full,Cam c,Params prm,Buffer42 b,const float4* im,const half* gt,
           float* tmp,int st,int ox,int oy,float robust,float lift) {
 if(b.count[1])return;
 int tid=idx1(),lane=tid&31,plane=full.w*full.h;
 for(int job=tid/32;job<b.count[0];job+=gridDim.x*(blockDim.x/32)){
   const int2 key=b.jobs[job];const int id=key.x;
   const Item e=b.items[id];
   const int end=min(e.len,key.y+pixelsPerJob);
   const Loc p=b.geo[id];float radius=b.units[id].x;
   V3 Z=read3(full.R+8),X=read3(full.R),Y=read3(full.R+4);
   float iz=1.f/e.p.z;
   float rx=(e.p.x-.5f*(full.w-1))/full.fx,ry=(e.p.y-.5f*(full.h-1))/full.fy;
   float limx=.65f*full.w/full.fx,limy=.65f*full.h/full.fy;
   V3 ex=(X-Z*sat(rx,-limx,limx))*(full.fx*iz);
   V3 ey=(Y-Z*sat(ry,-limy,limy))*(full.fy*iz);
   float v[44]={};
   for(int j=key.y+lane;j<end;j+=32){
     int row=j/e.width,x=e.left+j-row*e.width,y=e.top+row;
     float dx=x*st+ox-e.p.x,dy=y*st+oy-e.p.y;
     float alpha=qpixel(e.p,dx,dy);if(alpha<1.f/255.f)continue;
     float4 pixel=im[y*c.w+x];float inv=1.f/(prm.wb+pixel.w);
     float share=alpha*e.vi*inv;
     V3 C=un(pixel)*inv;
     int t=(y*st+oy)*full.w+x*st+ox;
     V3 truth={__half2float(gt[t]),__half2float(gt[t+plane]),__half2float(gt[t+2*plane])};
     V3 err=truth-C;
     float omega=robust>0.f?robust*rsqrtf(robust*robust+d3(err,err)*.33333333f):1.f;
     V3 contrast=e.col-C;
     float cc=d3(contrast,contrast),wg=omega*share,g=wg*d3(contrast,err);
     float wm=wg*(lift+(1.f-lift)*share),dd=cc*wm;
     float sx=dx*e.p.a+dy*e.p.b,sy=dx*e.p.b+dy*e.p.c;
     V3 h=e.u*sx+e.v*sy,uh=unlocal(p,h);
     float ax=(1.f-(fabsf(rx)<limx?d3(uh,Z)*iz:0.f))*full.fx*iz*sx;
     float ay=(1.f-(fabsf(ry)<limy?d3(uh,Z)*iz:0.f))*full.fy*iz*sy;
     V3 dp=(X*ax+Y*ay-Z*(d3(h,h)*iz+ax*rx+ay*ry+1.f/(prm.sigma-e.p.z)))*radius;
     V3 rot=cross3(uh,ex*sx+ey*sy);
     float op=1.f-e.p.amp;
     v[0]+=g*dp.x;v[1]+=g*dp.y;v[2]+=g*dp.z;
     v[3]+=g*h.x*h.x;v[4]+=g*h.y*h.y;v[5]+=g*h.z*h.z;
     v[6]+=g*rot.x;v[7]+=g*rot.y;v[8]+=g*rot.z;v[9]+=g*op;
     m12outer(dd,dp.x,dp.y,dp.z,v+10);
     m12outer(dd,h.x*h.x,h.y*h.y,h.z*h.z,v+16);
     m12outer(dd,rot.x,rot.y,rot.z,v+22);
     v[28]+=dd*op*op;
     v[29]+=wg*err.x;v[30]+=wg*err.y;v[31]+=wg*err.z;v[32]+=g;
     v[33]+=wm;v[34]+=wm*contrast.x;v[35]+=wm*contrast.y;v[36]+=wm*contrast.z;v[37]+=dd;
     v[38]+=share;v[39]+=share*share;v[40]+=share*d3(err,err);
     v[41]+=share*prm.wb*inv;v[42]+=share*cc;v[43]+=fabsf(g);
   }
   #pragma unroll
   for(int k=0;k<44;k++){
       float t=sumWarp(v[k]); if(!lane)atomicAdd(tmp+id*44+k,t);
   }
 }
}
// Each point has one job with offset zero. No atomics are needed after the within-view reduction.
__global__ void sum12(Params p,Buffer42 b,const float* src,float* geo,float4* sh){
 if(b.count[1])return;
 for(int job=idx1();job<b.count[0]*16;job+=blockDim.x*gridDim.x){
   int2 key=b.jobs[job/16];if(key.y)continue;
   int id=key.x,k=job&15;
   const float* v=src+id*44;
   if(v[38]<=0.f)continue;
   Item e=b.items[id];
   float* g=geo+48*id;
   if(k<10){float u=v[k];g[k]+=u;g[k+10]+=u*u;}
   g[k+20]+=v[10+k];if(k<3)g[36+k]+=v[26+k];
   if(k<6)g[39+k]+=v[38+k];
   if(k==0){g[45]+=1.f;g[46]+=v[38]*v[38];g[47]+=v[33];}
   float basis16[16];basis(e.dir,basis16);float h=basis16[k];
   float w=h*(1.f-e.p.z/p.sigma)*b.units[id].y/fmaxf(e.vi,1.e-12f);
   const float mask[3]={(float)(e.col.x>0.f),(float)(e.col.y>0.f),(float)(e.col.z>0.f)};
   float4* dst=sh+id*64+k;
   float4 j=make_float4(h*v[29]*mask[0],h*v[30]*mask[1],h*v[31]*mask[2],w*v[32]);
   dst[0]=sum4(dst[0],j);
   dst[16]=sum4(dst[16],make_float4(j.x*j.x,j.y*j.y,j.z*j.z,j.w*j.w));
   float a=h*h*v[33],f=h*w;
   dst[32]=sum4(dst[32],make_float4(a*mask[0],a*mask[1],a*mask[2],w*w*v[37]));
   dst[48]=sum4(dst[48],make_float4(f*v[34]*mask[0],f*v[35]*mask[1],f*v[36]*mask[2],0.f));
 }
}
extern "C" int metric12(cudaStream_t stream,int n,Cam full,Params p,Buffer42 b,float4* img,
         const half* gt,float* tmp,float* geo,float4* sh,int cap,int stride,int ox,int oy,float robust,float lift){
 Cam c=full;c.w=packN<1>(full.w,stride,ox);c.h=packN<1>(full.h,stride,oy);
 cudaMemsetAsync((void*)b.count,0,sizeof(int),stream);
 cudaMemsetAsync(img,0,c.w*c.h*16,stream);
 scatterCone<16><<<(n+255)/256,256,0,stream>>>(n,full,p,b.geo,b.sh,(Item*)b.items,(int2*)b.jobs,(int*)b.count,cap,stride,ox,oy,nullptr,nullptr);
 dropRGBA<<<12288,128,0,stream>>>(c,b.items,b.jobs,b.count,img,stride,ox,oy);
 cudaMemsetAsync(tmp,0,n*44*sizeof(float),stream);
 probe12<<<6144,128,0,stream>>>(full,c,p,b,img,gt,tmp,stride,ox,oy,robust,lift);
 sum12<<<4096,128,0,stream>>>(p,b,tmp,geo,sh);
 return int(cudaGetLastError());
}
