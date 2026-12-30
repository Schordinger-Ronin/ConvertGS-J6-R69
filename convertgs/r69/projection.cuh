// Project the same full-resolution cameras on a staggered pixel grid.
// Stage 2 uses all 16 direction coefficients for every projection.
#include "sparse42.cu"
template<int B> __host__ __device__ inline int packN(int n,int gap,int delta){
    int span=gap*B;
    return n/span*B+min(B,max(0,n%span-delta*B));
}
template<int K>
__global__ void scatterCone(int n,Cam c,Params prm,const Loc* geom,const float4* sh,Item* items,int2* jobs,int* count,int cap,int stride,int ox,int oy,
                            const float4* poles,const float4* delta){
 const int i=idx1();
 if(i>=n)return;
 Loc g=geom[i];Item e;
 if(g.opacity<1.f/255.f||!project(c,g,e.p,e.u,e.v,prm.sigma))return;
 const float x=e.p.x,y=e.p.y,r=e.p.radius;
 float k=2.f*logf(255.f*e.p.amp)+.0002f;
 float rx=sqrtf(k*(d3(e.u,e.u)+.30f))+.012f;
 float ry=sqrtf(k*(d3(e.v,e.v)+.30f))+.012f;
 int nx=(c.w+15)/16,ny=(c.h+15)/16;
 int left=max(bmin(x,r,nx)*16,int(ceilf(x-rx))),top=max(bmin(y,r,ny)*16,int(ceilf(y-ry)));
 int right=min(min(bmax(x,r,nx)*16,c.w),int(floorf(x+rx))+1),bottom=min(min(bmax(y,r,ny)*16,c.h),int(floorf(y+ry))+1);
 left=packN<1>(left,stride,ox);right=packN<1>(right,stride,ox);
 top=packN<1>(top,stride,oy);bottom=packN<1>(bottom,stride,oy);
 if(right<=left||bottom<=top)return;
 V3 d=unit(g.x-read3(c.center));e.dir=d;
 float h[16];basis(d,h);
 V3 col={.5f,.5f,.5f};float vi=0.f;
 #pragma unroll
 for(int u=0;u<16;u++){
    float4 a=sh[16*i+u];
    col=col+un(a)*h[u];vi+=a.w*h[u];
 }
 static_assert(K==16);
 e.col=positive(col);
 e.vi=vi*(1.f-e.p.z/prm.sigma);
 if(!(e.vi>0.f))return;
 e.left=left;e.top=top;e.width=right-left;e.len=(right-left)*(bottom-top);
 int m=(e.len+pixelsPerJob-1)/pixelsPerJob;
 int off=atomicAdd(count,m);
 if(off<0||off+m>cap){atomicExch(count+1,1);return;}
 items[i]=e;
 for(int j=0;j<m;j++)jobs[off+j]=make_int2(i,j*pixelsPerJob);
}
__global__ void dropRGBA(Cam c,const Item* items,const int2* jobs,const int* count,
                         float4* image,int stride,int ox,int oy){
 if(count[1])return;
 const int idx=idx1(),lane=idx&31;
 for(int j=idx/32;j<count[0];j+=gridDim.x*(blockDim.x/32)){
  const int2 key=jobs[j];
  const Item e=items[key.x];
  const int end=min(key.y+pixelsPerJob,e.len);
  for(int k=key.y+lane;k<end;k+=32){
   int r=k/e.width,x=e.left+k-r*e.width,y=e.top+r;
   float alpha=qpixel(e.p,x*stride+ox-e.p.x,y*stride+oy-e.p.y);
   if(alpha<1.f/255.f)continue;
   const float q=alpha*e.vi;
   int m=y*c.w+x;
#if __CUDA_ARCH__ >= 900
   atomicAdd(&image[m],p4(e.col*q,q));
#else
   atomicAdd(&image[m].x,e.col.x*q);atomicAdd(&image[m].y,e.col.y*q);atomicAdd(&image[m].z,e.col.z*q);atomicAdd(&image[m].w,q);
#endif
  }
 }
}
