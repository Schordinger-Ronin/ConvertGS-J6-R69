// Co-support neighborhoods for normalized, sort-free WSR.
// Keep the strongest *other* contributor at each sampled pixel.
// A row of picks stores one (strongest overlap, partner) per training view, at most 32.
// No ground-truth images, output-camera poses or depth sorting are inputs.
#include "projection.cuh"
using Pair18=unsigned long long;
__device__ __forceinline__ Pair18 code18(float x,int id) {
    return (Pair18(__float_as_uint(x))<<32)|unsigned(id+1);
}
__device__ __forceinline__ float power18(Pair18 x){return __uint_as_float(unsigned(x>>32));}
__device__ __forceinline__ int index18(Pair18 x){return int(unsigned(x))-1;}
__device__ __forceinline__ void top18(Pair18* winners,Pair18 key){
    Pair18 prev=atomicMax(winners,key);
    // Each (splat,pixel) is encountered exactly once. Every value except the
    // ultimate maximum loses precisely once, including displaced maxima.
    if(prev)atomicMax(winners+1,prev<key?prev:key);
}
template<bool gather>
__global__ void observe18(Cam c,Params prm,Buffer42 b,float* den,Pair18* win,Pair18* record,
                          int stride,int ox,int oy,int col){
 if(b.count[1])return;
 int t=idx1(),lane=t&31;
 for(int job=t/32;job<b.count[0];job+=gridDim.x*blockDim.x/32){
    int2 j=b.jobs[job];int i=j.x;const Item e=b.items[i];
    int end=min(e.len,j.y+pixelsPerJob);Pair18 local=0;
    for(int k=j.y+lane;k<end;k+=32){
        int y=k/e.width,x=e.left+k-y*e.width;y+=e.top;
        float alpha=qpixel(e.p,x*stride+ox-e.p.x,y*stride+oy-e.p.y);
        if(alpha<1.f/255.f)continue;
        float q=alpha*e.vi;
        int offset=y*c.w+x;
        if constexpr(!gather){
            atomicAdd(den+offset,q);
            top18(win+offset*2,code18(q,i));
        }else{
            Pair18 peer=win[offset*2];if(index18(peer)==i)peer=win[offset*2+1];
            if(!peer)continue;
            float inv=1.f/(prm.wb+den[offset]);
            float val=(q*inv)*(power18(peer)*inv);
            if(val>1.e-12f){
                Pair18 p=code18(val,index18(peer));if(p>local)local=p;
            }
        }
    }
    if constexpr(gather){
        #pragma unroll
        for(int s=16;s>0;s/=2){
            auto other=__shfl_xor_sync(0xffffffff,local,s);
            local=local>other?local:other;
        }
        if(lane==0 && local)atomicMax(record+i*32+col,local);
    }
 }
}
// Sum peaks belonging to the same partner, unique top-eight. Fill unobserved
// rows with unused spatial neighbors, retaining negative log priors for them.
__global__ void reduce18(int n,const Pair18* records,const int* base,const float* bias,
                   int* out,float* prior,float* mass) {
 int t=idx1(),i=t/32,lane=t&31;if(i>=n)return;
 Pair18 p=records[i*32+lane];
 int j=index18(p);float w=power18(p),total=w;
 unsigned mask=__match_any_sync(0xffffffff,j);
 float s=0.f;
 unsigned tmp=mask;
 while(tmp){
   int pos=__ffs(tmp)-1;
   s+=__shfl_sync(mask,w,pos);
   tmp&=(tmp-1);
 }
 if(j<0||lane!=__ffs(mask)-1)s=0.f;
 Pair18 cand=s>0.f?code18(s,j):0;
 #pragma unroll
 for(int z=16;z>0;z/=2)total+=__shfl_xor_sync(0xffffffff,total,z);
 float peak=0.f,top=0.f;
 unsigned unused=255;
 int id=lane<8?base[i*8+lane]:-1;
 float sp=lane<8?bias[i*8+lane]:0.f;
 #pragma unroll
 for(int h=0;h<8;h++){
     Pair18 best=cand;
     #pragma unroll
     for(int z=16;z>0;z/=2){
         Pair18 q=__shfl_xor_sync(0xffffffff,best,z);best=q>best?q:best;
     }
     int from=__ffs(unused)-1;
     int aux=__shfl_sync(0xffffffff,id,from);
     float bal=__shfl_sync(0xffffffff,sp,from);
     int who=best?index18(best):aux;
     float mag=power18(best);
     if(h==0)peak=mag;
     float b=best?fmaxf(-5.f,logf(mag/fmaxf(1.e-15f,peak))):(peak>0?-5.7f+.12f*bal:bal);
     if(lane==h){
         out[8*i+h]=who;prior[8*i+h]=b;mass[8*i+h]=mag;
     }
     unused&=~__ballot_sync(0xffffffff,id==who);
     if(cand==best)cand=0;
     top+=mag;
 }
}
extern "C" int visit18(cudaStream_t st,int n,Cam full,Params p,Buffer42 b,float* den,Pair18* win,Pair18* dest,
                         int cap,int stride,int ox,int oy,int col){
 if(unsigned(col)>=32u)return 1;
 Cam c=full;c.w=packN<1>(full.w,stride,ox);c.h=packN<1>(full.h,stride,oy);
 int num=c.w*c.h;
 cudaMemsetAsync((void*)b.count,0,sizeof(int),st);
 cudaMemsetAsync(den,0,num*sizeof(float),st);
 cudaMemsetAsync(win,0,num*2*sizeof(Pair18),st);
 scatterCone<16><<<(n+255)/256,256,0,st>>>(n,full,p,b.geo,b.sh,(Item*)b.items,(int2*)b.jobs,(int*)b.count,cap,stride,ox,oy,nullptr,nullptr);
 observe18<false><<<8192,128,0,st>>>(c,p,b,den,win,dest,stride,ox,oy,col);
 observe18<true><<<8192,128,0,st>>>(c,p,b,den,win,dest,stride,ox,oy,col);
 return int(cudaGetLastError());
}
extern "C" int reduceGraph18(cudaStream_t st,int n,const Pair18* hits,const int* base,const float* bias,int* out,float* prior,float* mass){
 reduce18<<<(n+3)/4,128,0,st>>>(n,hits,base,bias,out,prior,mass);
 return int(cudaGetLastError());
}
