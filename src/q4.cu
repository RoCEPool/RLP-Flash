// 64 values in one warp. Signed integer codes -8..7, FP16 scale.
// Use the sign of the maximum-magnitude element to exploit the asymmetric range.
typedef unsigned short word;
typedef unsigned char byte;
__device__ float bf(word a){return __uint_as_float((unsigned)a<<16);}
__device__ int quant(float x,float s){
    return max(-8,min(7,__float2int_rn(x/s)));
}
__device__ float sum32(float a){
    for(int d=16;d;d/=2)a+=__shfl_xor_sync(0xffffffff,a,d);
    return a;
}
extern "C" __global__ void pack4(const word* src,byte* dst){
    int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    float x=bf(src[64*row+lane]),y=bf(src[64*row+lane+32]);
    float v=fabsf(x)>fabsf(y)?x:y;
    for(int d=16;d;d/=2){
        float b=__shfl_xor_sync(0xffffffff,v,d);
        if(fabsf(b)>fabsf(v))v=b;
    }
    v=__shfl_sync(0xffffffff,v,0);
    float s=v==0?1.0f:v*(-0.125f);
    #pragma unroll
    for(int j=0;j<3;j++){
        int a=quant(x,s),b=quant(y,s);
        float den=sum32(float(a*a+b*b));
        float num=sum32(x*a+y*b);
        if(den)s=num/den;
    }
    word h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(s));
    if(!lane)((word*)dst)[row]=h;
    dst[98304+32*row+lane]=(quant(x,s)+8)|((quant(y,s)+8)<<4);
}
__device__ float dot4(const byte* a,int base,int first,const float* x,int n){
    float s=0;
    int lane=threadIdx.x%32;
    for(int j=0;j<n;j+=64){
        int g=(first+j)/64;
        float scale;
        word h=((const word*)a)[g];
        asm("cvt.f32.f16 %0, %1;" : "=f"(scale) : "h"(h));
        int z=a[base+g*32+lane];
        s+=scale*(((z&15)-8)*x[j+lane]+((z>>4)-8)*x[j+lane+32]);
    }
    for(int d=16;d;d/=2)s+=__shfl_down_sync(0xffffffff,s,d);
    return s;
}
extern "C" __global__ void experts(const byte* pool,const int* ids,const float* x,float* y,int down){
    int i=blockIdx.x*4+threadIdx.x/32,t=blockIdx.y;
    const byte* a=pool+(long long)ids[t]*1671168;
    if(down){
        float s=dot4(a,98304,i*512,x+t*512,512);
        if(threadIdx.x%32==0)y[t*2048+i]=s;
    }else{
        // Ten experts share one token. Tokens of a batch are 2048 floats apart.
        const float* v=x+(t/10)*2048;
        float g=dot4(a,98304,1048576+i*2048,v,2048);
        float u=dot4(a,98304,2097152+i*2048,v,2048);
        if(threadIdx.x%32==0)y[t*512+i]=u*g/(1.f+expf(-g));
    }
}
// Shared projection matrices. groups scales of FP16, then the codes. One row of y per warp, one token per blockIdx.y.
__device__ float dot8(const byte* a,int base,int first,const float* x,int n){
    float s=0;
    int lane=threadIdx.x%32;
    const signed char* q=(const signed char*)a+base+first;
    for(int j=0;j<n;j+=64){
        float scale;
        word h=((const word*)a)[(first+j)/64];
        asm("cvt.f32.f16 %0, %1;" : "=f"(scale) : "h"(h));
        s+=scale*(q[j+lane]*x[j+lane]+q[j+lane+32]*x[j+lane+32]);
    }
    for(int d=16;d;d/=2)s+=__shfl_down_sync(0xffffffff,s,d);
    return s;
}
extern "C" __global__ void dense4(const byte* w,const float* x,float* y,int cols,int rows,int groups){
    int i=blockIdx.x*4+threadIdx.x/32,t=blockIdx.y;
    float s=dot4(w,2*groups,i*cols,x+t*cols,cols);
    if(threadIdx.x%32==0)y[t*rows+i]=s;
}
extern "C" __global__ void dense8(const byte* w,const float* x,float* y,int cols,int rows,int groups){
    int i=blockIdx.x*4+threadIdx.x/32,t=blockIdx.y;
    float s=dot8(w,2*groups,i*cols,x+t*cols,cols);
    if(threadIdx.x%32==0)y[t*rows+i]=s;
}
