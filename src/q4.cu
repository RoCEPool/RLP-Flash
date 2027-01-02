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
// Linear attention on the GPU. Layouts follow Next.recur in next.py.
__device__ float sigm(float x){x=fminf(fmaxf(x,-80.f),80.f);return 1.f/(1.f+expf(-x));}
// y = W @ x for a small FP32 matrix of 64 rows. One thread per row, one token per blockIdx.y.
extern "C" __global__ void small(const float* w,const float* x,float* y,int cols){
    int r=threadIdx.x,t=blockIdx.y;
    float s=0;
    for(int j=0;j<cols;j++)s+=w[r*cols+j]*x[t*cols+j];
    y[t*64+r]=s;
}
// Depthwise causal convolution of width 4 over the q, k and v channels of token t, then SiLU.
// c keeps the last four inputs of each of the 8192 channels.
extern "C" __global__ void conv(const float* qkvz,float* c,const float* w,float* out,int t){
    int ch=blockIdx.x*128+threadIdx.x;
    const float* in=qkvz+t*12288;
    float x;
    if(ch<2048)x=in[(ch/128)*768+ch%128];
    else if(ch<4096)x=in[((ch-2048)/128)*768+128+(ch-2048)%128];
    else x=in[((ch-4096)/256)*768+256+(ch-4096)%256];
    float* p=c+ch*4;
    float a=p[1],b=p[2],d=p[3];
    p[0]=a;p[1]=b;p[2]=d;p[3]=x;
    float s=a*w[ch*4]+b*w[ch*4+1]+d*w[ch*4+2]+x*w[ch*4+3];
    out[ch]=s*sigm(s);
}
// One head per block, one state column per thread. S[h][i][j] is decayed, updated with the delta rule and read out.
extern "C" __global__ void state(const float* co,const float* ba,const float* qkvz,float* S,const float* A,const float* dt,const float* nw,float* y,int t){
    __shared__ float sh[128];
    int h=blockIdx.x,j=threadIdx.x,g=h/2;
    const float* qc=co+g*128;
    const float* kc=co+2048+g*128;
    ba+=t*64;
    float nq=1e-6f,nk=1e-6f;
    for(int i=0;i<128;i++){nq+=qc[i]*qc[i];nk+=kc[i]*kc[i];}
    nq=rsqrtf(nq);nk=rsqrtf(nk);
    float step=ba[g*4+2+h%2]+dt[h];
    float decay=expf(-expf(A[h])*(step>20.f?step:log1pf(expf(step))));
    float* s=S+h*16384+j;
    float sk=0;
    for(int i=0;i<128;i++)sk+=s[i*128]*kc[i];
    float delta=(co[4096+h*128+j]-decay*nk*sk)*sigm(ba[g*4+h%2]);
    float acc=0;
    for(int i=0;i<128;i++){
        float v=decay*s[i*128]+kc[i]*nk*delta;
        s[i*128]=v;
        acc+=v*qc[i];
    }
    acc*=nq*0.08838834764831845f;
    sh[j]=acc*acc;
    __syncthreads();
    float m=0;
    for(int i=0;i<128;i++)m+=sh[i];
    float z=qkvz[t*12288+g*768+512+(h%2)*128+j];
    y[t*4096+h*128+j]=acc*rsqrtf(m/128.f+1e-6f)*nw[j]*z*sigm(z);
}
