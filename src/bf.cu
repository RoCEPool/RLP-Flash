// Native BF16 weights interpreted as FP32 with zero low bits on SM75.
typedef unsigned short bf;
__device__ float dot(const bf* a,const float* x,int n){
    float s=0;
    for(int j=threadIdx.x%32;j<n;j+=32)s+=__uint_as_float((unsigned)a[j]<<16)*x[j];
    for(int d=16;d;d/=2)s+=__shfl_down_sync(0xffffffff,s,d);
    return s;
}
extern "C" __global__ void multiply(const bf* w,const float* x,float* y,int cols,int rows){
    int i=blockIdx.x*4+threadIdx.x/32;
    if(i>=rows)return;
    float s=dot(w+i*cols,x,cols);
    if(threadIdx.x%32==0)y[i]=s;
}
extern "C" __global__ void experts(const bf* pool,const int* ids,const float* x,float* y,int down){
    int i=blockIdx.x*4+threadIdx.x/32,t=blockIdx.y;
    const bf* a=pool+((long long)ids[t]*3145728);
    if(down){
        float s=dot(a+i*512,x+t*512,512);
        if(threadIdx.x%32==0)y[t*2048+i]=s;
    }else{
        float g=dot(a+1048576+i*2048,x,2048);
        float u=dot(a+2097152+i*2048,x,2048);
        if(threadIdx.x%32==0)y[t*512+i]=u*g/(1.f+expf(-g));
    }
}
