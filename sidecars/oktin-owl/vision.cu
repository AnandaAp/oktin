#include <type_traits>
// Qwen3-VL-8B single-frame vision tower, SM86. All matrices row major.
// Packed rows follow spatial_merge_size=2, with padding only at the end.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
using B = __nv_bfloat16;
using namespace nvcuda;
namespace {
constexpr int D=1152, H=16, F=4304, P=1536, W=80, L=4096;
constexpr int T=256;

__device__ float reduce(float v, bool mx=false) {
    __shared__ float sm[8];
    int i=threadIdx.x, lane=i%32;
    for(int j=16;j;j>>=1){
        float r=__shfl_xor_sync(0xffffffff,v,j);
        v=mx?fmaxf(v,r):v+r;
    }
    __syncthreads();
    if(lane==0) sm[i/32]=v;
    __syncthreads();
    float result=sm[0];
    for(int j=1;j<8;++j) result=mx?fmaxf(result,sm[j]):result+sm[j];
    return result;
}

// One warp computes 32x32, accumulating BF16 products in FP32.
template<class Layout>
__global__ void mm(const B *a,const B *b,B *y,int m,int n,int k,
                   const B *bias,int activation,const B *skip) {
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    int r=blockIdx.y*64+32*(warp/2), c=blockIdx.x*64+32*(warp%2);
    if(r>=m||c>=n)return;
    constexpr bool tr=std::is_same<Layout,wmma::col_major>::value;
    __shared__ float store[4][256];
    wmma::fragment<wmma::accumulator,16,16,16,float> z[2][2];
    #pragma unroll
    for(int i=0;i<2;++i)for(int j=0;j<2;++j)wmma::fill_fragment(z[i][j],0.f);
    for(int p=0;p<k;p+=16){
        wmma::fragment<wmma::matrix_a,16,16,16,B,wmma::row_major> x[2];
        wmma::fragment<wmma::matrix_b,16,16,16,B,Layout> w[2];
        #pragma unroll
        for(int i=0;i<2;++i){
            int row=min(r+16*i,m-16),col=min(c+16*i,n-16);
            wmma::load_matrix_sync(x[i],a+row*k+p,k);
            wmma::load_matrix_sync(w[i],b+(tr?col*k+p:p*n+col),tr?k:n);
        }
        #pragma unroll
        for(int i=0;i<2;++i)for(int j=0;j<2;++j)wmma::mma_sync(z[i][j],x[i],w[j],z[i][j]);
    }
    for(int i=0;i<2;++i) for(int j=0;j<2;++j) {
        if(r+i*16>=m||c+j*16>=n)continue;
        wmma::store_matrix_sync(store[warp],z[i][j],16,wmma::mem_row_major);
        __syncwarp();
        for(int t=lane;t<256;t+=32){
            int col=c+j*16+t%16, off=(r+i*16+t/16)*n+col;
            float v=store[warp][t]+(bias?float(bias[col]):0.f);
            if(activation==1)v*=0.5f*(1.f+tanhf(0.79788456f*(v+0.044715f*v*v*v)));
            if(activation==2)v*=0.5f*(1.f+erff(0.70710678f*v));
            if(skip)v+=float(skip[off]);
            y[off]=B(v);
        }
        __syncwarp();
    }
}

void linear(const B*x,const B*w,B*y,int m,int n,int k,const B*b=nullptr,int act=0,const B*skip=nullptr){
    mm<wmma::col_major><<<dim3((n+63)/64,(m+63)/64),128>>>(x,w,y,m,n,k,b,act,skip);
}

__global__ void normalize(const B*x,B*y,const B*w,const B*b,int d){
    int row=blockIdx.x*d;
    float sum=0;
    for(int i=threadIdx.x;i<d;i+=T)sum+=float(x[row+i]);
    float mean=reduce(sum)/d;
    sum=0;
    for(int i=threadIdx.x;i<d;i+=T){float v=float(x[row+i])-mean;sum+=v*v;}
    float scale=rsqrtf(reduce(sum)/d+1.e-6f);
    for(int i=threadIdx.x;i<d;i+=T)y[row+i]=B((float(x[row+i])-mean)*scale*float(w[i])+float(b[i]));
}

__global__ void pixels(const unsigned char*src,B*y,int count){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<count)y[i]=B(float(src[i])*(2.f/255.f)-1.f);
}

__device__ int2 location(int i,int w){
    return make_int2(2*((i/4)%w)+i%2,2*((i/4)/w)+(i/2)%2);
}
__global__ void position(B*x,const B*table,int h,int w){
    int i=blockIdx.x;
    int2 loc=location(i,w);
    float px=loc.x*47.f/(2*w-1),py=loc.y*47.f/(2*h-1);
    int l=int(px),t=int(py),r=min(l+1,47),b=min(t+1,47);
    px-=l; py-=t;
    for(int j=threadIdx.x;j<D;j+=T){
        float top=(1-px)*float(table[(t*48+l)*D+j])+px*float(table[(t*48+r)*D+j]);
        float bot=(1-px)*float(table[(b*48+l)*D+j])+px*float(table[(b*48+r)*D+j]);
        x[i*D+j]=B(float(x[i*D+j])+(1-py)*top+py*bot);
    }
}
__global__ void split(const B*x,B*packed,int n,int width){
    int i=blockIdx.x,h=blockIdx.y;
    int idx=threadIdx.x, d=idx%40, plane=idx/40;
    const B* src=x+i*3*D+plane*D+h*72;
    B* dst=packed+((plane*H+h)*n+i)*W;
    if(d>=36){dst[d+36]=B(0.f);dst[d+40]=B(0.f);return;}
    float a=src[d],b=src[d+36];
    if(plane!=2){
        int2 xy=location(i,width);
        float angle=(d<18?xy.y:xy.x)*powf(10000.f,-float(d%18)/18.f);
        float s,c; __sincosf(angle,&s,&c);
        dst[d]=B(a*c-b*s);dst[d+36]=B(b*c+a*s);
    }else{dst[d]=B(a);dst[d+36]=B(b);}
}

__global__ void softmax(B*s,int n,int actual){
    s+=blockIdx.x*n;
    float mx=-INFINITY;
    for(int i=threadIdx.x;i<actual;i+=T)mx=fmaxf(mx,float(s[i]));
    mx=reduce(mx,true);
    float sum=0;
    for(int i=threadIdx.x;i<actual;i+=T)sum+=__expf((float(s[i])-mx)*0.1178511302f);
    float inv=1.f/reduce(sum);
    for(int i=threadIdx.x;i<n;i+=T)s[i]=B(i<actual?__expf((float(s[i])-mx)*0.1178511302f)*inv:0.f);
}

__global__ void combine(const B*src,B*dst,int h){
    int i=blockIdx.x;
    if(threadIdx.x<72)dst[i*D+h*72+threadIdx.x]=src[i*W+threadIdx.x];
}
__global__ void expand(const B*x,float*y,int count){
    int i=blockIdx.x*T+threadIdx.x;
    if(i<count)y[i]=float(x[i]);
}
} // namespace

// Host metadata and DeviceBuf storage are owned by the Rust caller for the
// lifetime of the call. Only one request runs at a time.
extern "C" int owl_vision(const B* const* weights, const unsigned char* input,
                          int gh,int gw,B* scratch,float* planes){
    int actual=4*gh*gw, n=(actual+63)/64*64;
    B* x=scratch;
    B* t=x+n*D;
    B* u=t+n*D;
    B* packed=u+n*F;
    B* scores=packed+3*H*n*W;
    B* context=scores+n*n;
    cudaError_t err=cudaMemset(u,0,n*P*sizeof(B));
    if(err!=cudaSuccess)return int(err);
    pixels<<<(actual*P+T-1)/T,T>>>(input,u,actual*P);
    linear(u,weights[0],x,n,D,P,weights[1]);
    position<<<actual,T>>>(x,weights[2],gh,gw);
    auto merge=[&](int plane){
        const B* const* w=weights+3+27*12+plane*6;
        int d=plane?4*D:D;
        normalize<<<n*D/d,T>>>(x,t,w[0],w[1],d);
        linear(t,w[2],u,n/4,4*D,4*D,w[3],2);
        linear(u,w[4],t,n/4,L,4*D,w[5]);
        int size=gh*gw*L;
        expand<<<(size+T-1)/T,T>>>(t,planes+plane*size,size);
    };
    for(int layer=0;layer<27;++layer){
        const B* const* w=weights+3+12*layer;
        normalize<<<n,T>>>(x,t,w[0],w[1],D);
        linear(t,w[2],u,n,3*D,D,w[3]);
        split<<<dim3(n,H),120>>>(u,packed,n,gw);
        for(int h=0;h<H;++h){
            B* q=packed+h*n*W;
            linear(q,q+H*n*W,scores,n,n,W);
            softmax<<<n,T>>>(scores,n,actual);
            mm<wmma::row_major><<<dim3((W+63)/64,n/64),128>>>(
                scores,q+2*H*n*W,context,n,W,n,nullptr,0,nullptr);
            combine<<<n,96>>>(context,t,h);
        }
        linear(t,w[4],x,n,D,D,w[5],0,x);
        normalize<<<n,T>>>(x,t,w[6],w[7],D);
        linear(t,w[8],u,n,F,D,w[9],1);
        linear(u,w[10],x,n,D,F,w[11],0,x);
        if(layer==8||layer==16||layer==24)merge(layer/8);
        err=cudaGetLastError();
        if(err!=cudaSuccess)return int(err);
    }
    merge(0);
    return int(cudaDeviceSynchronize());
}
