package autograd

import (
	"unsafe"

	"github.com/yh2237/gograd/cuda"
)

const extraSource = `
struct CT2Spec { int inC,h,w,outC,kh,kw,outH,outW,inPerGroup,outPerGroup,groups,sy,sx,py,px,dy,dx; };
extern "C" __global__ void ct2d_col2im(const float* cols,float* out,CT2Spec s,int batch,int group,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int spatialIn=s.h*s.w;int p=i%spatialIn,d=i/spatialIn;int taps=s.kh*s.kw;
 int oc=d/taps,tap=d%taps;int ky=tap/s.kw,kx=tap%s.kw;int ih=p/s.w,iw=p%s.w;
 long long oh=(long long)ih*s.sy-s.py+(long long)ky*s.dy;
 long long ow=(long long)iw*s.sx-s.px+(long long)kx*s.dx;
 if(oh<0||oh>=s.outH||ow<0||ow>=s.outW)return;
 int ch=group*s.outPerGroup+oc;
 int off=((batch*s.outC+ch)*s.outH+(int)oh)*s.outW+(int)ow;
 atomicAdd(out+off,cols[i]);
}
extern "C" __global__ void ct2d_im2col(const float* g,float* cols,CT2Spec s,int batch,int group,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int spatialIn=s.h*s.w;int p=i%spatialIn,d=i/spatialIn;int taps=s.kh*s.kw;
 int oc=d/taps,tap=d%taps;int ky=tap/s.kw,kx=tap%s.kw;int ih=p/s.w,iw=p%s.w;
 long long oh=(long long)ih*s.sy-s.py+(long long)ky*s.dy;
 long long ow=(long long)iw*s.sx-s.px+(long long)kx*s.dx;
 float v=0.0f;
 if(oh>=0&&oh<s.outH&&ow>=0&&ow<s.outW){
  int ch=group*s.outPerGroup+oc;
  v=g[((batch*s.outC+ch)*s.outH+(int)oh)*s.outW+(int)ow];
 }
 cols[i]=v;
}
extern "C" __global__ void ct2d_add_bias(float* out,const float* b,int n,int outC,int spatial){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int ch=(i/spatial)%outC;
 out[i]+=b[ch];
}
extern "C" __global__ void ct2d_bias_grad(const float* g,float* db,int batch,int outC,int spatial){
 int ch=blockIdx.x;if(ch>=outC)return;
 __shared__ float sums[256];
 float sum=0.0f;int total=batch*spatial;
 for(int k=threadIdx.x;k<total;k+=blockDim.x){
  int n=k/spatial;int p=k-n*spatial;
  sum+=g[(n*outC+ch)*spatial+p];
 }
 sums[threadIdx.x]=sum;__syncthreads();
 for(int step=128;step>0;step>>=1){if(threadIdx.x<step)sums[threadIdx.x]+=sums[threadIdx.x+step];__syncthreads();}
 if(threadIdx.x==0)db[ch]+=sums[0];
}
extern "C" __global__ void rmsprop_step(float* p,const float* g,float* sq,float* ga,float* buf,int n,float lr,float alpha,float eps,float decay,float momentum,int centered,int maximize){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float grad=maximize?-g[i]:g[i];
 grad+=decay*p[i];
 float sj=alpha*sq[i]+(1.0f-alpha)*grad*grad;
 sq[i]=sj;
 float avg;
 if(centered){
  float gj=alpha*ga[i]+(1.0f-alpha)*grad;
  ga[i]=gj;
  float diff=sj-gj*gj;
  if(diff<0.0f)diff=0.0f;
  avg=sqrtf(diff)+eps;
 }else{
  avg=sqrtf(sj)+eps;
 }
 if(momentum>0.0f){
  float bj=momentum*buf[i]+grad/avg;
  buf[i]=bj;
  p[i]-=lr*bj;
 }else{
  p[i]-=lr*grad/avg;
 }
}
extern "C" __global__ void cumsum_f(const float* x,float* y,int outer,int dim,int inner){
 int line=blockIdx.x*blockDim.x+threadIdx.x;if(line>=outer*inner)return;
 int o=line/inner,in=line%inner;int base=o*dim*inner+in;
 float sum=0.0f;
 for(int k=0;k<dim;k++){sum+=x[base+k*inner];y[base+k*inner]=sum;}
}
extern "C" __global__ void cumsum_b(const float* g,float* dx,int outer,int dim,int inner){
 int line=blockIdx.x*blockDim.x+threadIdx.x;if(line>=outer*inner)return;
 int o=line/inner,in=line%inner;int base=o*dim*inner+in;
 float rev=0.0f;
 for(int k=dim-1;k>=0;k--){rev+=g[base+k*inner];dx[base+k*inner]+=rev;}
}
struct SctSpec { int axis,rank; int ishape[16]; int dstride[16]; };
__device__ int sct_dst(int p,const int* idx,SctSpec s){
 int rem=p,dst=0;
 for(int d=s.rank-1;d>=0;--d){
  int dim=s.ishape[d];
  int coord=rem%dim;rem/=dim;
  if(d==s.axis)coord=idx[p];
  dst+=coord*s.dstride[d];
 }
 return dst;
}
extern "C" __global__ void scatter_mark(const int* idx,int* winner,SctSpec s,int pcount){
 int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=pcount)return;
 atomicMax(winner+sct_dst(p,idx,s),p);
}
extern "C" __global__ void scatter_pick(const float* a,const float* src,const int* winner,float* out,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int p=winner[i];out[i]=p>=0?src[p]:a[i];
}
extern "C" __global__ void scatter_bwd_a(const float* g,const int* winner,float* da,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 if(winner[i]<0)da[i]+=g[i];
}
extern "C" __global__ void scatter_bwd_src(const float* g,const int* winner,float* ds,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int p=winner[i];if(p>=0)ds[p]+=g[i];
}
extern "C" __global__ void scatter_add_copy(const float* a,float* out,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 out[i]=a[i];
}
extern "C" __global__ void scatter_add_at(const float* src,const int* idx,float* out,SctSpec s,int pcount){
 int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=pcount)return;
 atomicAdd(out+sct_dst(p,idx,s),src[p]);
}
extern "C" __global__ void scatter_add_b(const float* g,float* da,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 da[i]+=g[i];
}
extern "C" __global__ void scatter_add_b_src(const float* g,const int* idx,float* ds,SctSpec s,int pcount){
 int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=pcount)return;
 ds[p]+=g[sct_dst(p,idx,s)];
}
__device__ void amp2_bin_dev(int pos,int input,int output,int* start,int* end){
 *start=(int)((long long)pos*input/output);
 *end=(int)(((long long)(pos+1)*input+output-1)/output);
}
extern "C" __global__ void amp2d_f(const float* x,float* y,int* indices,int planes,int h,int w,int outH,int outW){
 int i=blockIdx.x*blockDim.x+threadIdx.x;int total=planes*outH*outW;if(i>=total)return;
 int ox=i%outW;int tmp=i/outW;int oy=tmp%outH;int plane=tmp/outH;
 int hs,he,ws,we;amp2_bin_dev(oy,h,outH,&hs,&he);amp2_bin_dev(ox,w,outW,&ws,&we);
 float value=-__int_as_float(0x7f800000);int index=-1;int base=plane*h*w;
 for(int yy=hs;yy<he;yy++){
  int rowBase=base+yy*w;
  for(int xx=ws;xx<we;xx++){
   int p=rowBase+xx;float v=x[p];
   if(index<0||v>value||v!=v){value=v;index=p;}
  }
 }
 y[i]=value;if(indices)indices[i]=index;
}
extern "C" __global__ void amp2d_b(const float* g,const int* indices,float* dx,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int p=indices[i];if(p>=0)atomicAdd(dx+p,g[i]);
}
extern "C" __global__ void clip_grad_value(float* g,int n,float clip){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float v=g[i];if(v>clip)g[i]=clip;else if(v<-clip)g[i]=-clip;
}
`

var extraGraphCache cuda.KernelCache

var extraKernelNames = []string{
	"ct2d_col2im", "ct2d_im2col", "ct2d_add_bias", "ct2d_bias_grad",
	"rmsprop_step", "cumsum_f", "cumsum_b",
	"scatter_mark", "scatter_pick", "scatter_bwd_a", "scatter_bwd_src",
	"scatter_add_copy", "scatter_add_at", "scatter_add_b", "scatter_add_b_src",
	"amp2d_f", "amp2d_b", "clip_grad_value",
}

func extraKernel(name string) *cuda.Kernel {
	functions, err := extraGraphCache.Get(extraSource, extraKernelNames...)
	if err != nil {
		panic(err)
	}
	return functions[name]
}

func extraLaunch(name string, n int, args ...unsafe.Pointer) {
	if n <= 0 {
		return
	}
	timedGPU(name, func() error {
		return extraKernel(name).Launch([3]int{(n + 255) / 256, 1, 1}, [3]int{256, 1, 1}, 0, nil, args)
	})
}

func extraLaunchGrid(name string, grid, block [3]int, args ...unsafe.Pointer) {
	timedGPU(name, func() error {
		return extraKernel(name).Launch(grid, block, 0, nil, args)
	})
}
