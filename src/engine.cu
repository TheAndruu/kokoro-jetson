// Kokoro-82M inference in plain CUDA. Tensors are [channels][time], row stride ld.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <chrono>
#define CK(x) do{cudaError_t e_=(x);if(e_)throw std::runtime_error(std::string(#x)+": "+cudaGetErrorString(e_));}while(0)

// ---------- kernels ----------
// Y[co][t] = bias + sum W[j][ci][co] * X[ci][t*stride + j*dil - pad]
__global__ __launch_bounds__(128) void kconv(const float*__restrict__ W,int ldw,const float*bias,const float*__restrict__ X,int Ci,int Ti,int ldx,
    float*__restrict__ Y,int Co,int To,int ldy,int k,int stride,int dil,int pad,size_t gw,size_t gx,size_t gy,int add){
  __shared__ float4 w[32][8]; __shared__ float4 xs[32][16]; float*xf=(float*)xs;
  W+=blockIdx.z*gw; X+=blockIdx.z*gx; Y+=blockIdx.z*gy;
  const int id=threadIdx.x, co0=blockIdx.x*32, t0=blockIdx.y*64, a=id&7, b=id>>3;
  float4 acc[4]; for(int i=0;i<4;i++)acc[i]=make_float4(0,0,0,0);
  for(int j=0;j<k;j++){
    const int sh=j*dil-pad;
    for(int c0=0;c0<Ci;c0+=32){
      const int nc=min(32,Ci-c0);
      for(int i=id;i<nc*8;i+=128){int r=i>>3,q=i&7; w[r][q]=*(const float4*)(W+((size_t)j*Ci+c0+r)*ldw+co0+q*4);}
      for(int i=id;i<nc*64;i+=128){int r=i>>6,t=(t0+(i&63))*stride+sh; xf[i]=(t>=0&&t<Ti)?X[(size_t)(c0+r)*ldx+t]:0.f;}
      __syncthreads();
      for(int r=0;r<nc;r++){
        const float4 u=w[r][a], v=xs[r][b];
        acc[0].x+=u.x*v.x;acc[0].y+=u.x*v.y;acc[0].z+=u.x*v.z;acc[0].w+=u.x*v.w;
        acc[1].x+=u.y*v.x;acc[1].y+=u.y*v.y;acc[1].z+=u.y*v.z;acc[1].w+=u.y*v.w;
        acc[2].x+=u.z*v.x;acc[2].y+=u.z*v.y;acc[2].z+=u.z*v.z;acc[2].w+=u.z*v.w;
        acc[3].x+=u.w*v.x;acc[3].y+=u.w*v.y;acc[3].z+=u.w*v.z;acc[3].w+=u.w*v.w;
      }
      __syncthreads();
    }
  }
  for(int i=0;i<4;i++){int co=co0+a*4+i; if(co>=Co)break; float bb=bias?bias[co]:0.f; const float*p=&acc[i].x;
    for(int q=0;q<4;q++){int t=t0+b*4+q; if(t<To){float*y=Y+(size_t)co*ldy+t; *y=(add?*y:0.f)+p[q]+bb;}}}
}
// Adaptive instance norm + activation. act: 0 none, 1 leaky(p), 2 snake(alpha)
__global__ void kadain(const float*X,float*Y,int C,int T,int ld,const float*fw,const float*fb,const float*s,int act,float p,const float*alpha){
  __shared__ float r[4][512]; const int c=blockIdx.x,id=threadIdx.x; const float*x=X+(size_t)c*ld; float*y=Y+(size_t)c*ld;
  float a=0,g=0,b=0; for(int t=id;t<T;t+=512)a+=x[t];
  if(id<128){g=fw[c*128+id]*s[id];b=fw[(c+C)*128+id]*s[id];}
  r[0][id]=a;r[1][id]=g;r[2][id]=b;__syncthreads();
  for(int n=256;n;n>>=1){if(id<n)for(int i=0;i<3;i++)r[i][id]+=r[i][id+n];__syncthreads();}
  const float m=r[0][0]/T; g=1+r[1][0]+fb[c]; b=r[2][0]+fb[c+C]; a=0;
  for(int t=id;t<T;t+=512){float d=x[t]-m;a+=d*d;}
  __syncthreads(); r[3][id]=a;__syncthreads();
  for(int n=256;n;n>>=1){if(id<n)r[3][id]+=r[3][id+n];__syncthreads();}
  const float is=g*rsqrtf(r[3][0]/T+1e-5f), al=act==2?alpha[c]:1.f, ia=1.f/al;
  for(int t=id;t<T;t+=512){float v=(x[t]-m)*is+b; if(act==1)v=v<0?v*p:v; else if(act==2){float q=sinf(al*v);v+=ia*q*q;} y[t]=v;}
}
// Norm over channels at each time step
__global__ void klnorm(const float*X,float*Y,int C,int T,int ld,const float*g,const float*b,float one,float eps,float leak){
  int t=blockIdx.x*blockDim.x+threadIdx.x; if(t>=T)return; float m=0,v=0;
  for(int c=0;c<C;c++)m+=X[(size_t)c*ld+t]; m/=C;
  for(int c=0;c<C;c++){float d=X[(size_t)c*ld+t]-m;v+=d*d;} v=rsqrtf(v/C+eps);
  for(int c=0;c<C;c++){float y=(X[(size_t)c*ld+t]-m)*v*(one+g[c])+b[c]; Y[(size_t)c*ld+t]=y<0?y*leak:y;}
}
__global__ void ksoftmax(float*X,int T,int ld,size_t gs,float sc){
  int t=blockIdx.x*blockDim.x+threadIdx.x; if(t>=T)return; X+=blockIdx.y*gs; float m=-1e30f,s=0;
  for(int c=0;c<T;c++)m=fmaxf(m,X[(size_t)c*ld+t]*sc);
  for(int c=0;c<T;c++){float e=expf(X[(size_t)c*ld+t]*sc-m);s+=e;X[(size_t)c*ld+t]=e;} s=1/s;
  for(int c=0;c<T;c++)X[(size_t)c*ld+t]*=s;
}
__global__ void ktransp(const float*X,int C,int T,int ld,float*Y,int ldy,size_t gx,size_t gy){ // per group [C][T]->[T][C]
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=C*T)return; int c=i/T,t=i%T; Y[blockIdx.y*gy+(size_t)t*ldy+c]=X[blockIdx.y*gx+(size_t)c*ld+t];
}
__global__ void kfc(const float*W,const float*b,const float*s,float*o,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;float a=b[i];for(int j=0;j<128;j++)a+=W[i*128+j]*s[j];o[i]=a;}
// elementwise over rows: op 0 y=gelu_tanh(x) 1 y=leaky 2 y=(x+y)*p 3 y+=x 4 y=x*p
__global__ void kelem(const float*X,float*Y,int T,int ld,int op,float p){
  const float*x=X+(size_t)blockIdx.x*ld;float*y=Y+(size_t)blockIdx.x*ld;
  for(int t=blockIdx.y*blockDim.x*32+threadIdx.x,e=min(T,(int)((blockIdx.y+1)*blockDim.x*32));t<e;t+=blockDim.x){float v=x[t];
    switch(op){case 0:v=.5f*v*(1+tanhf(.7978845608f*(v+.044715f*v*v*v)));break;case 1:v=v<0?v*p:v;break;case 2:v=(v+y[t])*p;break;case 3:v+=y[t];break;case 4:v*=p;}
    y[t]=v;}
}
__global__ void kemb(const int*ids,const float*W,float*Y,int C,int T,int ld,int add){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=C*T)return;int c=i/T,t=i%T;float v=W[(size_t)(ids?ids[t]:t)*C+c];Y[(size_t)c*ld+t]=add?Y[(size_t)c*ld+t]+v:v;}
__global__ void kgather(const float*X,int ldx,const int*idx,float*Y,int C,int T,int ld){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=C*T)return;int c=i/T,t=i%T;Y[(size_t)c*ld+t]=X[(size_t)c*ldx+(idx?idx[t]:t/2)];}
__global__ void kfillrows(const float*s,float*Y,int C,int T,int ld){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=C*T)return;Y[(size_t)(i/T)*ld+i%T]=s[i/T];}
__global__ void kpool(const float*X,const float*W,const float*b,float*Y,int C,int T,int ldx,int ldy){ // depthwise transposed conv x2
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=C*T)return;int c=i/T,n=i%T;const float*x=X+(size_t)c*ldx,*w=W+c*3;float*y=Y+(size_t)c*ldy+2*n;
  y[0]=x[n]*w[1]+b[c]; y[1]=x[n]*w[2]+(n+1<T?x[n+1]*w[0]:0.f)+b[c];
}
__global__ void kshuffle(const float*X,int ldx,int u,float*Y,int C,int T,int ldy,int refl){ // [C*u][T/u]->[C][T], optional left reflect
  int i=blockIdx.x*blockDim.x+threadIdx.x;int N=T+refl;if(i>=C*N)return;int c=i/N,t=i%N,q=refl?(t?t-1:1):t;Y[(size_t)c*ldy+t]=X[(size_t)(c*u+q%u)*ldx+q/u];
}
// One block per direction; persistent over all steps. pre: [1024][T] = Wih*x+b, Whh: [256][1024]
__global__ __launch_bounds__(1024) void klstm(const float*p0,const float*p1,int ld,const float*w0,const float*w1,float*Y,int T,int ldy){
  __shared__ float h[256],s[1024]; const int id=threadIdx.x,d=blockIdx.x; const float*P=(d?p1:p0)+(size_t)id*ld,*W=(d?w1:w0)+id; Y+=(size_t)(d*256+(id&255))*ldy; float c=0;
  if(id<256)h[id]=0; __syncthreads();
  for(int n=0;n<T;n++){int t=d?T-1-n:n; float a=P[t]; for(int j=0;j<256;j++)a+=W[j*1024]*h[j]; s[id]=a; __syncthreads();
    if(id<256){float i=1/(1+expf(-s[id])),f=1/(1+expf(-s[id+256])),g=tanhf(s[id+512]),o=1/(1+expf(-s[id+768]));c=f*c+i*g;float v=o*tanhf(c);h[id]=v;Y[t]=v;} __syncthreads();}
}
__device__ unsigned pcg(unsigned v){v=v*747796405u+2891336453u;unsigned w=((v>>((v>>28)+4))^v)*277803737u;return(w>>22)^w;}
__device__ float gauss(unsigned i,unsigned h,unsigned seed){unsigned a=pcg(i+pcg(h+pcg(seed))),b=pcg(a);float u=(a+1.f)*2.3283064e-10f,v=b*2.3283064e-10f;return sqrtf(-2*logf(fminf(u,1.f)))*cospif(2*v);}
__global__ void ksource(const float*f0,const double*ph,int n,const float*w,float b,float*o,int N,unsigned seed,int noise){ // ph: [9][n] cumulative cycles
  int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=N)return; float f=f0[t/300]; bool uv=f>10; float a=b,na=uv?.003f:.1f/3;
  double x=(t+.5)/300-.5; x=x<0?0:x; int i=(int)x; if(i>n-1)i=n-1; int i1=i+1<n?i+1:n-1; double fr=x-i;
  for(int h=0;h<9;h++){double p=(ph[h*n+i]+(ph[h*n+i1]-ph[h*n+i])*fr)*300; p-=floor(p); float v=uv?.1f*sinpif(2*(float)p):0.f; if(noise)v+=na*gauss(t,h,seed); a+=w[h*32]*v;}
  o[t]=tanhf(a);
}
__global__ void kstft(const float*x,int N,float*Y,int F,int ld){
  int f=blockIdx.x*blockDim.x+threadIdx.x;if(f>=F)return; float v[20];
  for(int n=0;n<20;n++){int i=f*5+n-10;if(i<0)i=-i;if(i>=N)i=2*N-2-i;v[n]=x[i]*(.5f-.5f*cospif(n/10.f));}
  for(int k=0;k<11;k++){float re=0,im=0;for(int n=0;n<20;n++){float a=((k*n)%20)/10.f;re+=v[n]*cospif(a);im-=v[n]*sinpif(a);} if(k==0||k==10)im=0; Y[k*ld+f]=sqrtf(re*re+im*im);Y[(k+11)*ld+f]=atan2f(im,re);}
}
__global__ void kistft(const float*X,int F,int ld,float*o,int N){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N)return; int p=i+10; float a=0,ws=0;
  for(int f=max(0,(p-19+4)/5);f<=p/5&&f<F;f++){int n=p-5*f;if(n>19||n<0)continue;float w=.5f-.5f*cospif(n/10.f),y=0;
    for(int k=0;k<11;k++){float m=expf(X[k*ld+f]),q=sinf(X[(k+11)*ld+f]);float re=m*cosf(q),im=m*sinf(q),an=((k*n)%20)/10.f;
      y+=(k==0||k==10)?re*cospif(an):2*(re*cospif(an)-im*sinpif(an));}
    a+=w*y/20;ws+=w*w;}
  o[i]=a/ws;
}
// ---------- host ----------
struct Ten{float*p;int c,t,ld;size_t n()const{return(size_t)c*ld;}};
static int al(int t){return(t+63)/64*64;}
struct Engine{
  std::map<std::string,std::pair<size_t,size_t>> idx; float*W=nullptr; char*A=nullptr; size_t cap=0,top=0,peak=0,wbytes=0; const char*dump=getenv("KOKORO_DUMP"); bool prof=getenv("KOKORO_PROF");
  std::map<std::string,double> times; std::vector<float> out; std::vector<int> dur; float*S=nullptr;
  std::string err;
  float*w(const std::string&k){auto i=idx.find(k);if(i==idx.end())throw std::runtime_error("missing weight "+k);return W+i->second.first;}
  void load(const char*path){
    FILE*f=fopen(path,"rb");if(!f)throw std::runtime_error("cannot open weights"); unsigned h[2];
    if(fread(h,4,2,f)!=2||h[0]!=0x314B4F4B||h[1]<8||h[1]>(1<<24)){fclose(f);throw std::runtime_error("bad weights file");}
    std::string s(h[1]-8,0); if(fread(&s[0],1,s.size(),f)!=s.size()){fclose(f);throw std::runtime_error("short weights file");}
    char nm[256];size_t o,n,e=0;int used;for(const char*p=s.c_str();sscanf(p,"%255s %zu %zu%n",nm,&o,&n,&used)==3;p+=used){idx[nm]={o,n};e=std::max(e,o+(n+15)/16*16);}
    wbytes=e*4; CK(cudaDeviceSetLimit(cudaLimitMallocHeapSize,0)); CK(cudaMalloc(&W,wbytes)); CK(cudaMalloc(&S,1024)); const size_t B=4<<20; std::vector<char> b(B);
    for(size_t i=0;i<wbytes;i+=B){size_t m=std::min(B,wbytes-i);if(fread(b.data(),1,m,f)!=m){fclose(f);throw std::runtime_error("short weights file");}CK(cudaMemcpy((char*)W+i,b.data(),m,cudaMemcpyHostToDevice));}
    fclose(f);
  }
  void reserve(size_t b){if(b<=cap)return; if(A)CK(cudaFree(A)); A=nullptr;cap=0; CK(cudaMalloc(&A,b)); cap=b;}
  void*raw(size_t b){b=(b+255)/256*256; if(top+b>cap)throw std::runtime_error("scratch too small: need "+std::to_string(top+b)); void*p=A+top; top+=b; peak=std::max(peak,top); return p;}
  Ten ten(int c,int t){int l=al(t);return{(float*)raw((size_t)c*l*4),c,t,l};}
  std::chrono::steady_clock::time_point t0;
  void mark(const char*n){if(!prof)return;CK(cudaDeviceSynchronize());auto t=std::chrono::steady_clock::now();if(n)times[n]+=std::chrono::duration<double,std::milli>(t-t0).count();t0=t;}
  void dbg(const char*n,Ten x){if(!dump)return;std::vector<float>b(x.n());CK(cudaMemcpy(b.data(),x.p,b.size()*4,cudaMemcpyDeviceToHost));FILE*f=fopen((std::string(dump)+"/"+n+".f32").c_str(),"wb");if(!f)return;for(int c=0;c<x.c;c++)fwrite(&b[(size_t)c*x.ld],4,x.t,f);fclose(f);}
  static int bl(size_t n,int b=256){return(int)((n+b-1)/b);}
  void conv(const float*w,int ldw,const float*b,Ten x,Ten y,int k=1,int st=1,int dil=1,int pad=0,int add=0,int G=1,size_t gw=0,size_t gx=0,size_t gy=0){
    kconv<<<dim3((y.c+31)/32,(y.t+63)/64,G),128>>>(w,ldw,b,x.p,x.c,x.t,x.ld,y.p,y.c,y.t,y.ld,k,st,dil,pad,gw,gx,gy,add);}
  void cv(const std::string&n,Ten x,Ten y,int k=1,int st=1,int dil=1,int pad=0,int add=0,bool bias=true){auto i=idx.find(n+".weight");
    if(i==idx.end()||i->second.second!=(size_t)k*x.c*((y.c+31)/32*32))throw std::runtime_error("conv shape "+n); conv(w(n+".weight"),(y.c+31)/32*32,bias?w(n+".bias"):nullptr,x,y,k,st,dil,pad,add);}
  void adain(const std::string&n,Ten x,Ten y,const float*s,int act,float p,const float*a=nullptr){kadain<<<x.c,512>>>(x.p,y.p,x.c,x.t,x.ld,w(n+".fc.weight"),w(n+".fc.bias"),s,act,p,a);}
  void elem(Ten x,Ten y,int op,float p=1){kelem<<<dim3(x.c,bl(x.t,256*32)),256>>>(x.p,y.p,x.t,x.ld,op,p);}
  void lnorm(Ten x,Ten y,const float*g,const float*b,float one,float eps,float leak=1){klnorm<<<bl(x.t,64),64>>>(x.p,y.p,x.c,x.t,x.ld,g,b,one,eps,leak);}
  void lstm(const std::string&n,Ten x,Ten y){size_t m=top;Ten a=ten(1024,x.t),b=ten(1024,x.t);
    conv(w(n+".weight_ih_l0"),1024,w(n+".bias_ih_l0"),x,a);conv(w(n+".weight_ih_l0_reverse"),1024,w(n+".bias_ih_l0_reverse"),x,b);
    klstm<<<2,1024>>>(a.p,b.p,a.ld,w(n+".weight_hh_l0"),w(n+".weight_hh_l0_reverse"),y.p,x.t,y.ld);top=m;}
  Ten rows(Ten x,int c0,int c){return{x.p+(size_t)c0*x.ld,c,x.t,x.ld};}
  void copy(Ten x,Ten y){CK(cudaMemcpyAsync(y.p,x.p,x.n()*4,cudaMemcpyDeviceToDevice));}
  Ten resblk(const std::string&n,Ten x,int co,const float*s,bool up=false){ // AdainResBlk1d
    int T=up?2*x.t:x.t; Ten y=ten(co,T); size_t m=top;
    Ten a=ten(x.c,x.t); adain(n+".norm1",x,a,s,1,.2f);
    if(up){Ten q=ten(x.c,T);kpool<<<bl((size_t)x.c*x.t),256>>>(a.p,w(n+".pool.weight"),w(n+".pool.bias"),q.p,x.c,x.t,a.ld,q.ld);a=q;}
    Ten b=ten(co,T); cv(n+".conv1",a,b,3,1,1,1); adain(n+".norm2",b,b,s,1,.2f); cv(n+".conv2",b,y,3,1,1,1);
    Ten sc=x; if(up){sc=ten(x.c,T);kgather<<<bl((size_t)x.c*T),256>>>(x.p,x.ld,nullptr,sc.p,x.c,T,sc.ld);}
    if(x.c!=co){cv(n+".conv1x1",sc,b,1,1,1,0,0,false);sc=b;}
    elem(sc,y,2,(float)M_SQRT1_2); top=m; return y;}
  void res1(const std::string&n,Ten x,int k,const float*s){ // AdaINResBlock1, in place
    size_t m=top;Ten a=ten(x.c,x.t),b=ten(x.c,x.t);const int D[3]={1,3,5};
    for(int i=0;i<3;i++){std::string q="."+std::to_string(i);
      adain(n+".adain1"+q,x,a,s,2,0,w(n+".alpha1"+q)); cv(n+".convs1"+q,a,b,k,1,D[i],(k-1)*D[i]/2);
      adain(n+".adain2"+q,b,b,s,2,0,w(n+".alpha2"+q)); cv(n+".convs2"+q,b,x,k,1,1,(k-1)/2,1);} top=m;}
  void synth(const int*ids,int T,const float*style,float speed,unsigned seed,int noise){
    if(T<2||T>512)throw std::runtime_error("need 2..512 tokens"); if(!(speed>=.1f&&speed<=10))throw std::runtime_error("bad speed");
    reserve((size_t)40<<20); top=peak=0; mark(nullptr); CK(cudaMemcpy(S,style,1024,cudaMemcpyHostToDevice)); const float*sd=S,*sp=S+128;
    int*id=(int*)raw(T*4); CK(cudaMemcpy(id,ids,T*4,cudaMemcpyHostToDevice));
    Ten den=ten(512,T),d=ten(640,T),ten_=ten(512,T); size_t m0=top;
    { // ALBERT
      const std::string E="bert.embeddings.",L="bert.encoder.albert_layer_groups.0.albert_layers.0."; Ten e=ten(128,T); int n=bl((size_t)128*T);
      for(int i=0;i<T;i++)if(ids[i]<0||ids[i]>=178)throw std::runtime_error("token out of range");
      kemb<<<n,256>>>(id,w(E+"word_embeddings.weight"),e.p,128,T,e.ld,0); kemb<<<n,256>>>(nullptr,w(E+"position_embeddings.weight"),e.p,128,T,e.ld,1);
      kfillrows<<<n,256>>>(w(E+"token_type_embeddings.weight"),d.p,128,T,d.ld); elem(rows(d,0,128),e,3);
      lnorm(e,e,w(E+"LayerNorm.weight"),w(E+"LayerNorm.bias"),0,1e-12f);
      Ten x=ten(768,T),q=ten(768,T),k=ten(768,T),v=ten(768,T),c=ten(768,T),f=ten(2048,T),sc=ten(12*T,T); cv("bert.encoder.embedding_hidden_mapping_in",e,x);
      float*vt=(float*)raw((size_t)12*T*64*4); size_t g=(size_t)64*q.ld,gs=(size_t)T*sc.ld;
      for(int l=0;l<12;l++){ cv(L+"attention.query",x,q);cv(L+"attention.key",x,k);cv(L+"attention.value",x,v);
        conv(k.p,k.ld,nullptr,rows(q,0,64),{sc.p,T,T,sc.ld},1,1,1,0,0,12,g,g,gs); // sc[h][t2][t1]
        ksoftmax<<<dim3(bl(T,64),12),64>>>(sc.p,T,sc.ld,gs,.125f);
        ktransp<<<dim3(bl((size_t)64*T),12),256>>>(v.p,64,T,v.ld,vt,64,g,(size_t)T*64);
        conv(vt,64,nullptr,{sc.p,T,T,sc.ld},rows(c,0,64),1,1,1,0,0,12,(size_t)T*64,gs,g);
        cv(L+"attention.dense",c,x,1,1,1,0,1); lnorm(x,x,w(L+"attention.LayerNorm.weight"),w(L+"attention.LayerNorm.bias"),0,1e-12f);
        cv(L+"ffn",x,f); elem(f,f,0); cv(L+"ffn_output",f,x,1,1,1,0,1); lnorm(x,x,w(L+"full_layer_layer_norm.weight"),w(L+"full_layer_layer_norm.bias"),0,1e-12f);}
      dbg("bert",x); cv("bert_encoder",x,den); top=m0; mark("1 bert");
    }
    { // duration encoder
      Ten x=rows(d,0,512),y=ten(512,T); copy(den,x); kfillrows<<<bl((size_t)128*T),256>>>(sp,d.p+(size_t)512*d.ld,128,T,d.ld); float*gb=(float*)raw(4096);
      for(int i=0;i<3;i++){std::string n="predictor.text_encoder.lstms.";lstm(n+std::to_string(2*i),d,y);n+=std::to_string(2*i+1);kfc<<<4,256>>>(w(n+".fc.weight"),w(n+".fc.bias"),sp,gb,1024);lnorm(y,x,gb,gb+512,1,1e-5f);}
      dbg("d",d); lstm("predictor.lstm",d,y); Ten u=ten(50,T); cv("predictor.duration_proj.linear_layer",y,u);
      std::vector<float>h(u.n());CK(cudaMemcpy(h.data(),u.p,h.size()*4,cudaMemcpyDeviceToHost)); dur.resize(T);
      for(int t=0;t<T;t++){double a=0;for(int c=0;c<50;c++)a+=1/(1+std::exp(-(double)h[(size_t)c*u.ld+t]));dur[t]=std::max(1,(int)std::nearbyint(a/speed));} top=m0; mark("2 duration");
    }
    { // text encoder
      Ten a=ten(512,T),b=ten(512,T);kemb<<<bl((size_t)512*T),256>>>(id,w("text_encoder.embedding.weight"),a.p,512,T,a.ld,0);
      for(int i=0;i<3;i++){std::string n="text_encoder.cnn."+std::to_string(i);cv(n+".0",a,b,5,1,1,2);lnorm(b,a,w(n+".1.gamma"),w(n+".1.beta"),0,1e-5f,.2f);}
      lstm("text_encoder.lstm",a,ten_); dbg("t_en",ten_); top=m0; mark("3 text enc");
    }
    int F=0;std::vector<int>ix;for(int t=0;t<T;t++){F+=dur[t];ix.insert(ix.end(),dur[t],t);}
    if(F>4096)throw std::runtime_error("chunk too long: over 100 s of audio"); size_t keep=top; { size_t need=keep+(size_t)(5*128+22)*al(120*F+1)*4+(size_t)1600*al(2*F)*4+(4<<20);
      if(need>cap){ std::vector<char>h(keep);CK(cudaMemcpy(h.data(),A,keep,cudaMemcpyDeviceToHost)); char*o=A; reserve(need); CK(cudaMemcpy(A,h.data(),keep,cudaMemcpyHostToDevice)); d.p=(float*)(A+((char*)d.p-o)); ten_.p=(float*)(A+((char*)ten_.p-o)); } }
    int*ip=(int*)raw(F*4);CK(cudaMemcpy(ip,ix.data(),F*4,cudaMemcpyHostToDevice));
    Ten f0=ten(1,2*F),en=ten(1,2*F),asr=ten(512+2,F); size_t m1=top;
    { Ten e=ten(640,F),x=ten(512,F); kgather<<<bl((size_t)640*F),256>>>(d.p,d.ld,ip,e.p,640,F,e.ld); lstm("predictor.shared",e,x); mark("4 frame lstm"); size_t m=top;
      for(int i=0;i<2;i++){std::string n=i?"predictor.N":"predictor.F0";Ten y=resblk(n+".2",resblk(n+".1",resblk(n+".0",x,512,sp),256,sp,true),256,sp);cv(n+"_proj",y,i?en:f0);top=m;}
      dbg("F0",f0);dbg("N",en); kgather<<<bl((size_t)512*F),256>>>(ten_.p,ten_.ld,ip,asr.p,512,F,asr.ld); top=m1; mark("5 pitch"); }
    Ten x; Ten keepx=ten(512,2*F); size_t m2=top;
    { cv("decoder.F0_conv",f0,rows(asr,512,1),3,2,1,1);cv("decoder.N_conv",en,rows(asr,513,1),3,2,1,1);
      Ten ar=ten(66,F);cv("decoder.asr_res.0",rows(asr,0,512),rows(ar,0,64));copy(rows(asr,512,2),rows(ar,64,2));
      Ten c=ten(1090,F);size_t m=top; Ten y=resblk("decoder.encode",asr,1024,sd); copy(y,rows(c,0,1024)); copy(ar,rows(c,1024,66)); top=m;
      for(int i=0;i<3;i++){y=resblk("decoder.decode."+std::to_string(i),c,1024,sd);copy(y,rows(c,0,1024));top=m;}
      y=resblk("decoder.decode.3",c,512,sd,true); copy(y,keepx); top=m2; x=keepx; dbg("dec",x); mark("6 decoder"); }
    const int N=600*F, NF=120*F+1; Ten har=ten(22,NF);
    { std::vector<float>f(f0.n());CK(cudaMemcpy(f.data(),f0.p,f.size()*4,cudaMemcpyDeviceToHost)); int n=2*F; std::vector<double>p(9*n);
      for(int h=0;h<9;h++){double a=0;for(int i=0;i<n;i++){double r=(double)f[i]*(h+1)/24000;a+=r-floor(r);p[h*n+i]=a;}}
      size_t m=top;double*ph=(double*)raw(p.size()*8);CK(cudaMemcpy(ph,p.data(),p.size()*8,cudaMemcpyHostToDevice));float*s=(float*)raw((size_t)N*4);float b;CK(cudaMemcpy(&b,w("decoder.generator.m_source.l_linear.bias"),4,cudaMemcpyDeviceToHost));
      ksource<<<bl(N),256>>>(f0.p,ph,n,w("decoder.generator.m_source.l_linear.weight"),b,s,N,seed,noise); if(dump){FILE*q=fopen((std::string(dump)+"/src_in.f32").c_str(),"rb");if(q){std::vector<float>v(N);size_t g=fread(v.data(),4,N,q);fclose(q);if(g==(size_t)N)CK(cudaMemcpy(s,v.data(),(size_t)N*4,cudaMemcpyHostToDevice));}} dbg("src",{s,1,N,N}); kstft<<<bl(NF),256>>>(s,N,har.p,NF,har.ld); top=m; dbg("har",har); mark("7 source"); }
    const std::string Gn="decoder.generator."; const int U[2]={10,6},Ks[3]={3,7,11}; size_t mg=top;
    for(int i=0;i<2;i++){ std::string is=std::to_string(i); int co=i?128:256,to=i?NF:20*F; 
      if(i==0)elem(x,x,1,.1f);
      Ten up=ten(co,to); size_t m=top; { Ten r=ten(co*U[i],x.t); if(i)elem(x,x,1,.1f); cv(Gn+"ups."+is,x,r,3,1,1,1); kshuffle<<<bl((size_t)co*to),256>>>(r.p,r.ld,U[i],up.p,co,i?to-1:to,up.ld,i); } top=m;
      if(i){ // drop stage-0 output: slide tensor down
        Ten z{(float*)(A+mg),co,to,up.ld}; size_t lo=(char*)up.p-(A+mg),nb=up.n()*4; for(size_t o=0;o<nb;o+=lo)CK(cudaMemcpyAsync((char*)z.p+o,(char*)up.p+o,std::min(lo,nb-o),cudaMemcpyDeviceToDevice)); up=z; top=mg+(nb+255)/256*256; }
      Ten cur=ten(co,to); if(i)cv(Gn+"noise_convs.1",har,cur);else cv(Gn+"noise_convs.0",har,cur,12,6,1,3); res1(Gn+"noise_res."+is,cur,i?11:7,sd); elem(cur,up,3);
      Ten sum=ten(co,to); for(int j=0;j<3;j++){copy(up,cur);res1(Gn+"resblocks."+std::to_string(i*3+j),cur,Ks[j],sd); if(j)elem(cur,sum,3);else copy(cur,sum);}
      elem(sum,up,4,1.f/3); x=up; top=(char*)up.p-A+(up.n()*4+255)/256*256; dbg(i?"gen1":"gen0",x); mark(i?"9 gen1":"8 gen0"); }
    elem(x,x,1,.01f); Ten y=ten(22,NF); cv(Gn+"conv_post",x,y,7,1,1,3); dbg("post",y); float*o=(float*)raw((size_t)N*4); kistft<<<bl(N),256>>>(y.p,NF,y.ld,o,N);
    out.resize(N);CK(cudaMemcpy(out.data(),o,(size_t)N*4,cudaMemcpyDeviceToHost)); mark("a final");
  }
};
extern "C"{
Engine*kokoro_load(const char*p,char*err,int n){Engine*e=new Engine;try{e->load(p);return e;}catch(std::exception&x){snprintf(err,n,"%s",x.what());if(e->W)cudaFree(e->W);delete e;return nullptr;}}
int kokoro_synth(Engine*e,const int*ids,int n,const float*style,float speed,unsigned seed,int noise){try{e->synth(ids,n,style,speed,seed,noise);return(int)e->out.size();}catch(std::exception&x){e->err=x.what();return-1;}}
const float*kokoro_audio(Engine*e){return e->out.data();} const int*kokoro_durations(Engine*e){return e->dur.data();} const char*kokoro_error(Engine*e){return e->err.c_str();}
size_t kokoro_gpu_bytes(Engine*e){return e->wbytes+e->cap;} size_t kokoro_peak_scratch(Engine*e){return e->peak;}
void kokoro_times(Engine*e){for(auto&t:e->times)printf("  %-14s %7.1f ms\n",t.first.c_str(),t.second);e->times.clear();fflush(stdout);}
void kokoro_free(Engine*e){if(e->W)cudaFree(e->W);if(e->A)cudaFree(e->A);if(e->S)cudaFree(e->S);delete e;}
}
