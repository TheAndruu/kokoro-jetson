# Rebuild the source wave from each side's F0 in numpy, to separate real errors from phase drift
import numpy as np, struct
raw=open("weights/kokoro.bin","rb").read(1<<17); n=struct.unpack("<I",raw[4:8])[0]; H={l.split()[0]:list(map(int,l.split()[1:])) for l in raw[8:n].rstrip(b"\0").decode().splitlines()}
f=np.memmap("weights/kokoro.bin","<f4","r",n); g=lambda k:np.array(f[H[k][0]:H[k][0]+H[k][1]]); p="decoder.generator.m_source.l_linear."; w=g(p+"weight")[::32][:9]; b=g(p+"bias")[0]
def src(f0,dt):
    f0=f0.astype(dt);N=len(f0)*300;h=np.arange(1,10,dtype=dt)[:,None];c=np.cumsum((f0*h/dt(24000))%dt(1),1,dtype=dt)*dt(2*np.pi)*dt(300)
    x=np.clip((np.arange(N)+.5)/300-.5,0,len(f0)-1);i=x.astype(int);j=np.minimum(i+1,len(f0)-1);fr=(x-i).astype(dt)
    return np.tanh(b+(w[:,None]*np.sin(c[:,i]*(1-fr)+c[:,j]*fr)*.1*(np.repeat(f0,300)>10)).sum(0))
rd=lambda d,s,n:np.fromfile(f"build/{d}/{s}/{n}.f32","<f4")
for s in ("sentence","paragraph","long"):
    gf,ef,gs,es=rd("golden",s,"F0"),rd("dump",s,"F0"),rd("golden",s,"src"),rd("dump",s,"src"); c=lambda a,b:np.corrcoef(a,b)[0,1]
    print(f"{s:9} engine vs exact math on engine F0 {c(es,src(ef,np.float64)):.6f} | PyTorch vs exact math on PyTorch F0 {c(gs,src(gf,np.float64)):.6f} | PyTorch vs 32-bit math {c(gs,src(gf,np.float32)):.6f} | exact math, engine F0 vs PyTorch F0 {c(src(ef,np.float64),src(gf,np.float64)):.6f}")
