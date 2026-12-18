import numpy as np
for d in ("","-noisy"):
  for s in ("sentence","long"):
    g,e=(np.fromfile(f"build/{q}{d}/{s}/har.f32","<f4").reshape(22,-1) for q in ("golden","dump")); x=np.fromfile(f"build/golden{d}/{s}/src.f32","<f4").astype(float)
    w=.5-.5*np.cos(2*np.pi*np.arange(20)/20); p=np.pad(x,10,mode="reflect"); F=np.fft.rfft(np.stack([p[i*5:i*5+20] for i in range(g.shape[1])])*w).T
    wr=lambda a:np.abs((a+np.pi)%(2*np.pi)-np.pi); m=np.abs(F)
    print(f"{d or 'clean':7}{s:9} magnitude max err {abs(g[:11]-e[:11]).max():.1e}",end=" | phase error vs exact (engine / PyTorch): ")
    for lo,hi in ((0,1e-5),(1e-5,1e-3),(1e-3,1e9)):
        k=(m>=lo)&(m<hi); print(f"mag>={lo:g}: n={k.sum()} {wr(e[11:]-np.angle(F))[k].max() if k.any() else 0:.1e}/{wr(g[11:]-np.angle(F))[k].max() if k.any() else 0:.1e}",end="; ")
    b=[0,10]; print("\n        DC/Nyquist raw sign flips:",int((abs(g[11:][b]-e[11:][b])>1).sum()),"of",2*g.shape[1],"| +pi/-pi engine",int((e[11:][b]>3).sum()),int((e[11:][b]<-3).sum()),"PyTorch",int((g[11:][b]>3).sum()),int((g[11:][b]<-3).sum()))
