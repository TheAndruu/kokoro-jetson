import sys,json,numpy as np
sys.path.insert(0,"src"); from kokoro import Kokoro
k=Kokoro(); T=json.load(open("tests/data/tokens.json")); L=T["long"][0]
for n,ids,sp in (("shortest",[0,L[5],0],1),("512 tokens",([0]+L[1:-1]*2)[:511]+[0],1),("half speed",T["paragraph"][0],.5),("double speed",T["paragraph"][0],2),("back to short",T["sentence"][0],1)):
    a=k.tokens(ids,"af_heart",sp); print(f"{n:14}{len(a)/24000:6.1f}s finite={np.isfinite(a).all()} peak={abs(a).max():.2f} scratch {k.L.kokoro_peak_scratch(k.h)>>20} MiB")
for n,f in (("no tokens",lambda:k.tokens([0,0,],"af_heart")),("too long",lambda:k.tokens([0]*600,"af_heart")),("bad token",lambda:k.tokens([0,999,0],"af_heart")),("bad voice",lambda:k.tokens([0,5,0],"../x")),("bad speed",lambda:k.tokens([0,5,0],"af_heart",0))):
    try: r=f(); print(n,"returned",r.shape)
    except Exception as e: print(f"{n:14}rejected: {type(e).__name__} {e}")
a=k.tokens(T["sentence"][0],"af_heart",seed=3); b=k.tokens(T["sentence"][0],"af_heart",seed=3); print("same seed identical:",np.array_equal(a,b)); n=0
for v in sorted(x[:-4] for x in __import__("os").listdir(k.dir)): n+=bool(np.isfinite(k.tokens(T["sentence"][0],v)).all())
print("voices ok:",n,"of",len(__import__("os").listdir(k.dir)))
