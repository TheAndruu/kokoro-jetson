import sys,json,time,re,threading,statistics as st,numpy as np,wave
sys.path.insert(0,"src"); from kokoro import Kokoro
A=lambda: int(re.search(r"MemAvailable:\s+(\d+)",open("/proc/meminfo").read())[1])/1024
base=low=A(); run=True
def w():
    global low
    while run: low=min(low,A()); time.sleep(.01)
th=threading.Thread(target=w); th.start(); t0=time.time()
try:
    if "g2p" in sys.argv:
        from misaki import en,espeak; G=en.G2P(trf=False,british=False,fallback=espeak.EspeakFallback(british=False),unk=""); [G(x) for x in open("check/texts.txt").read().splitlines()]
    T=json.load(open("tests/data/tokens.json")); k=Kokoro()
    def go(n): a=time.perf_counter(); y=np.concatenate([k.tokens(x,"af_heart",seed=i) for i,x in enumerate(T[n])]); return time.perf_counter()-a,y
    go("sentence"); print(f"ready {time.time()-t0:.1f}s")
    for n,r in (("sentence",7),("paragraph",5),("long",3)):
        go(n); R=[go(n) for _ in range(r)]; d=st.median(x[0] for x in R); s=len(R[0][1])/24000; print(f"{n:10}{d:.3f}s audio {s:.1f}s {s/d:.1f}x finite={all(np.isfinite(x[1]).all() for x in R)}",flush=True)
    print(f"peak system memory {base-low:.0f} MiB, engine GPU {k.L.kokoro_gpu_bytes(k.h)/2**20:.0f} MiB")
    import os
    if os.environ.get("KOKORO_PROF"): k.L.kokoro_times(k.h); go("paragraph"); k.L.kokoro_times(k.h)
    _,y=go("hello"); h=wave.open("build/bench.wav","wb"); h.setparams((1,2,24000,0,"NONE","")); h.writeframes((np.clip(y,-1,1)*32767).astype("<i2").tobytes()); h.close()
finally: run=False; th.join()
