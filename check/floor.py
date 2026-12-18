import re,sys,time,ctypes
def avail(): return int(re.search(r"MemAvailable:\s+(\d+)",open("/proc/meminfo").read())[1])/1024
def rss(): return int(re.search(r"RssAnon:\s+(\d+)",open("/proc/self/status").read())[1])/1024
b=avail()
def p(n): time.sleep(.5); print(f"{n:34} system +{b-avail():5.0f} MiB | private RSS {rss():4.0f}",flush=True)
w,s,g2p=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]=="g2p"
if g2p:
    t=time.time(); from misaki import en,espeak
    G=en.G2P(trf=False,british=False,fallback=espeak.EspeakFallback(british=False),unk=''); p("misaki loaded %.1fs"%(time.time()-t))
    import json
    for x in open("check/texts.txt").read().splitlines(): G(x)
    print("torch loaded:", "torch" in sys.modules); p("after text processing")
L=ctypes.CDLL("build/libfloor.so"); L.floor_alloc.argtypes=[ctypes.c_size_t]*2
assert L.floor_ctx()==0; p("CUDA context")
assert L.floor_alloc(w<<20,s<<20)==0; p(f"weights {w} + scratch {s} MiB")
o=ctypes.c_float(); assert L.floor_run(ctypes.byref(o))==0 and o.value==5; p("kernel ran, result ok")
