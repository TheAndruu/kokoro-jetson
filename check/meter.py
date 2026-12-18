# Which memory counter sees GPU allocations?
import ctypes,re,time,sys
def mi(): return {k:int(v)/1024 for k,v in re.findall(r"(\S+):\s+(\d+) kB",open("/proc/meminfo").read())}
def ps(): return {k:int(v)/1024 for k,v in re.findall(r"(Rss|Pss|Pss_Anon|Private_Dirty|Private_Clean):\s+(\d+) kB",open("/proc/self/smaps_rollup").read())}
L=ctypes.CDLL("build/libfloor.so"); L.floor_alloc.argtypes=[ctypes.c_size_t]*2
a=mi(); assert L.floor_ctx()==0; b=mi(); time.sleep(1)
n=int(sys.argv[1]); assert L.floor_alloc(n//2<<20,n//2<<20)==0
for w in (0,1,4):
    time.sleep(w); c=mi(); d={k:round(c[k]-b.get(k,0)) for k in c if abs(c[k]-b.get(k,0))>=15}
    print(f"alloc {n} MiB, after {w}s:",d)
print("context only:",{k:round(b[k]-a[k]) for k in b if abs(b[k]-a[k])>=15}); print("process:",{k:round(v) for k,v in ps().items()})
