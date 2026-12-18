# Drains the driver's pool of freed pages so later GPU allocations show up in MemAvailable
import ctypes,sys
L=ctypes.CDLL("build/libfloor.so"); L.floor_alloc.argtypes=[ctypes.c_size_t]*2
assert L.floor_ctx()==0 and L.floor_alloc(550<<20,550<<20)==0
print("ready",flush=True); sys.stdin.read()
