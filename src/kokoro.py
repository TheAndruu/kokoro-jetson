"""Thin ctypes wrapper around libkokoro.so"""
import ctypes as C, json, os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
class Kokoro:
    def __init__(self, weights=ROOT + "/weights", lib=ROOT + "/build/libkokoro.so"):
        L = self.L = C.CDLL(lib); L.kokoro_load.restype = C.c_void_p; L.kokoro_load.argtypes = [C.c_char_p, C.c_char_p, C.c_int]
        L.kokoro_synth.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p, C.c_float, C.c_uint, C.c_int]
        for n, r in dict(audio=C.POINTER(C.c_float), durations=C.POINTER(C.c_int), error=C.c_char_p, gpu_bytes=C.c_size_t, peak_scratch=C.c_size_t, times=None, free=None).items():
            f = getattr(L, "kokoro_" + n); f.argtypes = [C.c_void_p]; f.restype = r
        e = C.create_string_buffer(256); self.h = L.kokoro_load((weights + "/kokoro.bin").encode(), e, 256)
        if not self.h: raise RuntimeError(e.value.decode())
        self.vocab = json.load(open(weights + "/vocab.json")); self.dir = weights + "/voices"; self.voices = {}
    def voice(self, n):
        if n not in self.voices:
            if n + ".npy" not in os.listdir(self.dir): raise KeyError(n)
            self.voices[n] = np.load(f"{self.dir}/{n}.npy")
        return self.voices[n]
    def tokens(self, ids, voice, speed=1.0, seed=0, noise=True):  # ids include the 0 at each end
        return self.run(ids, self.voice(voice)[len(ids) - 3], speed, seed, noise)
    def run(self, ids, style, speed=1.0, seed=0, noise=True):
        a = np.asarray(ids, np.int32); s = np.ascontiguousarray(style, np.float32); assert s.shape == (256,)
        n = self.L.kokoro_synth(self.h, a.ctypes.data, len(a), s.ctypes.data, speed, seed, int(noise))
        if n < 0: raise RuntimeError(self.L.kokoro_error(self.h).decode())
        return np.ctypeslib.as_array(self.L.kokoro_audio(self.h), (n,)).copy()
