import json, os, shutil, sys, numpy as np
S = os.environ.get("NOISY") and "-noisy" or ""  # NOISY: feed PyTorch's noisy source wave in, so later stages are compared on equal input
sys.path.insert(0, "src"); T = json.load(open("tests/data/tokens.json")); bad = 0
for name in ("sentence", "paragraph", "long"):
    o = f"build/dump{S}/{name}"; os.makedirs(o, exist_ok=True); os.environ["KOKORO_DUMP"] = o
    if S: shutil.copy(f"build/golden{S}/{name}/src.f32", o + "/src_in.f32")
    from kokoro import Kokoro
    k = Kokoro(); a = k.tokens(T[name][0], "af_heart", noise=False); a.astype("<f4").tofile(o + "/audio.f32"); g = f"build/golden{S}/{name}"
    d = np.ctypeslib.as_array(k.L.kokoro_durations(k.h), (len(T[name][0]),)); same = np.array_equal(d, np.load(g + "/dur.npy")); bad |= not same
    print(f"== {name}: {len(a)/24000:.1f}s, durations {'identical' if same else 'DIFFER'}, scratch {k.L.kokoro_peak_scratch(k.h)>>20} of {(k.L.kokoro_gpu_bytes(k.h)>>20)-312} MiB")
    for n in ("bert", "d", "t_en", "F0", "N", "dec", "src", "har", "post", "audio"):
        x, y = (np.fromfile(f"{q}/{n}.f32", "<f4") for q in (o, g))
        if x.shape != y.shape: print(f"  {n:6} SHAPE {x.shape} {y.shape}"); bad = 1; continue
        r = np.corrcoef(x, y)[0, 1]; print(f"  {n:6} corr {r:.7f}  max err {abs(x-y).max():.2e}  rel rms {np.sqrt(((x-y)**2).mean()/(y**2).mean()):.2e}"); bad |= not r > .99
    k.L.kokoro_free(k.h)
sys.exit(bad)
