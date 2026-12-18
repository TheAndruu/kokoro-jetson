"""Pack the published Kokoro checkpoint and voices into flat files (needs PyTorch, run once)."""
import sys, json, struct, glob, os, numpy as np, torch
src, out = sys.argv[1:3]
find = lambda pat: sorted(glob.glob(f"{src}/**/{pat}", recursive=True))
ck = torch.load(find("kokoro-v1_0.pth")[0], map_location="cpu", weights_only=True)
T = {}
for part, sd in ck.items():
    sd = {(k[7:] if k.startswith("module.") else k): v.float() for k, v in sd.items()}
    for k in list(sd):
        if k.endswith("weight_g"):
            v, g = sd[k[:-1] + "v"], sd[k]
            sd[k[:-2]] = v * (g / v.flatten(1).norm(dim=1).view(g.shape))
    for k, v in sd.items():
        if not k.endswith(("weight_g", "weight_v")) and "pooler" not in k:
            T[f"{part}.{k}"] = v
pad32 = lambda n: (n + 31) // 32 * 32
def conv(w):  # [Cout,Cin,k] -> [k][Cin][Cout padded]
    co, ci, k = w.shape; r = torch.zeros(k, ci, pad32(co)); r[:, :, :co] = w.permute(2, 1, 0); return r
def ups(w, u, p):  # transposed conv -> 3-tap conv with Cout*u outputs
    ci, co, k = w.shape; r = torch.zeros(co * u, ci, 3)
    for ph in range(u):
        for q in (-1, 0, 1):
            j = ph + p - q * u
            if 0 <= j < k: r[torch.arange(co) * u + ph, :, q + 1] = w[:, :, j].T
    return conv(r)
O = {}
for k, v in T.items():
    if k.endswith("ups.0.weight"): v = ups(v, 10, 5)
    elif k.endswith("ups.1.weight"): v = ups(v, 6, 3)
    elif "pool" in k or "embedding.weight" in k or "embeddings.weight" in k or ".fc.weight" in k: pass
    elif "weight_hh" in k: v = v.T  # [256 in][1024 gates]
    elif v.dim() == 3 and "alpha" not in k: v = conv(v)
    elif v.dim() == 2: v = conv(v[:, :, None])
    if "bias_hh" in k: continue
    if "bias_ih" in k: v = v + T[k.replace("bias_ih", "bias_hh")]
    if k.endswith("ups.0.bias"): v = v.repeat_interleave(10)
    if k.endswith("ups.1.bias"): v = v.repeat_interleave(6)
    O[k] = v.contiguous().numpy().astype("<f4").ravel()
hdr, off = "", 0
for k, v in O.items(): hdr += f"{k} {off} {v.size}\n"; off += (v.size + 15) // 16 * 16
with open(out + "/kokoro.bin", "wb") as f:
    h = hdr.encode(); n = (len(h) + 8 + 63) // 64 * 64; f.write(struct.pack("<II", 0x314B4F4B, n)); f.write(h.ljust(n - 8, b"\0"))
    for v in O.values(): f.write(v.tobytes()); f.write(b"\0" * (4 * (-v.size % 16)))
os.makedirs(out + "/voices", exist_ok=True)
for p in find("??_*.pt"):
    np.save(f"{out}/voices/{os.path.basename(p)[:-3]}.npy", torch.load(p, weights_only=True).float().numpy().reshape(-1, 256).astype("<f4"))
json.dump(json.load(open(os.path.dirname(find("kokoro-v1_0.pth")[0]) + "/config.json"))["vocab"], open(out + "/vocab.json", "w"))
print(len(O), "tensors", off * 4 >> 20, "MiB")
