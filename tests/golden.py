"""Reference outputs from the original PyTorch model with noise disabled"""
import glob, json, os, sys, numpy as np, torch
from kokoro import KModel
P = glob.glob(os.environ.get("KOKORO_SRC", "Kokoro-82M") + "/**/kokoro-v1_0.pth", recursive=True)[0]; m = KModel(repo_id="hexgrad/Kokoro-82M", config=os.path.dirname(P) + "/config.json", model=P).eval().cuda()
torch.rand = lambda *s, device=None, **k: torch.zeros(*s, device=device); NOISY = os.environ.get("NOISY")
if not NOISY: torch.randn_like = torch.zeros_like
else: torch.manual_seed(1)
T = json.load(open("tests/data/tokens.json")); V = np.load("weights/voices/af_heart.npy"); print("albert act", m.bert.config.hidden_act, m.bert.config.layer_norm_eps)
for name, ids in (("sentence", T["sentence"][0]), ("paragraph", T["paragraph"][0]), ("long", T["long"][0])):
    o = f"build/golden{'-noisy' if NOISY else ''}/{name}"; os.makedirs(o, exist_ok=True); H = []
    def sv(n, x): x.detach().float().cpu().numpy().astype("<f4").tofile(f"{o}/{n}.f32")
    hk = lambda mod, f: H.append(mod.register_forward_hook(f))
    hk(m.bert, lambda M, i, r: sv("bert", r[0].T)); hk(m.predictor.text_encoder, lambda M, i, r: sv("d", r[0].T)); hk(m.text_encoder, lambda M, i, r: sv("t_en", r[0]))
    hk(m.predictor.F0_proj, lambda M, i, r: sv("F0", r[0])); hk(m.predictor.N_proj, lambda M, i, r: sv("N", r[0])); hk(m.decoder.decode[3], lambda M, i, r: sv("dec", r[0]))
    g = m.decoder.generator; hk(g.m_source, lambda M, i, r: sv("src", r[0])); hk(g.noise_convs[1], lambda M, i, r: sv("har", i[0][0])); hk(g.ups[1], lambda M, i, r: sv("gen0_lrelu", i[0][0])); hk(g.conv_post, lambda M, i, r: sv("post", r[0]))
    with torch.inference_mode(): a, d = m.forward_with_tokens(torch.tensor([ids]).cuda(), torch.tensor(V[[len(ids) - 3]]).cuda(), 1.0)
    sv("audio", a); np.save(f"{o}/dur.npy", d.cpu().numpy()); [h.remove() for h in H]; print(name, a.shape)
