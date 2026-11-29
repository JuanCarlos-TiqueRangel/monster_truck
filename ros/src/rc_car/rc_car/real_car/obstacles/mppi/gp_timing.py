"""Where the GP time goes, per call and per solve (20 calls):  python3 mppi/gp_timing.py gp/svgp_latest.pt"""
import sys, time, numpy as np, torch
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "gp"))
from simple_svgp import SVGPRegressor

K, CALLS = 2000, 20
gp = SVGPRegressor.load(sys.argv[1] if len(sys.argv) > 1 else str(_ROOT / "gp" / "svgp_latest.pt"))
fc = gp.fast_cache; ch = fc["channels"]; cuda = "cuda" in str(gp.device)

# Same mean as predict_torch_fast, without the K x M x D array: distances from one small matmul, both outputs at once
il = torch.stack([c["inverse_lengthscale"] for c in ch])                                         # C x D
Zs = torch.stack([c["Z"] for c in ch]) * il[:, None, :]                                           # C x M x D
z2 = (Zs * Zs).sum(-1)                                                                            # C x M
sa = torch.stack([c["alpha"] * c["outputscale"] * fc["y_std"][i] for i, c in enumerate(ch)])     # C x M
c0 = torch.stack([fc["y_mean"][i] + fc["y_std"][i] * c["prior_mean"] for i, c in enumerate(ch)])  # C

def light_mean(X):
    Xs = ((X - fc["x_mean"]) / fc["x_std"])[None] * il[:, None, :]
    r2 = ((Xs * Xs).sum(-1)[:, :, None] + z2[:, None, :] - 2 * Xs @ Zs.transpose(1, 2)).clamp_min(0)
    s = 1.7320508075688772 * torch.sqrt(r2 + 1e-12)
    return (c0[:, None] + torch.bmm((1 + s) * torch.exp(-s), sa[:, :, None])[..., 0]).T

def ms(f):
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    for _ in range(5): f()
    sync(); t = []
    for _ in range(20):
        t0 = time.perf_counter()
        for _ in range(CALLS): f()
        sync(); t.append((time.perf_counter() - t0) * 1e3 / CALLS)
    return np.median(t)

def graph(f, X):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): f(X)
    torch.cuda.current_stream().wait_stream(s); g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): Y = f(X)
    return g, Y

rng = np.random.default_rng(0)
Xnp = np.column_stack([rng.uniform(0, 5, K), rng.uniform(-0.5, 3, K), rng.uniform(-1.1, 0.05, K), rng.normal(0, 2, K), rng.uniform(1300, 1800, K)]).astype(np.float32)
Xc = torch.from_numpy(Xnp); Xg = Xc.to(gp.device, gp.cfg.dtype)
print("light mean vs predict_torch_fast: max diff %.1e (output range %.1f)" % ((light_mean(Xg) - gp.predict_torch_fast(Xg)).abs().max(), float(gp.predict_torch_fast(Xg).abs().max())))
rows = [("now: predict_torch_fast from a CPU array (as _gp_residual)", lambda: gp.predict_torch_fast(Xc).numpy()),
        ("predict_torch_fast, data already on the device", lambda: gp.predict_torch_fast(Xg)),
        ("light mean, data already on the device", lambda: light_mean(Xg))]
if cuda:
    g1, Y1 = graph(gp.predict_torch_fast, Xg); g2, Y2 = graph(light_mean, Xg)
    rows += [("copy in + copy out only", lambda: (Xg.copy_(Xc), Y1.cpu())),
             ("graph of predict_torch_fast, GPU only", g1.replay),
             ("graph of predict_torch_fast + copies (my change)", lambda: (Xg.copy_(Xc), g1.replay(), Y1.cpu())),
             ("graph of light mean + copies", lambda: (Xg.copy_(Xc), g2.replay(), Y2.cpu()))]
print("device %s, K %d, %d inducing points" % (gp.device, K, ch[0]["Z"].shape[0]))
for name, f in rows:
    m = ms(f); print("%-52s %6.2f ms per call -> %5.1f ms per solve" % (name, m, CALLS * m))