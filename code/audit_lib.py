# -*- coding: utf-8 -*-
"""审计实验库：模型、训练、自由推演、E(k)/Π(k) 偏差。

刻意保持"最小可审计"：不引入 dir04 的训练技巧（多损失、rollout 训练、band 约束），
只训一个最朴素的一步预测模型，再看它在自由推演里怎么坏。
朴素基线坏在哪，正是审计要回答的问题。
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import spectral_audit as SA

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------- 模型 ----------------

class SConv(nn.Module):
    def __init__(self, cin, cout, m):
        super().__init__()
        self.m = m
        s = 1.0 / (cin * cout)
        self.w = nn.Parameter(s * torch.rand(cin, cout, m, m, dtype=torch.cfloat))

    def forward(self, x):
        B, C, H, W = x.shape
        xf = torch.fft.rfft2(x, norm="ortho")
        m1 = min(self.m, H // 2)
        m2 = min(self.m, W // 2 + 1)
        out = torch.zeros(B, self.w.shape[1], H, W // 2 + 1,
                          dtype=torch.cfloat, device=x.device)
        out[:, :, :m1, :m2] = torch.einsum(
            "bixy,ioxy->boxy", xf[:, :, :m1, :m2], self.w[:, :, :m1, :m2])
        return torch.fft.irfft2(out, s=(H, W), norm="ortho")


class FNO2d(nn.Module):
    def __init__(self, cin=1, cout=1, width=32, modes=12, layers=4, norm=""):
        super().__init__()
        self.fc0 = nn.Conv2d(cin, width, 1)
        self.sp = nn.ModuleList([SConv(width, width, modes) for _ in range(layers)])
        self.wv = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(layers)])
        self.fc1 = nn.Conv2d(width, 128, 1)
        self.fc2 = nn.Conv2d(128, cout, 1)
        self.norm = norm
        if norm == "group":
            self.gn = nn.ModuleList([nn.GroupNorm(8, width) for _ in range(layers)])

    def forward(self, x):
        x = self.fc0(x)
        for i, (s, v) in enumerate(zip(self.sp, self.wv)):
            x = s(x) + v(x)
            if self.norm == "group":
                x = self.gn[i](x)
            x = F.gelu(x)
        return self.fc2(F.gelu(self.fc1(x)))


class CNN2d(nn.Module):
    """非谱对照：全卷积、无频域运算。用来区分"坏在架构"还是"坏在训练"。"""
    def __init__(self, cin=1, cout=1, width=32, depth=6, norm=""):
        super().__init__()
        self.norm = norm
        layers = [nn.Conv2d(cin, width, 3, padding=1), nn.GELU()]
        if norm == "group":
            layers.append(nn.GroupNorm(8, width))
        for _ in range(depth - 1):
            layers += [nn.Conv2d(width, width, 3, padding=1)]
            if norm == "group":
                layers.append(nn.GroupNorm(8, width))
            layers.append(nn.GELU())
        layers += [nn.Conv2d(width, cout, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def build(kind, width=32, modes=12, norm=""):
    return FNO2d(1, 1, width, modes, norm=norm) if kind == "fno" else CNN2d(1, 1, width, norm=norm)


# ---------------- 数据 ----------------

def load_windows(path, cache_dir=None):
    """返回 tr/te (numpy, float32) —— 只读一次，之后按批索引。"""
    tag = os.path.basename(path).replace(".npz", "")
    cache = os.path.join(cache_dir or "", f"{tag}_f32.npy")
    if cache_dir and os.path.exists(cache):
        a = np.load(cache, mmap_mode="r")
        return a[0], a[1]
    d = np.load(path)
    tr, te = d["tr"].astype(np.float32), d["te"].astype(np.float32)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        np.save(cache, np.stack([tr, te]))
    return tr, te


def make_batch(tr, B, rng):
    W, T = tr.shape[0], tr.shape[1]
    wi = rng.integers(0, W, B)
    ti = rng.integers(0, T - 1, B)
    x = torch.from_numpy(tr[wi, ti]).unsqueeze(1).to(DEV)
    y = torch.from_numpy(tr[wi, ti + 1]).unsqueeze(1).to(DEV)
    return x, y


# ---------------- 训练 ----------------

def train(kind, tr, scale, steps=6000, batch=8, lr=1e-3, seed=0,
          log_every=500, log=print, width=32, modes=12, norm=""):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(kind, width, modes, norm).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    losses = []
    t0 = time.time()
    for step in range(1, steps + 1):
        x, y = make_batch(tr, batch, rng)
        x, y = x / scale, y / scale
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(x), y)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss))
        if step % log_every == 0:
            recent = float(np.mean(losses[-log_every:]))
            el = time.time() - t0
            log(f"    step {step}/{steps} | loss {recent:.5f} | "
                f"{el/step*1000:.0f} ms/step | 已用 {el/60:.1f} min")
    return model, {"final_loss": float(np.mean(losses[-200:])),
                   "first_loss": float(np.mean(losses[:200])),
                   "wall_s": time.time() - t0}


# ---------------- 推演与审计 ----------------

@torch.no_grad()
def rollout(model, f0, n_steps):
    """f0: [B,1,N,N]（未归一化）；返回 [n,B,1,N,N] 归一化域内的帧。"""
    out = []
    x = f0
    for _ in range(n_steps):
        x = model(x)
        out.append(x)
    return torch.stack(out)


def average_spectra(frames, chunk=8):
    """frames [n,B,1,N,N] → (E[k], Π[k]) 对帧与批取平均，返回 numpy [129]。"""
    n, B = frames.shape[0], frames.shape[1]
    accE = 0.0
    accP = 0.0
    cnt = 0
    for i in range(0, n, chunk):
        blk = frames[i:i + chunk].reshape(-1, 1, frames.shape[-2], frames.shape[-1])
        E, P = SA.diagnose(blk)
        accE = accE + E.double().sum(0)
        accP = accP + P.double().sum(0)
        cnt += blk.shape[0]
    return (accE / cnt).cpu().numpy(), (accP / cnt).cpu().numpy()


def audit(model, te, scale, kf=4, knu=21, n_win=8, n_steps=40,
          checkpoints=(1, 5, 10, 20, 40)):
    """在测试窗上自由推演，按推演长度分段报告 E(k)、Π(k) 的带内偏差。

    单点报告会被发散主导；分段曲线才能区分"整体变差"与"越推越坏"。
    """
    N = te.shape[-1]
    lo, hi = SA.band_of(kf, knu, N // 2)
    f0 = torch.from_numpy(te[:n_win, 0]).unsqueeze(1).to(DEV) / scale
    pred = rollout(model, f0, n_steps)                       # [n,B,1,N,N]
    true = torch.from_numpy(
        np.stack([te[:n_win, t] for t in range(1, n_steps + 1)], 1)
    ).permute(1, 0, 2, 3).unsqueeze(2).to(DEV) / scale

    def rel(a, b):
        s = slice(lo, hi + 1)
        return float(np.mean(np.abs(a[s] - b[s]) / np.maximum(np.abs(b[s]), 1e-30)))

    curve = []
    for L in checkpoints:
        if L > n_steps:
            continue
        E_p, P_p = average_spectra(pred[:L])
        E_t, P_t = average_spectra(true[:L])
        curve.append({
            "L": L,
            "dev_E": rel(E_p, E_t),
            "dev_Pi": rel(P_p, P_t),
            "rmse": float(((pred[:L] - true[:L]) ** 2).mean().sqrt()),
            "amp_ratio": float(pred[:L].std() / true[:L].std().clamp_min(1e-12)),
        })

    E_p, P_p = average_spectra(pred)
    E_t, P_t = average_spectra(true)
    last = curve[-1]
    res = {
        "band": [lo, hi],
        "dev_E": last["dev_E"], "dev_Pi": last["dev_Pi"],
        "rmse_field": last["rmse"], "amp_ratio": last["amp_ratio"],
        "curve": curve,
        "E_pred": E_p.tolist(), "E_true": E_t.tolist(),
        "Pi_pred": P_p.tolist(), "Pi_true": P_t.tolist(),
    }
    return res


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--kind", default="fno")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kf", type=int, default=4)
    ap.add_argument("--knu", type=int, default=21)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    tr, te = load_windows(a.data)
    scale = float(np.float32(tr.std()))
    print(f"数据 {tr.shape} | scale={scale:.4f}", flush=True)
    model, info = train(a.kind, tr, scale, steps=a.steps, seed=a.seed)
    print(f"训练完成 {info}", flush=True)
    res = audit(model, te, scale, kf=a.kf, knu=a.knu)
    print(f"带 [{res['band'][0]},{res['band'][1]}] | "
          f"E 偏差 {res['dev_E']:.3%} | Π 偏差 {res['dev_Pi']:.3%} | "
          f"场 RMSE {res['rmse_field']:.4f}", flush=True)
    res.update({"kind": a.kind, "steps": a.steps, "seed": a.seed, **info})
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
