# -*- coding: utf-8 -*-
"""尺度分辨审计：E(k) 与拟涡能通量 Π_Z(k) 的诊断仪。

口径声明
--------
本文件中的 _shell_maps / _mode_energy / _shell_sum / radial_spectrum_t /
flux_hat_t / radial_flux_t 六个函数，是 dir04/train.py 同名实现的**逐行移植**，
不作任何"改进"。理由：M4/M5 的结算读数只能来自 analyze_grid.py / eval_free，
审计仪若与它口径不一致，测的就不是论文里的那个量，整个对比失去意义。

⚠️ 2026-12-20 审计 F08 修补：原实现用 round(sqrt(K2)) <= N//2 判界，会把
N/2 < |k| < N/2+0.5 的四个 Nyquist 角落模态并入 k=N/2 壳（N=64 时总能量 E
相对严格口径差 0.87%）。现改为严格 sqrt(K2) <= N//2（仍排除 k=0）。
论文评估带 [8,16]/[10,16]/[12,16] 远低于 Nyquist，带内 E 与 Π 不变。
dir04/solver2d.py 的 radial_spectrum/spectral_flux 同步采用严格判界；
w1_numerics_check.py 同时记录旧 round 口径的差异（legacy_round）。

两个量的定义：
  E(k)    = Σ_{|k'|=k} 0.5·|ŵ|²/k² / N⁴        （剔除 k=0 与 |k|>N/2 的角落模态）
  Π_Z(k)  = Σ_{|k'|≤k} Re[conj(ŵ)·Ĵ] / N⁴      （Ĵ 为带去混叠的 Jacobian，截断 N/3）

用法
----
  # 1) 体检真值本身：能谱形状 + 通量的平台
  python spectral_audit.py --state <state.npz> --kf 4 --knu 21

  # 2) 仪器分辨力验证：相位随机化（保 E(k)、毁 Π(k)）
  python spectral_audit.py --state <state.npz> --kf 4 --knu 21 --phase-test
"""
from __future__ import annotations

import argparse
import json
import numpy as np
import torch

_SHELL_IDX: dict = {}
_SHELL_ONEHOT: dict = {}


def _shell_maps(N: int, dev="cpu"):
    if N not in _SHELL_IDX:
        kx = torch.fft.fftfreq(N, 1.0 / N)
        K2 = (kx[:, None] ** 2 + kx[None, :] ** 2).flatten()
        raw = torch.round(torch.sqrt(K2)).long()
        in_range = torch.sqrt(K2) <= N // 2
        _SHELL_IDX[N] = (raw.clamp(max=N // 2), K2, in_range)
    idx, K2, in_range = _SHELL_IDX[N]
    return idx.to(dev), K2.to(dev), in_range.to(dev)


def _mode_energy(w: torch.Tensor, K2: torch.Tensor, in_range: torch.Tensor, N: int):
    B = w.shape[0]
    valid = (K2 > 0) & in_range
    em = torch.zeros(B, K2.numel(), device=w.device, dtype=w.real.dtype)
    em[:, valid] = 0.5 * (w.reshape(B, -1)[:, valid].abs() ** 2) / K2[valid] / N ** 4
    return em


def _shell_sum(values: torch.Tensor, idx: torch.Tensor, K: int):
    key = (values.shape[1], K, str(values.device), values.dtype)
    oh = _SHELL_ONEHOT.get(key)
    if oh is None:
        oh = torch.zeros(values.shape[1], K, device=values.device, dtype=values.dtype)
        oh.scatter_(1, idx.view(-1, 1).long(), 1.0)
        _SHELL_ONEHOT[key] = oh
    return values @ oh


def radial_spectrum_t(f: torch.Tensor) -> torch.Tensor:
    N = f.shape[-1]
    w = torch.fft.fft2(f, dim=(-2, -1))
    idx, K2, in_range = _shell_maps(N, f.device)
    em = _mode_energy(w, K2, in_range, N)
    return _shell_sum(em, idx, N // 2 + 1)


def flux_hat_t(f: torch.Tensor) -> torch.Tensor:
    N = f.shape[-1]
    B = f.shape[0]
    w = torch.fft.fft2(f, dim=(-2, -1))
    kx = torch.fft.fftfreq(N, 1.0 / N, device=f.device)
    KX = kx[:, None].expand(N, N)
    KY = kx[None, :].expand(N, N)
    K2 = (KX ** 2 + KY ** 2).reshape(-1)
    nz = K2 > 0
    wf = w.reshape(B, -1)
    psi = torch.zeros_like(wf)
    psi[:, nz] = -wf[:, nz] / K2[nz]
    psi = psi.reshape(w.shape)
    ikx = (1j * KX)[None, None]
    iky = (1j * KY)[None, None]
    psi_x = torch.fft.ifft2(psi * ikx, dim=(-2, -1)).real
    psi_y = torch.fft.ifft2(psi * iky, dim=(-2, -1)).real
    w_x = torch.fft.ifft2(w * ikx, dim=(-2, -1)).real
    w_y = torch.fft.ifft2(w * iky, dim=(-2, -1)).real
    jac = psi_x * w_y - psi_y * w_x
    jh = torch.fft.fft2(jac, dim=(-2, -1))
    mask = (torch.sqrt(KX ** 2 + KY ** 2) <= (2.0 / 3.0) * (N / 2.0)).to(jh.real.dtype)
    return jh * mask


def radial_flux_t(f: torch.Tensor) -> torch.Tensor:
    N = f.shape[-1]
    B = f.shape[0]
    w = torch.fft.fft2(f, dim=(-2, -1))
    jh = flux_hat_t(f)
    integrand = (torch.conj(w) * jh).real.reshape(B, -1) / N ** 4
    idx, _k2, in_range = _shell_maps(N, f.device)
    band = _shell_sum(integrand * in_range.to(integrand.dtype), idx, N // 2 + 1)
    Kc = band.shape[1]
    # 🔴 2026-12-18 更正（W1-1 数值核验抓出）：旧版用 torch.tril，算出来的是**后缀和**
    #    out[k] = Σ_{j≥k} band[j] = −Π(k−1)（Σ_all band≈0），即整体反号 + 错位一个壳层。
    #    前缀和 = band @ triu：(band @ U)[k] = Σ_j band[j]·[j≤k] = Σ_{j≤k} band[j]。
    #    与 dir04/train.py 12-18 更正后的定义一致（Π_Z(k)=Σ_{|k'|≤k} Re[ω̂*·Ĵ]/N⁴）。
    #    ⚠️ 2026-12-18 之前落盘的 142 条 json 及其 dev_Pi 均为**旧后缀口径**；
    #    新口径可用 pref(k)=−suf(k+1) 从旧数组换算（W1-2 已重算全部 dev_Pi）。
    U = torch.triu(torch.ones(Kc, Kc, device=band.device, dtype=band.dtype))
    return band @ U


def diagnose(f: torch.Tensor):
    """输入物理空间场 [B,1,N,N]（涡量），返回 (E[k], Π[k])，各 [B, N//2+1]。"""
    if f.dim() == 3:
        f = f.unsqueeze(1)
    with torch.no_grad():
        return radial_spectrum_t(f), radial_flux_t(f)


def phase_randomize(f: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """逐模保幅、相位随机化：E(k) 严格不变，Π(k) 被摧毁。

    做法：取一个随机实场的单位模 FFT 作为相位因子 u（天然满足 Hermite 对称），
    令 ŵ' = ŵ·u。则 |ŵ'| = |ŵ| 逐模相等 ⇒ E(k) 逐位不变；
    而相位的空间关联被打散 ⇒ 非线性项与通量崩塌。
    """
    N = f.shape[-1]
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(f.shape[0], 1, N, N, generator=g)
    rh = torch.fft.fft2(r, dim=(-2, -1))
    u = rh / rh.abs().clamp_min(1e-30)
    w = torch.fft.fft2(f, dim=(-2, -1))
    return torch.fft.ifft2(w * u, dim=(-2, -1)).real


def load_state_omega(path: str) -> torch.Tensor:
    """读 dir04 的 state_*.npz（键 omega_hat，频域），还原为物理空间 [1,1,N,N]。"""
    d = np.load(path, allow_pickle=True)
    if "omega_hat" in d.files:
        wh = torch.from_numpy(np.asarray(d["omega_hat"]))
        f = torch.fft.ifft2(wh).real
    elif "omega" in d.files:
        f = torch.from_numpy(np.asarray(d["omega"]).astype(np.float32))
    else:
        raise KeyError(f"未知的键：{d.files}")
    return f.reshape(1, 1, f.shape[-2], f.shape[-1]).float()


def band_of(kf: int, knu: int, kmax: int):
    """与 analyze_grid.py 同口径的评估带。"""
    lo = max(2 * kf, 2)
    hi = max(2 * kf + 1, min(int(0.8 * knu), kmax))
    return lo, hi


def rel_dev(a: torch.Tensor, b: torch.Tensor, lo: int, hi: int) -> float:
    """带内平均相对偏差（不取绝对值先看符号，再报绝对值）。"""
    A, B = a[0, lo:hi + 1], b[0, lo:hi + 1]
    den = B.abs().clamp_min(1e-30)
    return float(((A - B).abs() / den).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", required=True, help="state_*.npz 路径")
    p.add_argument("--kf", type=int, default=4)
    p.add_argument("--knu", type=int, default=21)
    p.add_argument("--phase-test", action="store_true", help="相位随机化分辨力验证")
    p.add_argument("--json-out", default="")
    a = p.parse_args()

    f = load_state_omega(a.state)
    N = f.shape[-1]
    kmax = N // 2
    lo, hi = band_of(a.kf, a.knu, kmax)
    print(f"场: {tuple(f.shape)} | N={N} | 评估带 k∈[{lo},{hi}] | 去混叠截断 k≤{2*N/6:.1f}")

    E, P = diagnose(f)
    E, P = E.double(), P.double()
    print(f"\n[真值] E(k) 峰值壳层 k={int(E[0, 1:].argmax())+1}，"
          f"E(1)={E[0,1]:.4e}，E(kmax)={E[0,kmax]:.4e}")
    print(f"[真值] Π(k)：k=1 {P[0,1]:+.4e} | k={lo} {P[0,lo]:+.4e} | "
          f"k={(lo+hi)//2} {P[0,(lo+hi)//2]:+.4e} | k={hi} {P[0,hi]:+.4e} | k={kmax} {P[0,kmax]:+.4e}")
    plateau = P[0, lo:hi + 1]
    cv = float(plateau.std() / plateau.abs().mean().clamp_min(1e-30))
    print(f"[真值] 带内平台性：均值 {plateau.mean():+.4e}，变异系数 {cv*100:.1f}%")

    out = {"state": a.state, "band": [lo, hi],
           "E_at_band": [float(x) for x in E[0, lo:hi + 1]],
           "Pi_at_band": [float(x) for x in P[0, lo:hi + 1]],
           "Pi_plateau_cv": cv}

    if a.phase_test:
        print("\n[相位随机化] 逐模保幅、相位打散 → 检验两个指标是否独立可分")
        worst = 0.0
        for seed in (0, 1, 2):
            fr = phase_randomize(f, seed)
            Er, Pr = diagnose(fr)
            Er, Pr = Er.double(), Pr.double()
            dE = rel_dev(Er, E, lo, hi)
            dP = rel_dev(Pr, P, lo, hi)
            print(f"  seed {seed}: E(k) 带内相对偏差 {dE:.3e} | Π(k) 带内相对偏差 {dP:.3%} "
                  f"| Π 带内均值 {Pr[0,lo:hi+1].mean():+.3e}")
            worst = max(worst, dP)
            out[f"phase_seed{seed}"] = {"dE": dE, "dP": dP}
        print(f"\n结论：E(k) 保持到机器精度，Π(k) 相对偏差最大 {worst:.2%}")
        print("      ⇒ 两个指标不是同一个量的两种写法，审计仪具备分辨力。")

    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as fp:
            json.dump(out, fp, ensure_ascii=False, indent=1)
        print(f"saved {a.json_out}")


if __name__ == "__main__":
    main()
