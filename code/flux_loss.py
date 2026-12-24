# -*- coding: utf-8 -*-
"""P3 通量损失修复实验：把 Π(k) 直接写进训练目标，看地板能不能被压下去。

设计要点（与 09 号 P3 预注册一致）
----------------------------------
1) 损失 = MSE + λ · L_flux，L_flux 与 dev_Pi **同一个函数式**：
       L_flux = mean_{k∈band} | <Π_pred>_batch(k) - <Π_true>_batch(k) | / |<Π_true>_batch(k)|
   先对 batch 的 Π 取平均再算相对偏差，与审计时"先平均谱、再算带内相对偏差"
   的口径完全一致。这样"训练目标"与"评价指标"是同一个量，任何下降都不能被
   辩称为"优化了别的东西"。

2) λ=0 时**完全不计算**通量项（不是乘 0），保证 λ=0 臂与既有 6000 步基线逐位同源。

3) 判据三结局（预注册，不得事后改）：
   甲 同时修好   ：dev_Pi 降到 ≤ 0.10，且 dev_E ≤ 0.20，且 rmse 不劣于基线 1.15×
   乙 硬权衡     ：dev_Pi 显著降（≥50%）但 dev_E 或 rmse 明显坏（>1.5×）
   丙 修不动     ：全网格 dev_Pi 最优值 ≥ 0.20，且无发散
   （发散也算一种结局，但要单列，见 --divergence 记录）

不改动 audit_lib.py / spectral_audit.py / train_dose.py —— 24h 队列的子进程
仍在 import 它们，改一个字就会让在跑的臂与后续臂口径不一致。

为什么必须 unroll
-----------------
实测（probe_lambda_star.py + 夜跑曲线）表明：训练好的基线臂**单步** Π 保真度已达
98–99%（L_flux ≈ 0.011），而 40 步自我推演后 dev_Pi 到 45%。且增长是**几何**的
（1.8% → 45%，而非随机复合预测的 √40×1.8% ≈ 11%），说明每步偏置同号、系统性累积。
⇒ 只在一步上加通量损失几乎没有头寸；损失必须看到复合，即 unroll k 步后再比 Π。
本模块的 --unroll k 就是这一条；k=1 保留为「负对照」。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_lib as AL
import spectral_audit as SA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("NATURE4_DATA", os.path.join(ROOT, "data"))
WIN = {"R1": "win_state_R1_N256_ntr40_nte40_sv51_fs20_gap12650_bi10000.npz",
       "R2": "win_state_R2_N256_ntr40_nte40_sv51_fs20_gap12650_bi10000.npz",
       # R3：第三个参考态（12-16 重定：k_force=6.0, alpha=0.05），缩减版（ntr12/nte12/gap3000）。
       # 用途是检验 ρ 指数律与三次泛函律的普适性，不是参与 λ 选靶。
       "R3": "win_state_R3_N256_ntr12_nte12_sv51_fs20_gap3000_bi2000.npz",
       # P1-1：N=128 跨分辨率有限敏感性数据（12-19 新建；参数同 R2，缩减版窗口）
       "R2_N128": "win_state_R2_N128_ntr12_nte12_sv51_fs20_gap3000_bi2000.npz"}
CACHE = os.environ.get("NATURE4_CACHE", os.path.join(ROOT, "cache"))
# R3 的 kf 12-16 从 3 改为 6（v1/v2 选参失败，第三次选参 k_f=6.0/α=0.05 ⇒ band_of(6,21,128)=[12,16]）
KF = {"R1": 4, "R2": 5, "R3": 6, "R2_N128": 5}
# 各数据集的 k_ν；默认沿用 21，可用 --knu 覆盖（P1-1 的标定优先）
KNU = {"R1": 21, "R2": 21, "R3": 21, "R2_N128": 21}


# ---------------- 通量项 ----------------

def flux_pair(yh: torch.Tensor, y: torch.Tensor, lo: int, hi: int):
    """一次算 pred 与 true 的 Π，返回 (loss, 诊断 dict)。

    合并成一次批量调用（2B 个场一起过 FFT），比两次调用省一半 kernel 启动开销。
    """
    B = yh.shape[0]
    both = torch.cat([yh, y], 0)                       # [2B,1,N,N]
    P = SA.radial_flux_t(both)                         # [2B, K]
    Pp, Pt = P[:B], P[B:]
    bp = Pp[:, lo:hi + 1].mean(0)
    bt = Pt[:, lo:hi + 1].mean(0)
    den = bt.abs().clamp_min(1e-30)
    loss = ((bp - bt).abs() / den).mean()
    with torch.no_grad():
        diag = {"flux_bp": float(bp.abs().mean()), "flux_bt": float(bt.abs().mean()),
                "flux_min_rel": float(den.min() / den.max())}
    return loss, diag


# ---------------- 训练 ----------------

def make_batch_seq(tr, B, rng, k=1):
    """返回 (x_t, [x_{t+1}, ..., x_{t+k}])。

    为什么必须返回**整段**而不是只返回 x_{t+k}：
    若只监督复合结果，模型可以学出「每调用一次前进 k 帧」的算子（每步 MSE 本来
    就有无穷多等价解），审计按每步 1 帧推演时就会以 k 倍速度演化 → 场完全脱相。
    实测证据：k=2 只监督复合时，final_mse 0.018（基线 0.002 的 9 倍）、
    amp_ratio 仅 1.03–1.18（幅度正常）但 rmse 达场标准差的 2 倍（相位全丢）。
    """
    W, T = tr.shape[0], tr.shape[1]
    wi = rng.integers(0, W, B)
    ti = rng.integers(0, T - k, B)
    x = torch.from_numpy(tr[wi, ti]).unsqueeze(1).to(AL.DEV)
    seq = np.stack([tr[wi, ti + j + 1] for j in range(k)], 1)      # [B,k,N,N]
    ys = torch.from_numpy(seq).unsqueeze(2).to(AL.DEV)             # [B,k,1,N,N]
    return x, ys


def flux_split_pair(yh: torch.Tensor, y: torch.Tensor, lo: int, hi: int):
    """把通量偏差拆成两个可独立加权的通道：偏置（幅度）+ 散布（形状）。

    动机（28 号 §3）：原 flux_pair 的 loss = mean_k |ΔΠ_k|/|Π_k| 同时管两件事，
    所以 λ 一动两个通道同时变，只能沿一条弧走：
        λ 0.001→0.1：bias 0.570→0.005（塌 124×），scatter 0.062→0.188（涨 3×）
        dev_Pi 因而在 λ=0.03 取内点极小 0.131。
    若把两者分开加权，理论上可同时压低 ⇒ 有一个现成的、可测的"前沿是否可破"问题。

    定义（都取对数，量纲一致、对小偏差近似为相对误差）：
        m̂   = Σ_k Π_pred(k) / Σ_k Π_true(k)      带内总量比（幅度）
        r_k = Π_pred(k)/Π_true(k)
        L_b = (log m̂)²                            只惩罚整体幅度错
        L_s = mean_k ( log r_k − log m̂ )²         只惩罚逐壳错位（与幅度无关）

    注意 L_s 已对 log m̂ 去均值，所以两项正交：改幅度不动 L_s，改形状不动 L_b。
    """
    B = yh.shape[0]
    both = torch.cat([yh, y], 0)
    P = SA.radial_flux_t(both)
    Pp, Pt = P[:B], P[B:]
    bp = Pp[:, lo:hi + 1].mean(0)
    bt = Pt[:, lo:hi + 1].mean(0)
    # 带内总量比（用绝对值之和，避免正负相消）
    num = bp.abs().sum().clamp_min(1e-30)
    den = bt.abs().sum().clamp_min(1e-30)
    mhat = (num / den).clamp_min(1e-6)
    log_m = torch.log(mhat)
    l_b = log_m ** 2
    r = (bp.abs() + 1e-30) / (bt.abs() + 1e-30)
    log_r = torch.log(r.clamp_min(1e-6))
    l_s = ((log_r - log_m) ** 2).mean()
    with torch.no_grad():
        diag = {"split_m": float(mhat), "split_bias": float(abs(float(mhat) - 1)),
                "split_scatter": float(((log_r - log_m) ** 2).mean() ** 0.5)}
    return l_b, l_s, diag


def train_flux(kind, tr, scale, lam=0.0, steps=6000, batch=8, lr=1e-3, seed=0,
               log_every=500, log=print, width=32, modes=12, norm="",
               kf=4, flux_every=1, unroll=1, ckpt=True,
               lam_bias=0.0, lam_shape=0.0, knu=21):
    """λ=0 走纯 MSE 分支（与基线逐位同源）；λ>0 每 flux_every 步加一次通量项。

    unroll=k：模型自我推演 k 步，用第 k 步的预测场算通量损失。这一步是必须的，
    因为单步 Π 已 98% 正确，失效全部来自复合。

    ckpt：k>1 时对每一步做梯度检查点。实测 k=4/batch8 无检查点时峰值 3277 MiB，
    叠上桌面与其它进程会把 6GB 卡拖进 WDDM 分页（5.4 s/step），必须开。
    """
    import torch.utils.checkpoint as CP

    N = tr.shape[-1]
    lo, hi = SA.band_of(kf, knu, N // 2)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = AL.build(kind, width, modes, norm).to(AL.DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    use_ckpt = bool(ckpt) and unroll > 1

    mse_hist, flux_hist = [], []
    t0 = time.time()
    diverged_at = None

    for step in range(1, steps + 1):
        x, ys = make_batch_seq(tr, batch, rng, k=unroll)
        x, ys = x / scale, ys / scale
        opt.zero_grad(set_to_none=True)
        yh = x
        mse_acc = 0.0
        for j in range(unroll):
            yh = CP.checkpoint(model, yh, use_reentrant=False) if use_ckpt else model(yh)
            mse_acc = mse_acc + F.mse_loss(yh, ys[:, j])
        mse = mse_acc / unroll
        y_last = ys[:, -1]

        if lam > 0 and (step % flux_every == 0):
            fl, _fdiag = flux_pair(yh, y_last, lo, hi)
            loss = mse + lam * fl
        elif (lam_bias > 0 or lam_shape > 0) and (step % flux_every == 0):
            lb, ls, _sdiag = flux_split_pair(yh, y_last, lo, hi)
            loss = mse + lam_bias * lb + lam_shape * ls
            fl = lb.detach() + ls.detach()      # 记录用（不参与加权）
        else:
            fl, loss = torch.zeros((), device=mse.device), mse

        if not torch.isfinite(loss):
            diverged_at = step
            log(f"    ⚠️ step {step} loss 非有限（mse={float(mse):.4g} flux={float(fl):.4g}），中止")
            break

        loss.backward()
        opt.step()
        sched.step()

        mse_hist.append(float(mse))
        if (lam > 0 or lam_bias > 0 or lam_shape > 0) and (step % flux_every == 0):
            flux_hist.append(float(fl))

        if step % log_every == 0:
            el = time.time() - t0
            tail_m = float(np.mean(mse_hist[-log_every:]))
            tail_f = float(np.mean(flux_hist[-min(log_every, len(flux_hist)):])) if flux_hist else float("nan")
            extra = f" | flux {tail_f:.4f}" if flux_hist else " | flux —"
            log(f"    step {step}/{steps} | mse {tail_m:.5f}{extra} | "
                f"{el/step*1000:.0f} ms/step | 已用 {el/60:.1f} min")

    w = min(20, max(1, len(mse_hist) // 3))
    info = {"final_loss": float(np.mean(mse_hist[-w:])) if mse_hist else float("nan"),
            "first_loss": float(np.mean(mse_hist[:w])) if mse_hist else float("nan"),
            "final_mse": float(np.mean(mse_hist[-w:])) if mse_hist else float("nan"),
            "final_flux": float(np.mean(flux_hist[-w:])) if flux_hist else None,
            "first_flux": float(np.mean(flux_hist[:w])) if flux_hist else None,
            "flux_curve": flux_hist[::max(1, len(flux_hist) // 40)],
            "mse_curve": mse_hist[::max(1, len(mse_hist) // 40)],
            "completed_steps": len(mse_hist),
            "ms_per_step": (time.time() - t0) / max(1, len(mse_hist)) * 1000,
            "peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else -1,
            "diverged_at": diverged_at,
            "unroll": unroll,
            "ckpt": use_ckpt,
            "wall_s": time.time() - t0}
    return model, info


# ---------------- 审计（在 audit_lib.audit 之上补符号保真度 M9） ----------------

def sign_consistency(P_pred, P_true, lo, hi):
    """带内逐壳 sign 一致率：dev_Pi 用 |差|，会把"少输运"与"反向输运"混在一起。"""
    a = np.sign(np.asarray(P_pred)[lo:hi + 1])
    b = np.sign(np.asarray(P_true)[lo:hi + 1])
    return float(np.mean(a == b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=["R1", "R2", "R3", "R2_N128"])
    ap.add_argument("--kind", required=True, choices=["fno", "cnn"])
    ap.add_argument("--knu", type=int, default=None,
                    help="实际标定的 k_ν；不传则用 KNU[ds]（默认 21）")
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--lam_bias", type=float, default=0.0,
                    help="只压带内总量比（幅度）的权重；与 --lam 互斥，见 flux_split_pair")
    ap.add_argument("--lam_shape", type=float, default=0.0,
                    help="只压逐壳错位（形状）的权重；与 --lam 互斥")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--modes", type=int, default=12)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--norm", default="", choices=["", "group"])
    ap.add_argument("--flux_every", type=int, default=1)
    ap.add_argument("--unroll", type=int, default=1, help="自我推演步数，>1 才能看到复合失效")
    ap.add_argument("--ckpt", type=int, default=1, help="unroll>1 时开梯度检查点（省显存）")
    ap.add_argument("--no-audit", action="store_true", help="只训不审计（计时/显存探针用）")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results"))
    ap.add_argument("--smoke", action="store_true", help="只跑 60 步做冒烟自检")
    a = ap.parse_args()

    if a.smoke:
        a.steps = 60

    os.makedirs(a.outdir, exist_ok=True)
    jp = os.path.join(a.outdir, a.tag + ".json")
    if os.path.exists(jp) and not a.smoke:
        print(f"已存在，跳过：{jp}")
        return

    kf = KF[a.ds]
    knu = int(a.knu) if a.knu is not None else int(KNU[a.ds])
    tr, te = AL.load_windows(os.path.join(DATA, WIN[a.ds]), cache_dir=CACHE)
    scale = float(np.float32(tr.std()))
    N = tr.shape[-1]
    lo, hi = SA.band_of(kf, knu, N // 2)
    print(f"{a.tag} | {a.ds} {a.kind} lam={a.lam} steps={a.steps} seed={a.seed} "
          f"band=[{lo},{hi}] (k_nu={knu}) scale={scale:.4f} "
          f"flux_every={a.flux_every} unroll={a.unroll}", flush=True)

    if a.lam > 0 and (a.lam_bias > 0 or a.lam_shape > 0):
        raise SystemExit("--lam 与 --lam_bias/--lam_shape 互斥，只能选一种通量项")

    model, info = train_flux(a.kind, tr, scale, lam=a.lam, steps=a.steps, seed=a.seed,
                             width=a.width, modes=a.modes, norm=a.norm, kf=kf,
                             flux_every=a.flux_every, unroll=a.unroll,
                             ckpt=bool(a.ckpt),
                             lam_bias=a.lam_bias, lam_shape=a.lam_shape,
                             knu=knu)
    info["lam_bias"] = a.lam_bias
    info["lam_shape"] = a.lam_shape

    if a.smoke:
        print("冒烟结束", json.dumps({k: v for k, v in info.items()
                                     if not isinstance(v, list)}, ensure_ascii=False))
        return

    if a.no_audit:
        json.dump({"arm": a.tag, "kind": a.kind, "dataset": a.ds, "lam": a.lam,
                   **info}, open(jp, "w"), indent=1)
        print(f"计时探针 {a.tag} | {info['ms_per_step']:.0f} ms/step | "
              f"峰值 {info['peak_mem_mb']:.0f} MiB | mse {info['first_loss']:.5f} → "
              f"{info['final_mse']:.5f} | unroll={a.unroll} ckpt={info['ckpt']}", flush=True)
        return

    aud = AL.audit(model, te, scale, kf=kf, knu=knu)
    aud["sign_consistency"] = sign_consistency(aud["Pi_pred"], aud["Pi_true"], lo, hi)
    rec = {"arm": a.tag, "kind": a.kind, "dataset": a.ds, "seed": a.seed, "lam": a.lam,
           "knu": knu, "band": [lo, hi],
           "scale": scale, "steps": a.steps, "modes": a.modes, "width": a.width,
           "norm": a.norm, "flux_every": a.flux_every,
           **info, **aud}
    json.dump(rec, open(jp, "w"), indent=1)
    torch.save(model.state_dict(), jp.replace(".json", ".pt"))
    print(f"完成 {a.tag} | dev_E {aud['dev_E']:.3f} dev_Pi {aud['dev_Pi']:.3f} "
          f"sign {aud['sign_consistency']:.2f} rmse {aud['rmse_field']:.3f} "
          f"| 墙钟 {info['wall_s']/60:.1f} min", flush=True)
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
