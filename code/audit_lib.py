import json
from pathlib import Path
import numpy as np

import spectral_audit as SA


def _arr(x):
    return np.asarray(x, dtype=float)


def _find_audit(d, variant):
    # 一个 gate/audit 列表可能有多个 checkpoint（如 pv2 的 fixed_k0 与 late），
    # 也可能没有（max_steps_verified < 评估点）。
    # 优先匹配同 variant，否则退回首个条目。
    audit = d.get("audit") or []
    if not audit:
        return None
    if variant:
        for a in audit:
            if a.get("variant") == variant:
                return a
    return audit[0]


def load_summary(path, variant=None):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    a = _find_audit(d, variant)
    if a is None:
        return None
    arm = d.get("arm")
    if not arm:
        arm = Path(path).resolve().parent.name
    return {
        "arm": arm,
        "dev_E": a.get("dev_E"),
        "dev_Pi": a.get("dev_Pi"),
        "rmse_field": a.get("rmse_field"),
        "r_Pi": a.get("r_Pi"),
        "A_Pi": a.get("A_Pi"),
        "piZ_pred_mean": a.get("piZ_pred_mean"),
        "piZ_true_mean": a.get("piZ_true_mean"),
        "c_E": a.get("c_E"),
        "c_Pi": a.get("c_Pi"),
        "sign_consistency_Pi": a.get("sign_consistency_Pi"),
        "sign_diagnostics": a.get("sign_diagnostics"),
        "band": a.get("band"),
    }


def _sigma_E(spec_true, spec_pred):
    # 2-3 档：在 pred spectrum 的 压缩区（中间 32 壳）上的逐壳对数比散布。
    t = _arr(spec_true)
    p = _arr(spec_pred)
    lo, hi = 8, 40
    m = (p[lo:hi] > 0) & (t[lo:hi] > 0)
    if m.sum() < 8:
        return float("nan")
    q = p[lo:hi][m] / t[lo:hi][m]
    if (q <= 0).any():
        return float("nan")
    return float(np.std(np.log10(q)))


def _sigma_Pi(pi_true, pi_pred, band):
    # 3-3 档：在带内逐壳上的 确定性误差散布。
    # 未归一化的 逐壳偏差不可比，故用带内 RMS 残差归一化。
    # 这是 「与 Π_true 的 乖离能量」不是波压。
    t = _arr(pi_true)
    p = _arr(pi_pred)
    lo, hi = int(band[0]), int(band[1]) + 1
    d = p[lo:hi] - t[lo:hi]
    denom = np.sqrt(np.mean(t[lo:hi] ** 2)) + 1e-30
    return float(np.sqrt(np.mean(d ** 2)) / denom)


def _cooc_sign(pi_true, pi_pred, band):
    t = _arr(pi_true)
    p = _arr(pi_pred)
    lo, hi = int(band[0]), int(band[1]) + 1
    t = t[lo:hi]
    p = p[lo:hi]
    return float(np.mean(np.sign(p) == np.sign(t)))


def _c_flux(pi_true, pi_pred, band):
    # 只在 band 上求和；不使用 band 外壳。
    t = _arr(pi_true)
    p = _arr(pi_pred)
    lo, hi = int(band[0]), int(band[1]) + 1
    ts = t[lo:hi].sum()
    ps = p[lo:hi].sum()
    if abs(ts) < 1e-30:
        return float("nan")
    return float(ps / ts)


def _r(pi_true, pi_pred, band):
    # 经典通量形状相关：带内的 Pearson r（只利用形状）。
    t = _arr(pi_true)
    p = _arr(pi_pred)
    lo, hi = int(band[0]), int(band[1]) + 1
    t, p = t[lo:hi], p[lo:hi]
    if np.std(t) < 1e-30 or np.std(p) < 1e-30:
        return float("nan")
    return float(np.corrcoef(t, p)[0, 1])


def metric_block(pi_true, pi_pred, band=(10, 16)):
    return {
        "dev_Pi": SA.dev_Pi(_arr(pi_true), _arr(pi_pred)),
        "r_Pi": _r(pi_true, pi_pred, band),
        "A_Pi": _c_flux(pi_true, pi_pred, band),
        "sigma_Pi": _sigma_Pi(pi_true, pi_pred, band),
        "sign_consistency_Pi": _cooc_sign(pi_true, pi_pred, band),
        "band": [int(band[0]), int(band[1])],
    }
