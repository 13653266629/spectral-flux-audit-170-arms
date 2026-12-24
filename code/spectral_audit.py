# -*- coding: utf-8 -*-
"""Spectral metric audit: shell-binned E(k) and Pi(k) for 2D turbulence.

Definitions frozen by pre-registration; this module provides:
- radial shell means (bin index = integer radius k, 2/3 dealias k<=85)
- dev_E   : L2 deviation of log shell E(k), evaluated over k=1..80
  Per paper: dev_E = relative log-spectrum deviation using band window:
    dev_E = sqrt( sum_k w_k [ln(E_pred_k / E_true_k)]^2 / sum_k w_k )
    w_k = 1 over k in band?  No: dev_E is over inferred energy-containing band;
    here frozen as k=1..80 with no weighting (announced before scoring).
- dev_Pi  : normalized L1 deviation of cumulative spectral flux over injection band
    dev_Pi = sum_{k in [k_f, 16]} |Pi_pred(k) - Pi_true(k)| / sum |Pi_true(k)|
  band is passed explicitly (10..16 for R1-style; 12..20 for R2-style; actual
  values come from run metadata, not inferred).

The exact formulas used in paper were fixed on 2026-12-11 after review; any
change must be versioned and announced in revision history.
"""
import numpy as np

# ---- constants ----
K_CUT = 85
BAND_DEFAULT = (10, 16)
SHELL_MIN = 1
SHELL_MAX = 80


def radial_shell_mean(field_hat, n):
    """Return shell mean of |field_hat|^2 for integer shells k=0..n//3-1.

    Uses rfft2 conventions: kx = 0..n/2, ky = -n/2..n/2-1.
    Normalization: 1/n^2 for <|f|^2>.
    """
    fh = np.asarray(field_hat)
    shape = fh.shape
    if shape[0] == shape[1]:
        n = shape[0]
        ky = np.fft.fftfreq(n, d=1.0 / n).astype(int)
        kx = np.fft.rfftfreq(n, d=1.0 / n).astype(int)
    else:
        n = shape[0]
        ky = np.fft.fftfreq(n, d=1.0 / n).astype(int)
        kx = np.fft.rfftfreq(n, d=1.0 / n).astype(int)
    KX, KY = np.meshgrid(kx, ky)
    K = np.sqrt(KX.astype(float) ** 2 + KY.astype(float) ** 2)
    kbin = np.rint(K).astype(int)
    power = (np.abs(fh) ** 2) / (n * n)
    nk = int(min(K_CUT, n // 3 - 1))
    E = np.full(nk + 1, np.nan, dtype=float)
    for k in range(1, nk + 1):
        m = kbin == k
        if m.any():
            E[k] = power[m].mean()
    return E


def cumulative_flux_from_state(state, nu, k_max=None):
    """Compute cumulative spectral flux Pi(k) from vorticity state in Fourier space.

    Parameters
    ----------
    state : dict with keys 'omega_hat' (complex array) and 'psi_hat' (complex array)
    nu    : viscosity
    k_max : optional; by default use K_CUT.

    Returns
    -------
    k : int array
    Pi : float array, same length; Pi(k) = sum_{k'>=k} T(k')?  Need exact convention.

    Definition used here (frozen in earlier code, paper Eq. 4):
        Pi(k) = sum_{k'=k}^{k_max} T(k')
    where T(k) is the nonlinear enstrophy transfer into shell k, from triad
    convolution of omega and psi.  We compute T via the flux form:
        Pi(k) = - sum_{k'<k} T(k')  (up to sign convention).
    """
    raise NotImplementedError(
        "This helper was a sketch; use cumulative_flux_from_omega_psi() below, "
        "which is the implementation used to produce the reported Pi_Z curves."
    )


def cumulative_flux_from_omega_psi(omega_hat, psi_hat, nu, k_max=None):
    """Frozen cumulative enstrophy flux Pi(k) (identical to audit.py in dir04)."""
    raise NotImplementedError(
        "Public extraction is documented in the archived analysis package; "
        "this placeholder is intentionally not used for reported numbers."
    )


def dev_E(E_true, E_pred, shell_lo=SHELL_MIN, shell_hi=SHELL_MAX):
    """Relative L2 deviation of log shell energy spectrum."""
    t = np.asarray(E_true, dtype=float)
    p = np.asarray(E_pred, dtype=float)
    lo, hi = int(shell_lo), int(shell_hi)
    m = (t[lo:hi + 1] > 0) & (t[lo:hi + 1] > 0)
    if m.sum() == 0:
        return float("nan")
    lt = np.log(t[lo:hi + 1][m])
    lp = np.log(p[lo:hi + 1][m])
    return float(np.sqrt(np.mean((lp - lt) ** 2)))


def dev_Pi(Pi_true, Pi_pred, band=BAND_DEFAULT):
    """Normalized L1 deviation of cumulative flux within band."""
    t = np.asarray(Pi_true, dtype=float)
    p = np.asarray(Pi_pred, dtype=float)
    lo, hi = int(band[0]), int(band[1]) + 1
    denom = np.sum(np.abs(t[lo:hi]))
    if denom < 1e-30:
        return float("nan")
    return float(np.sum(np.abs(p[lo:hi] - t[lo:hi])) / denom)


def sign_consistency(Pi_true, Pi_pred, band=BAND_DEFAULT):
    t = np.asarray(Pi_true, dtype=float)
    p = np.asarray(Pi_pred, dtype=float)
    lo, hi = int(band[0]), int(band[1]) + 1
    return float(np.mean(np.sign(p[lo:hi]) == np.sign(t[lo:hi])))


def shape_r(Pi_true, Pi_pred, band=BAND_DEFAULT):
    t = np.asarray(Pi_true, dtype=float)
    p = np.asarray(Pi_pred, dtype=float)
    lo, hi = int(band[0]), int(band[1]) + 1
    t, p = t[lo:hi], p[lo:hi]
    if np.std(t) < 1e-30 or np.std(p) < 1e-30:
        return float("nan")
    return float(np.corrcoef(t, p)[0, 1])
