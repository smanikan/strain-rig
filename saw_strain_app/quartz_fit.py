"""Resonance fitting on complex reflection data.
Model in a window:  S(f) = b0 + b1 x + b2 x^2 + c / (1 + 2j Q (f - f0) / f0),  x = f - f_centre  (complex b, c)
The baseline and c are linear and solved exactly for every (f0, Q) (variable projection); f0 and log Q are fitted.
Returned: f0 (Hz), Q, rho = |c / b0| (resonance-circle diameter relative to the baseline), Fano phase, depth (dB at the
centre), amplitude |c|, residual rms, and a 1-sigma f0 uncertainty from the Jacobian."""
import numpy as np
from scipy.optimize import least_squares


def _design(f, fc, f0, Q):
    x = (f - fc) / 1e6
    return np.c_[np.ones_like(f), x, x * x, 1.0 / (1 + 2j * Q * (f - f0) / f0)]


def _vp(f, y, fc, f0, Q):
    M = _design(f, fc, f0, Q); c = np.linalg.lstsq(M, y, rcond=None)[0]; return c, M @ c - y


def fit_resonance(f, S, f_guess=None, Q_guess=None):
    f = np.asarray(f, float); S = np.asarray(S, complex); fc = 0.5 * (f[0] + f[-1]); span = f[-1] - f[0]
    if f_guess is None:
        # largest deviation from a smooth complex background
        x = (f - fc) / span; B = np.polyval(np.polyfit(x, S.real, 2), x) + 1j * np.polyval(np.polyfit(x, S.imag, 2), x)
        f_guess = f[int(np.argmax(abs(S - B)))]
    Qs = [Q_guess] if Q_guess else []
    Qs += [q for q in (300, 1000, 3000, 8000, 20000) if f_guess / q < 2 * span]
    best = None
    for Q0 in Qs:
        fun = lambda p: (lambda r: np.r_[r.real, r.imag])(_vp(f, S, fc, p[0] * 1e6, np.exp(p[1]))[1])
        try:
            o = least_squares(fun, [f_guess / 1e6, np.log(Q0)], x_scale=[f_guess / Q0 / 1e6, 0.3],
                              bounds=([f[0] / 1e6, np.log(30)], [f[-1] / 1e6, np.log(2e5)]))
        except Exception:
            continue
        if best is None or o.cost < best.cost: best = o
    if best is None:
        return dict(ok=False)
    f0, Q = best.x[0] * 1e6, float(np.exp(best.x[1])); c, r = _vp(f, S, fc, f0, Q)
    rms = float(np.sqrt(np.mean(abs(r) ** 2))); dof = max(1, 2 * len(f) - 8)
    try:
        J = best.jac; cov = np.linalg.inv(J.T @ J) * (2 * best.cost / dof); sf0 = float(np.sqrt(cov[0, 0]) * 1e6)
    except Exception:
        sf0 = float("nan")
    base = c[0] + c[1] * (f0 - fc) / 1e6 + c[2] * ((f0 - fc) / 1e6) ** 2
    rho = abs(c[3] / base); depth = 20 * np.log10(abs(base + c[3]) / abs(base))
    snr = abs(c[3]) / max(rms, 1e-12)
    return dict(ok=bool(snr > 5 and f[0] < f0 < f[-1]), f0=float(f0), Q=Q, rho=float(rho), phase_deg=float(np.degrees(np.angle(c[3] / base))),
                depth_dB=float(depth), amp=float(abs(c[3])), base_dB=float(20 * np.log10(abs(base))), rms=rms, snr=float(snr), sf0=sf0)


def find_modes(f, S, n_max=6, min_snr=8.0, seg_hz=20e6, rel=0.05, excl_hz=8e6):
    """resonances in a wide sweep: deviation from a piecewise smooth complex background, peaks above min_snr x noise and
    above rel x the strongest one, at least excl_hz apart (suppresses the background-fit ripple next to a strong mode)"""
    f = np.asarray(f, float); S = np.asarray(S, complex); dev = np.zeros(len(f))
    edges = np.arange(f[0], f[-1] + seg_hz, seg_hz)
    for a, b in zip(edges[:-1], edges[1:]):
        w = (f >= a - seg_hz / 4) & (f < b + seg_hz / 4); core = (f >= a) & (f < b)
        if w.sum() < 10: continue
        x = (f[w] - f[w].mean()) / seg_hz; B = np.polyval(np.polyfit(x, S[w].real, 3), x) + 1j * np.polyval(np.polyfit(x, S[w].imag, 3), x)
        d = np.zeros(len(f)); d[w] = abs(S[w] - B); dev[core] = d[core]
    noise = 1.4826 * np.median(abs(np.diff(S))) / np.sqrt(2)
    peaks = []; order = np.argsort(dev)[::-1]; taken = np.zeros(len(f), bool)
    top = dev[order[0]] if len(order) else 0.0
    for i in order:
        if dev[i] < max(min_snr * noise, rel * top) or len(peaks) >= n_max: break
        if taken[i]: continue
        peaks.append(dict(f=float(f[i]), dev=float(dev[i]), snr=float(dev[i] / noise)))
        taken[(f > f[i] - excl_hz) & (f < f[i] + excl_hz)] = True
    return sorted(peaks, key=lambda p: p["f"]), float(noise)


def confirm_modes(f, S, peaks, half_hz=6e6, min_Q=100.0, min_snr=20.0):
    """fit each candidate in a window; keep real resonances (fitted centre near the candidate, Q and SNR above the floors),
    one per resonance (candidates converging on the same centre are merged, best SNR kept)"""
    f = np.asarray(f, float); out = []
    for pk in peaks:
        w = (f > pk["f"] - half_hz) & (f < pk["f"] + half_hz)
        if w.sum() < 12: continue
        r = fit_resonance(f[w], S[w], pk["f"])
        if r.get("ok") and abs(r["f0"] - pk["f"]) < 2e6 and r["Q"] >= min_Q and r["snr"] >= min_snr:
            out.append(dict(pk, f=r["f0"], Q=r["Q"], snr=r["snr"]))
    out.sort(key=lambda p: -p["snr"]); kept = []
    for p in out:
        if all(abs(p["f"] - q["f"]) > max(1e6, 2 * p["f"] / p["Q"]) for q in kept): kept.append(p)
    return sorted(kept, key=lambda p: p["f"])
