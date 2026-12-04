"""nanovna_dev.py -- NanoVNA (text-shell firmware: NanoVNA-F 1.x, -H, -H4) driver and analysis.

Protocol (answers end with the prompt 'ch> '):
  version / info                 identity
  scan f1 f2 n 7                 one fresh sweep: 'freq re11 im11 re21 im21' per point   (-H, -H4, DiSlord)
  sweep f1 f2 n  + wait one sweep, then  frequencies / data 0 / data 1                    (NanoVNA-F 1.x: no 'scan')
  pause / resume
The calibration done on the device (CAL menu, SAVE, cal on) is applied to both.
Wider sweeps than the firmware allows (101 / 301 / 401 points) are measured in segments on one grid.
"""
import math, threading, time
import numpy as np


class NanoError(RuntimeError):
    pass


def find_port():
    from serial.tools import list_ports
    c = [p.device for p in list_ports.comports()
         if "0483:5740" in (p.hwid or "").upper() or "STM" in (p.description or "") or "NanoVNA" in (p.description or "")]
    if not c:
        raise NanoError("no NanoVNA found: pick its COM port")
    return c[0]


class NanoVNA:
    def __init__(self, port=None, seg=301, settle=None, log=print):
        import serial
        self.log = log
        port = port or find_port()
        self.ser = serial.Serial(port, 115200, timeout=0.05, write_timeout=2)
        self.lock = threading.Lock()
        self.seg, self.settle, self.proto = max(11, int(seg)), settle, "scan"
        self.last_s21 = None
        time.sleep(0.2); self.ser.reset_input_buffer()
        self._cmd("")
        self.version = " ".join(self._cmd("version")).strip()
        self.kind = "NanoVNA " + " ".join(l.strip() for l in self._cmd("info")[:1])
        self.port = port

    def _cmd(self, line, timeout=15.0):
        with self.lock:
            self.ser.reset_input_buffer()
            self.ser.write((line + "\r").encode())
            buf, t0 = b"", time.time()
            while not buf.endswith(b"ch> "):
                c = self.ser.read(4096)
                if c:
                    buf += c
                elif time.time() - t0 > timeout:
                    raise NanoError(f"no prompt after '{line}' (is this a NanoVNA with the text shell?)")
            lines = buf.decode(errors="replace").replace("\r", "").split("\n")
            if lines and lines[0].strip() == line.strip():
                lines = lines[1:]
            return [l for l in lines if not l.startswith("ch>")]

    def raw(self, line):
        return "\n".join(self._cmd(line))

    def _scan(self, f1, f2, n):
        rows = []
        for l in self._cmd(f"scan {int(round(f1))} {int(round(f2))} {n} 7", timeout=60):
            p = l.split()
            if len(p) >= 5:
                try:
                    rows.append([float(x) for x in p[:5]])
                except ValueError:
                    pass
        if len(rows) != n:
            raise NanoError(f"scan returned {len(rows)} points instead of {n}")
        return np.array(rows)

    def _text(self, f1, f2, n):
        self._cmd("resume")
        self._cmd(f"sweep {int(round(f1))} {int(round(f2))} {n}")
        if self.settle is None:
            self.settle = 1.5 * 0.0035 * n + 0.3          # NanoVNA-F: about 3.5 ms per point, with margin
            self.log(f"NanoVNA: waiting {self.settle:.2f} s per sweep (no 'scan' in this firmware)")
        time.sleep(self.settle)
        self._cmd("pause")
        fr = [float(l.split()[0]) for l in self._cmd("frequencies") if l.strip()]
        num = lambda out: [complex(float(a), float(b)) for a, b in (l.split()[:2] for l in out if len(l.split()) >= 2)]
        s11, s21 = num(self._cmd("data 0")), num(self._cmd("data 1"))
        if not (len(fr) == len(s11) == len(s21) == n):
            raise NanoError(f"sweep returned {len(fr)}/{len(s11)}/{len(s21)} points instead of {n}")
        return np.c_[fr, np.real(s11), np.imag(s11), np.real(s21), np.imag(s21)]

    def sweep(self, fmin, fmax, points):
        """one sweep on the grid linspace(fmin, fmax, points): returns (f, S11); S21 in self.last_s21"""
        f = np.linspace(fmin, fmax, int(points))
        parts, k = [], 0
        while k < f.size:
            m = min(self.seg, f.size - k)
            if m == 1:
                k -= 1; m = 2; parts[-1] = parts[-1][:-1]
            if self.proto == "scan":
                try:
                    parts.append(self._scan(f[k], f[k + m - 1], m))
                except NanoError as ex:
                    if parts:
                        raise
                    self.proto = "text"
                    self.log(f"NanoVNA: 'scan' not available ({ex}); using sweep / frequencies / data 0 / data 1")
            if self.proto == "text":
                parts.append(self._text(f[k], f[k + m - 1], m))
            k += m
        a = np.vstack(parts)
        self.last_s21 = a[:, 3] + 1j * a[:, 4]
        return a[:, 0], a[:, 1] + 1j * a[:, 2]

    def set_bandwidth(self, hz):
        """IF bandwidth: 'bandwidth <Hz>' on -H/-H4 (DiSlord) firmware; returns the device's answer.  Firmware without
        the command answers '<cmd>?' -- then use averaging instead."""
        ans = " ".join(self._cmd(f"bandwidth {int(round(hz))}")).strip()
        if not ans:
            ans = " ".join(self._cmd("bandwidth")).strip()
        return ans or "no answer"

    def close(self):
        try:
            self._cmd("resume")
        except Exception:
            pass
        try:
            self.ser.close()
        except Exception:
            pass


def _rolling_median(x, w):
    w = max(3, int(w) | 1); h = w // 2
    p = np.pad(x, h, mode="edge")
    v = np.lib.stride_tricks.sliding_window_view(p, w)
    return np.median(v, axis=1)


def _parabola(y, k):
    if 0 < k < len(y) - 1:
        y0, y1, y2 = y[k - 1], y[k], y[k + 1]; den = y0 - 2 * y1 + y2
        if abs(den) > 1e-15:
            d = float(np.clip(0.5 * (y0 - y2) / den, -1, 1))
            return d, y1 - 0.25 * (y0 - y2) * d
    return 0.0, y[k]


def analyse(f, s11):
    """antenna dip (min |S11|, parabolic), R and X at the dip, -10 dB band, SAW notch (narrow deviation
    from the smooth dip: |S11| minus a 1 MHz running median, if it stands out from the noise)"""
    m = np.abs(s11); db = 20 * np.log10(m + 1e-12)
    k = int(np.argmin(db)); d, v = _parabola(db, k)
    df = f[1] - f[0] if f.size > 1 else 1.0
    f_dip = f[k] + d * df
    G = s11[k]; Z = 50 * (1 + G) / (1 - G + 1e-15)
    below = db < -10
    if below[k]:
        i = k
        while i > 0 and below[i - 1]:
            i -= 1
        j = k
        while j < f.size - 1 and below[j + 1]:
            j += 1
        bw10 = f[j] - f[i]
    else:
        bw10 = 0.0
    f_saw = float("nan")
    w = int(round(1e6 / df)) if df > 0 else 0
    if 5 <= w < f.size:
        r = m - _rolling_median(m, w)
        mad = np.median(np.abs(r - np.median(r))) + 1e-12
        q = int(np.argmax(np.abs(r)))
        if abs(r[q]) > 6 * 1.4826 * mad:
            f_saw = float(f[q] + _parabola(np.abs(r), q)[0] * df)
    return dict(f_dip=float(f_dip), s11_dB=float(v), R=float(Z.real), X=float(Z.imag), bw10=float(bw10), f_saw=f_saw)


def analyse_scatter(f, s21, ref):
    """tag's own scattered field |S21 - S21_ref|: resonance (parabolic), peak level, Q from the -3 dB width"""
    db = 20 * np.log10(np.abs(s21 - ref) + 1e-12)
    k = int(np.argmax(db)); d, pk = _parabola(db, k)
    df = f[1] - f[0] if f.size > 1 else 1.0
    f_res = f[k] + d * df
    h = pk - 3.0; i = k; j = k
    while i > 0 and db[i] > h:
        i -= 1
    while j < f.size - 1 and db[j] > h:
        j += 1
    Q = float("nan")
    if db[i] <= h and db[j] <= h and i < k < j:
        fl = np.interp(h, [db[i], db[i + 1]], [f[i], f[i + 1]]) if db[i + 1] != db[i] else f[i]
        fh = np.interp(h, [db[j], db[j - 1]], [f[j], f[j - 1]]) if db[j - 1] != db[j] else f[j]
        if fh > fl:
            Q = float(f_res / (fh - fl))
    return dict(f_res=float(f_res), peak_dB=float(pk), Q=Q)


# ---------------------------------------------------------------- resonance, time gate
def lorentz_fit(ff, p, f0, Q, A, c=0.0, span=2.5):
    """least-squares Lorentzian on |r|^2:  p = A / (1 + (2 Q (f - f0) / f0)^2) + c  over f0 +- span half-power widths
    (Levenberg-Marquardt, numerical Jacobian on scaled parameters).  Returns (f0, Q, A, c) or None."""
    fw = f0 / Q
    sel = np.abs(ff - f0) < span * fw
    if sel.sum() < 6:
        return None
    x, y = ff[sel], p[sel]
    sc = np.array([A, fw, Q, A])                                         # scale of each parameter
    th = np.array([A, f0, Q, c]) / sc

    def model(t):
        a, f_, q, c_ = t * sc
        return a / (1 + (2 * q * (x - f_) / f_) ** 2) + c_
    lam = 1e-3; r0 = y - model(th); e0 = float(r0 @ r0)
    for _ in range(40):
        J = np.empty((x.size, 4))
        for j in range(4):
            d = np.zeros(4); d[j] = 1e-6
            J[:, j] = (model(th + d) - model(th - d)) / 2e-6
        H = J.T @ J; g = J.T @ r0
        try:
            step = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), g)
        except np.linalg.LinAlgError:
            return None
        tn = th + step; rn = y - model(tn); en = float(rn @ rn)
        if en < e0:
            th, r0, lam = tn, rn, lam * 0.3
            if e0 - en < 1e-12 * e0:
                e0 = en; break
            e0 = en
        else:
            lam *= 10
            if lam > 1e8:
                break
    a, f_, q, c_ = th * sc
    if not (a > 0 and q > 0 and abs(f_ - f0) < 2 * fw):
        return None
    return float(f_), float(q), float(a), float(c_)


def analyse_res(f, z, f1=None, f2=None, npk=2):
    """Resonances in the window f1..f2 of a complex trace z (S11 wired, S21 link, S21 - reference).
    The smooth background (complex parabola through the outer 15 % of the window on each side) is
    subtracted; the residual |r| is a Lorentzian peak per resonance.  For each of up to npk peaks (strongest
    first, then sorted by frequency): centre f and loaded Q from a Lorentzian fit of |r|^2 (start values from the
    peak and its half-power width; parabola / half-power width kept if the fit fails), level in dB, and an
    unloaded-Q estimate Q0 = QL (1 + k), k = d / (2 - d), d = |r| / |background| at resonance: valid for a
    reflection resonator on the cable (wired), assuming it is under-coupled; not meaningful through an antenna.
    Returns list of dict(f, Q, Q0, dB, fit) and the background-free trace in dB (for plotting)."""
    m = np.ones(f.size, bool)
    if f1 is not None:
        m &= f >= f1
    if f2 is not None:
        m &= f <= f2
    ff, zz = f[m], z[m]
    if ff.size < 9:
        return [], ff, np.full(ff.size, np.nan)
    k = max(3, int(0.15 * ff.size))
    ix = np.r_[0:k, ff.size - k:ff.size]
    u = (ff - ff.mean()) / (np.ptp(ff) or 1.0)
    A = np.c_[np.ones(ix.size), u[ix], u[ix] ** 2]
    cr = np.linalg.lstsq(A, zz[ix].real, rcond=None)[0]; ci = np.linalg.lstsq(A, zz[ix].imag, rcond=None)[0]
    Af = np.c_[np.ones(ff.size), u, u ** 2]
    bg = Af @ cr + 1j * (Af @ ci)
    r = np.abs(zz - bg); p = r ** 2
    df = ff[1] - ff[0]
    # a resonance must stand 10 dB above the typical residual and 6 MAD above its scatter (a control tag without
    # chip then gives no resonance instead of a noise spike)
    noise = max(10 * np.median(p), np.median(p) + 6 * 1.4826 * np.median(np.abs(p - np.median(p)))) + 1e-30
    out, mask = [], np.ones(ff.size, bool)
    for _ in range(npk + 6):
        if len(out) >= npk:
            break
        q = np.where(mask, p, -np.inf); i = int(np.argmax(q))
        if not np.isfinite(q[i]) or p[i] <= noise:
            break
        d, pk = _parabola(p, i)
        h = 0.5 * pk; a = i; b = i
        while a > 0 and p[a] > h:
            a -= 1
        while b < ff.size - 1 and p[b] > h:
            b += 1
        Q = float("nan")
        if b - a < 3:                                                    # one-bin spike: noise, not a resonance
            mask[max(0, i - 2):i + 3] = False
            continue
        if p[a] <= h and p[b] <= h:
            fl = np.interp(h, [p[a], p[a + 1]], [ff[a], ff[a + 1]]); fh = np.interp(h, [p[b], p[b - 1]], [ff[b], ff[b - 1]])
            if fh > fl:
                Q = float((ff[i] + d * df) / (fh - fl))
        fc, A, fit = float(ff[i] + d * df), pk, False
        if math.isfinite(Q):
            L = lorentz_fit(ff, p, fc, Q, pk, float(np.median(p)))
            if L:
                fc, Q, A, _ = L; fit = True
        dd = math.sqrt(max(A, 0)) / (abs(np.interp(fc, ff, np.abs(bg))) + 1e-30)
        Q0 = Q * (1 + dd / (2 - dd)) if (math.isfinite(Q) and dd < 1.999) else float("nan")
        out.append(dict(f=fc, Q=Q, Q0=Q0, dB=float(10 * np.log10(max(A, 1e-30))), fit=fit))
        w = max(3, (b - a) * 2)                                          # mask +-2 half-power widths around it
        mask[max(0, i - w):i + w + 1] = False
    out.sort(key=lambda o: o["f"])
    return out, ff, 20 * np.log10(r + 1e-12)


def gate(f, z, t1, t2, beta=6.0):
    """Time gate on a frequency sweep (what a VNA time-domain gate does): Kaiser window, inverse FFT
    (band-pass, complex), keep t1..t2 (s) with short cosine edges, FFT back and divide by the gated window
    (so the window slope does not pull the peak).  The antenna answers in tens of ns (Q 40 at 433 MHz:
    tau = Q / (pi f) = 29 ns); a SAW rings for microseconds, so a gate starting well after the antenna
    ring-down keeps the SAW alone.  Time resolution ~ 1.5 / span, alias-free range 1 / step.
    Returns dict(t, h_dB) for the plot, f_gate (strongest gated peak), f_gate2 (second strongest), gate_dB (gate energy / total), tau (s) and Q_ring = pi f tau
    from the envelope decay in the gate."""
    n = f.size; df = f[1] - f[0]
    nfft = 1 << int(math.ceil(math.log2(4 * n)))
    w = np.kaiser(n, beta)
    h = np.fft.ifft(z * w, nfft); hw = np.fft.ifft(w.astype(complex), nfft)
    t = np.arange(nfft) / (nfft * df)
    g = ((t >= t1) & (t <= t2)).astype(float)
    edge = max(2, int(0.05 * (t2 - t1) * nfft * df))
    i1, i2 = np.searchsorted(t, t1), np.searchsorted(t, t2)
    if i2 - i1 > 2 * edge:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, edge))
        g[i1:i1 + edge] = ramp; g[i2 - edge:i2] = ramp[::-1]
    G = np.fft.fft(h * g)[:n]; Gw = np.fft.fft(hw * g)[:n]
    tr = np.abs(G / np.where(np.abs(Gw) > 1e-6 * np.abs(Gw).max(), Gw, np.inf))
    k = int(np.argmax(tr[n // 20: n - n // 20])) + n // 20
    d, _ = _parabola(tr, k)
    e_all = float(np.sum(np.abs(h) ** 2)) + 1e-30; e_g = float(np.sum(np.abs(h * g) ** 2))
    tau = float("nan")
    sel = np.where(g > 0.99)[0]
    if sel.size > 8:
        y = np.log(np.abs(h[sel]) + 1e-30); fl = float(np.median(np.log(np.abs(h[nfft // 2:]) + 1e-30)))
        ok = y > fl + 2.0                                                # above the noise floor
        if ok.sum() > 5:
            b = np.polyfit(t[sel][ok], y[ok], 1)[0]
            tau = -1.0 / b if b < 0 else float("nan")
    fg = float(f[k] + d * df)
    fg2 = float("nan")                                                   # second resonance in the gated spectrum
    wbin = max(3, int(3.0 / max(t2 - t1, 1e-9) / df))
    q = tr.copy(); q[:n // 20] = 0; q[n - n // 20:] = 0; q[max(0, k - wbin):k + wbin + 1] = 0
    k2 = int(np.argmax(q))
    if q[k2] > 0.05 * tr[k] and 0 < k2 < n - 1:
        fg2 = float(f[k2] + _parabola(tr, k2)[0] * df)
    tmax = min(t[-1], 3 * t2)
    keep = t <= tmax; step = max(1, int(keep.sum() / 600))
    return dict(t=(t[keep][::step] * 1e6).round(4).tolist(), h_dB=(20 * np.log10(np.abs(h[keep][::step]) + 1e-15)).round(2).tolist(),
                f_gate=fg, f_gate2=fg2, gate_dB=10 * math.log10(e_g / e_all + 1e-30), tau=tau, Q_ring=math.pi * f[k] * tau if math.isfinite(tau) else float("nan"))


# ================================================================ Anritsu VectorStar, complex fit
def list_visa():
    """VISA resources NI-VISA sees (empty list without pyvisa / NI-VISA)"""
    try:
        import pyvisa
        return list(pyvisa.ResourceManager().list_resources())
    except Exception:
        return []


class AnritsuVNA:
    """Anritsu VectorStar (MS4647B ...) over NI-VISA / pyvisa; the instrument's own calibration is used.
    Hold + single trigger (:SENS1:HOLD:FUNC HOLD, :TRIG:SING) as in the VectorStar manual; complex S11 by
    :CALC1:DATA:SDAT?.  More points than MAX are swept in chunks on one grid."""
    kind = "Anritsu VectorStar"; MAX = 20001

    def __init__(self, resource, log=print, **_):
        import pyvisa
        self.log = log; self.rm = pyvisa.ResourceManager(); self.v = self.rm.open_resource(resource)
        self.v.timeout = 600000; self.v.read_termination = "\n"; self.v.write_termination = "\n"
        self.port = resource; self.version = self.v.query("*IDN?").strip(); self.last_s21 = None
        for c in (":FORM:DATA ASC", ":CALC1:PAR:COUN 1", ":CALC1:PAR1:DEF S11", ":CALC1:PAR1:SEL", ":SENS1:HOLD:FUNC HOLD"):
            self.v.write(c)

    def _one(self, f0, f1, n):
        self.v.write(f":SENS1:FREQ:STAR {f0:.0f}"); self.v.write(f":SENS1:FREQ:STOP {f1:.0f}"); self.v.write(f":SENS1:SWE:POIN {n}")
        self.v.write(":TRIG:SING"); self.v.query("*OPC?")
        d = np.array([float(x) for x in self.v.query(":CALC1:DATA:SDAT?").split(",")])
        try:
            f = np.array([float(x) for x in self.v.query(":SENS1:FREQ:DATA?").split(",")])
        except Exception:
            f = np.linspace(f0, f1, n)
        return f[:n], (d[0::2] + 1j * d[1::2])[:n]

    def sweep(self, fmin, fmax, points):
        fg = np.linspace(fmin, fmax, int(points)); F, S = [], []
        for i in range(0, fg.size, self.MAX):
            c = fg[i:i + self.MAX]; f, s = self._one(c[0], c[-1] if c.size > 1 else c[0] + 1, max(2, c.size))
            F.append(f[:c.size]); S.append(s[:c.size])
        self.last_s21 = None
        return np.concatenate(F), np.concatenate(S)

    def set_average(self, n):
        if n <= 1:
            self.v.write(":SENS1:AVER OFF"); return "averaging off"
        self.v.write(f":SENS1:AVER:COUN {int(n)}"); self.v.write(":SENS1:AVER ON"); return f"averaging {int(n)}"

    def set_bandwidth(self, hz):
        self.v.write(f":SENS1:BAND {float(hz):g}"); return self.v.query(":SENS1:BAND?").strip()

    def raw(self, line):
        return self.v.query(line).strip() if line.strip().endswith("?") else (self.v.write(line), "sent")[1]

    def close(self):
        try:
            self.v.close()
        except Exception:
            pass


def saw_resonances(f, z, f1=None, f2=None, npk=2):
    """SAW one-port: the npk strongest resonances in [f1, f2], each fitted with the complex single-pole model
    S = b0 + b1 x + b2 x^2 + c / (1 + 2j Q (f - f0) / f0) (variable projection; quartz_fit.fit_resonance).
    Same output as analyse_res: list of dict(f, Q, Q0, dB, fit), f, residual dB."""
    import quartz_fit as QF
    w = np.ones(f.size, bool)
    if f1:
        w &= f >= f1
    if f2:
        w &= f <= f2
    ff, zz = f[w], z[w]
    if ff.size < 30:
        return [], ff, np.full(ff.size, np.nan)
    span = ff[-1] - ff[0]
    x = (ff - ff.mean()) / (span or 1.0)
    bg = np.polyval(np.polyfit(x, zz.real, 3), x) + 1j * np.polyval(np.polyfit(x, zz.imag, 3), x)
    rdb = 20 * np.log10(np.abs(zz - bg) + 1e-12)
    peaks, _ = QF.find_modes(ff, zz, n_max=npk + 3, min_snr=8, seg_hz=min(20e6, span / 2), excl_hz=min(8e6, span / 6))
    peaks = QF.confirm_modes(ff, zz, peaks, half_hz=min(6e6, span / 4), min_Q=30, min_snr=8)
    peaks = sorted(sorted(peaks, key=lambda p: -p["snr"])[:npk], key=lambda p: p["f"]); out = []
    for pk in peaks:
        h = max(4 * pk["f"] / pk["Q"], 20 * (ff[1] - ff[0])); ww = (ff > pk["f"] - h) & (ff < pk["f"] + h)
        r = QF.fit_resonance(ff[ww], zz[ww], pk["f"], pk["Q"])
        df = ff[1] - ff[0]
        if r.get("ok") and r["Q"] < 1e5 and r["f0"] / r["Q"] >= 3 * df and r["snr"] >= 15:   # >= 3 points per linewidth, not noise
            rho = r["rho"]                                    # circle diameter / baseline: unloaded Q if under-coupled
            Q0 = r["Q"] * (1 + rho / (2 - rho)) if rho < 1.999 else float("nan")
            out.append(dict(f=r["f0"], Q=r["Q"], Q0=Q0, dB=r["depth_dB"], fit=True, snr=r["snr"], sf0=r["sf0"]))
    return out, ff, rdb
