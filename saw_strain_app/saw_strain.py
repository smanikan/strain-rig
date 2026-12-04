"""SAW strain monitor -- browser GUI for a SAW resonator read by a vector network analyzer (Anritsu VectorStar over VISA,
or NanoVNA over serial), with the GRBL strain stage and a temperature reading.

  python saw_strain.py            ->  http://localhost:8076   (numpy, scipy, pyserial; pyvisa for the Anritsu; matplotlib for final.png)

Sweeps run continuously; every sweep is tagged with the strain at its own time (from the stage position record) and
with the program state.  Runs: runs/<name>/sweeps/sweep_<t>.csv (f, re, im[, s21_re, s21_im]), track.csv, events.csv,
meta.json, reference_s21.csv, final.png.  'Simulated stage' needs no stage hardware.
"""
import os, sys, csv, json, time, math, bisect, threading, argparse, urllib.parse, urllib.request
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nanovna_dev as V
import analysis as A
from stage import Grbl, SimGrbl, StageError, list_ports

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")


TRACK_COLS = ["t_s", "f_dip_Hz", "S11_dB", "R_ohm", "X_ohm", "bw10_Hz", "f_saw_Hz", "S21_dip_dB", "gain_dBi", "f_res_Hz",
              "scatter_peak_dB", "Q", "strain_pct", "X_mm", "Y_mm", "state", "step", "target_pct", "leg", "cycle", "rev", "rev_phase",
              "f_r1_Hz", "Q_r1", "r1_dB", "f_r2_Hz", "Q_r2", "r2_dB", "f_gate_Hz", "f_gate2_Hz", "gate_dB", "Q_ring",
              "temp_C", "cond", "cond_value", "Q0_r1", "Q0_r2", "de_sweep_pct"]
CI = {c: i for i, c in enumerate(TRACK_COLS)}


def nz(v):
    return None if (isinstance(v, float) and not math.isfinite(v)) else v


def parse_bands(txt):
    """'432-436, 686-690' (MHz) -> [(432e6, 436e6), (686e6, 690e6)]"""
    out = []
    for part in str(txt or "").replace(";", ",").split(","):
        q = [x for x in part.replace("–", "-").split("-") if x.strip()]
        if len(q) == 2:
            a, b = sorted((float(q[0]) * 1e6, float(q[1]) * 1e6))
            out.append((a, b))
    return out


def clean(o):
    """NaN / inf are not JSON: send them as null"""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.generic):
        return clean(o.item())
    return o


def cell(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.10g}"
    return str(v).replace(",", ";")


# ---------------------------------------------------------------- temperature
class Temp:
    """temperature for every sweep: 'none', 'manual' (typed value), 'app' (the camera reading of the ERS display in
    the VNA temperature app, polled over HTTP), 'sim' (a simulated chuck: every set-point step draws a RANDOM heating
    (or cooling) rate, a random settling time constant and a random overshoot from the ranges in self.simp; the
    reading carries white noise and a slow random wander)"""
    SIMP = dict(heat_min=2.0, heat_max=10.0, cool_min=1.0, cool_max=4.0, tau_min=20.0, tau_max=90.0,
                over_max=1.5, noise=0.02, wander=0.05)

    def __init__(self, log):
        self.log = log; self.mode = "none"; self.url = "http://127.0.0.1:8050/api/status"
        self.hist = []; self.status = ""; self.sp = 25.0; self.sim_T0 = 25.0; self.sim_t = time.time()
        self.simp = dict(self.SIMP); self.rng = np.random.default_rng()
        self.stp = dict(rate=0.0, tau=30.0, over=0.0, t_ramp=0.0, Tb=25.0)
        self.wph = self.rng.uniform(0, 2 * np.pi, 3); self.wper = self.rng.uniform(300, 1500, 3)
        threading.Thread(target=self._poll, daemon=True).start()

    def set_sim(self, p):
        """ranges of the simulated chuck (°C/min, s, °C); used from the next set-point step"""
        for k in self.SIMP:
            if p.get(k) not in (None, ""):
                self.simp[k] = abs(float(p[k]))
        P = self.simp
        for a, b in (("heat_min", "heat_max"), ("cool_min", "cool_max"), ("tau_min", "tau_max")):
            if P[a] > P[b]:
                P[a], P[b] = P[b], P[a]
        P["heat_min"] = max(P["heat_min"], 0.01); P["cool_min"] = max(P["cool_min"], 0.01); P["tau_min"] = max(P["tau_min"], 1.0)

    def _draw(self, T0, sp, t):
        """new set-point step: random rate (°C/min), settling tau (s), overshoot (°C) for this step"""
        P, r = self.simp, self.rng; up = sp >= T0
        rate = r.uniform(P["heat_min"], P["heat_max"]) if up else r.uniform(P["cool_min"], P["cool_max"])
        tau = r.uniform(P["tau_min"], P["tau_max"]); over = r.uniform(0, P["over_max"]) * min(1.0, abs(sp - T0) / 10.0)
        band = min(abs(sp - T0), max(rate / 60.0 * tau, 3 * over, 2.0))   # the controller leaves the full-power ramp this far from sp
        t_ramp = (abs(sp - T0) - band) / (rate / 60.0)
        self.stp = dict(rate=rate, tau=tau, over=over, t_ramp=t_ramp, Tb=sp - np.sign(sp - T0) * band, up=up)
        self.sim_T0, self.sim_t, self.sp = T0, t, sp
        self.status = (f"simulated: {'heating' if up else 'cooling'} {rate:.1f} °C/min, settling τ {tau:.0f} s, "
                       f"overshoot {over:.2f} °C (random per step)")
        self.log(self.status + f" -> {sp:g} °C")

    def _clean(self, t):
        """chuck temperature without noise: linear ramp at the step's rate, then a damped approach with overshoot"""
        S = self.stp; dt = max(0.0, t - self.sim_t)
        if dt < S["t_ramp"]:
            return self.sim_T0 + np.sign(self.sp - self.sim_T0) * S["rate"] / 60.0 * dt
        u = dt - S["t_ramp"]; d0 = S["Tb"] - self.sp
        if S["over"] <= 1e-6 or abs(d0) < 1e-9:
            return self.sp + d0 * math.exp(-u / S["tau"])
        z = -math.log(min(0.95, S["over"] / abs(d0)))          # overshoot ratio = exp(-pi a / w)
        a = 1.0 / S["tau"]; w = math.pi * a / max(z, 1e-3)       # envelope time constant = the step's tau
        return self.sp + d0 * math.exp(-a * u) * (math.cos(w * u) + a / w * math.sin(w * u))

    def set(self, mode=None, value=None, url=None):
        if url:
            self.url = url.strip()
        if mode:
            self.mode = mode; self.hist = []
            self.status = {"none": "no temperature", "manual": "typed value", "app": "polling " + self.url,
                           "sim": "simulated chuck (random heating rate per step)"}.get(mode, mode)
        if value not in (None, ""):
            v = float(value)
            if self.mode == "manual":
                self.hist.append((time.time(), v))
            elif self.mode == "sim":
                now = time.time(); self._draw(self._clean(now), v, now)

    def _poll(self):
        while True:
            time.sleep(2.0)
            if self.mode != "app":
                continue
            try:
                j = json.loads(urllib.request.urlopen(self.url, timeout=2).read().decode())
                c = j.get("cam") or {}
                if c.get("value") is not None and str(c.get("status", "")).startswith("accepted"):
                    v = float(c["value"])
                    if not self.hist or self.hist[-1][1] != v or time.time() - self.hist[-1][0] > 10:
                        self.hist = (self.hist + [(time.time(), v)])[-5000:]
                    self.status = f"camera {v:.2f} °C at {c.get('time')}"
                else:
                    self.status = f"camera: {c.get('status') or 'off'}"
            except Exception as e:
                self.status = f"temperature app not reachable ({e.__class__.__name__})"

    def at(self, t):
        if self.mode == "sim":
            P = self.simp
            wander = P["wander"] * float(np.mean(np.sin(2 * np.pi * t / self.wper + self.wph))) * 1.7
            return self._clean(t) + wander + P["noise"] * float(self.rng.standard_normal())
        if self.mode == "manual":
            return self.hist[-1][1] if self.hist else None
        if self.mode == "app" and self.hist:
            if t - self.hist[-1][0] > 60:                       # stale: the camera stopped reading
                return None
            a = np.array(self.hist)
            return float(np.interp(t, a[:, 0], a[:, 1]))
        return None


# ---------------------------------------------------------------- strain stage
class Stage:
    def __init__(self, log):
        self.log = log; self.dev = None; self.moving = False
        # scale: real travel of a grip in mm for 1 mm commanded (1 if the controller is right, 10 if 1 mm commanded moves 1 cm)
        self.cfg = dict(L0=20.0, feed=60.0, sx=-1.0, sy=1.0, x0=None, y0=None, max_strain=150.0, scale=1.0)
        self._settings = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.json")
        try:
            saved = json.load(open(self._settings))
            for k in ("L0", "feed", "sx", "sy", "max_strain", "scale"):
                if isinstance(saved.get(k), (int, float)) and (k in ("sx", "sy") or saved[k] > 0):
                    self.cfg[k] = float(saved[k])
        except Exception:
            pass

    def connect(self, port, simulate):
        self.close()
        self.dev = SimGrbl(log=self.log) if simulate else Grbl(port, 115200, log=self.log)

    def close(self):
        if self.dev:
            self.dev.close(); self.dev = None

    def strain_of(self, x, y):
        c = self.cfg
        if c["x0"] is None or not c["L0"]:
            return None
        return (c["sx"] * (x - c["x0"]) + c["sy"] * (y - c["y0"])) * c["scale"] / c["L0"] * 100.0

    def xy(self, e):
        c = self.cfg; d = e / 100.0 * c["L0"]
        return c["x0"] + c["sx"] * d / 2.0 / c["scale"], c["y0"] + c["sy"] * d / 2.0 / c["scale"]

    def at(self, t):
        """strain, X, Y at time t from the position record (status reports 10 per second)"""
        if not self.dev:
            return None, None, None
        h = list(self.dev.hist)[-20000:]
        if len(h) < 2:
            p = self.dev.pos; return self.strain_of(p[0], p[1]), p[0], p[1]
        a = np.array(h)
        x = float(np.interp(t, a[:, 0], a[:, 1])); y = float(np.interp(t, a[:, 0], a[:, 2]))
        return self.strain_of(x, y), x, y

    def at_many(self, ts):
        """strain at many times from one copy of the position record (the simulator reads the strain during a sweep)"""
        ts = np.asarray(ts, float)
        if not self.dev:
            return np.zeros(ts.size)
        h = list(self.dev.hist)[-20000:]
        if len(h) < 2:
            p = self.dev.pos; return np.full(ts.size, self.strain_of(p[0], p[1]) or 0.0)
        a = np.array(h)
        return np.array([self.strain_of(x, y) or 0.0 for x, y in zip(np.interp(ts, a[:, 0], a[:, 1]), np.interp(ts, a[:, 0], a[:, 2]))])

    def goto(self, e, stop_evt=None):
        c = self.cfg
        if not self.dev:
            raise StageError("stage not connected")
        if c["x0"] is None:
            raise StageError("set zero strain first")
        if abs(e) > c["max_strain"]:
            raise StageError(f"{e:.2f} % exceeds the strain limit {c['max_strain']} %")
        x, y = self.xy(e); self.moving = True
        try:
            self.dev.move_xy(x, y, c["feed"] / c["scale"], stop_evt)
        finally:
            self.moving = False

    def status(self):
        if not self.dev:
            return dict(connected=False, cfg=self.cfg)
        p = self.dev.pos
        e = self.strain_of(p[0], p[1])
        return dict(connected=True, state=self.dev.state, pos=[round(v * self.cfg["scale"], 4) for v in p], moving=self.moving,
                    strain=None if e is None else round(e, 4), cfg=self.cfg, sim=isinstance(self.dev, SimGrbl),
                    gs={k: v for k, v in getattr(self.dev, "gs", {}).items() if k in (100, 101, 110, 111, 120, 121)})


# ---------------------------------------------------------------- rolling-tyre profile
def roll_knots(p):
    """Innerliner strain over one turn (time-scaled), as (t, strain %) points.
    shape 'smooth' (default): inflation strain plus three Gaussian bumps -- valley at the patch entry, peak in the
      patch, valley at the exit -- sampled with 'npts' points over the contact region (1.5 patch lengths either side
      of its centre); the rest of the turn is a hold at the inflation strain.
    shape 'lines': the 7-point straight-line profile.
    shape 'custom': 'custom' text with lines 'position in turn (0-1), strain change (%)', e.g. from a measured or
      simulated innerliner signal; resampled to 'npts' points over the whole turn and added to the inflation strain."""
    T = float(p["period"]); w = float(p["contact"]) / 100.0 * T
    base = float(p["base"]); tc = 0.5 * T
    shape = p.get("shape", "smooth"); n = max(7, int(float(p.get("npts") or 60)))
    if shape == "lines":
        pk = base + float(p["peak"]); v1 = base + float(p["valley_in"]); v2 = base + float(p["valley_out"])
        k = [(0.0, base), (tc - 0.75 * w, base), (tc - 0.5 * w, v1), (tc, pk), (tc + 0.5 * w, v2), (tc + 0.75 * w, base), (T, base)]
    elif shape == "custom":
        rows = []
        for ln in str(p.get("custom", "")).replace(";", "\n").splitlines():
            q = [x for x in ln.replace(",", " ").replace("\t", " ").split() if x]
            if len(q) >= 2:
                try:
                    rows.append((float(q[0]), float(q[1])))
                except ValueError:
                    pass                                   # header line
        if len(rows) < 2:
            raise ValueError("custom profile: give at least two lines 'position (0-1), strain change (%)'")
        rows.sort()
        ph = np.array([r[0] for r in rows]); de = np.array([r[1] for r in rows])
        if ph.max() > 1.0 + 1e-9:                          # positions given in degrees or %: scale to 0-1
            ph = ph / (360.0 if ph.max() > 100 else 100.0)
        nzi = np.where(np.abs(de) > 1e-9)[0]
        if nzi.size and (nzi[0] > 0 or nzi[-1] < len(de) - 1):
            # points where the profile changes: from the last zero before the event to the first zero after it
            a0 = ph[max(nzi[0] - 1, 0)]; a1 = ph[min(nzi[-1] + 1, len(ph) - 1)]
            x = np.linspace(a0, a1, n)
            x = np.r_[([0.0] if a0 > 0 else []), x, ([1.0] if a1 < 1 else [])]
        else:
            x = np.linspace(0.0, 1.0, n)
        y = np.interp(x, ph, de, period=1.0)               # the turn is periodic
        y[-1] = y[0] if x[-1] == 1.0 and x[0] == 0.0 else y[-1]
        k = [(float(a * T), float(base + b)) for a, b in zip(x, y)]
    else:
        sv, sp = w / 6.0, w / 4.0
        cs = [(tc - 0.5 * w, sv), (tc, sp), (tc + 0.5 * w, sv)]
        G = lambda t: [math.exp(-0.5 * ((t - c) / s_) ** 2) for c, s_ in cs]
        # the three bumps overlap: choose their amplitudes so the curve passes exactly through the set values
        want = [float(p["valley_in"]), float(p["peak"]), float(p["valley_out"])]
        A = np.linalg.solve(np.array([G(c) for c, _ in cs]), np.array(want))
        f = lambda t: base + float(np.dot(A, G(t)))
        a, b = max(0.0, tc - 1.5 * w), min(T, tc + 1.5 * w)
        ts = np.linspace(a, b, n)
        k = ([(0.0, base)] if a > 0 else []) + [(float(t), f(t)) for t in ts] + ([(T, base)] if b < T else [])
    return [(round(t, 6), round(e, 6)) for t, e in k]


GRBL_MIN_F = 1.0          # mm/min: GRBL 1.1 runs any slower feed at this rate (MINIMUM_FEED_RATE in config.h)


def dwell_lines(dt):
    """G4 dwells of at most 60 s each (GRBL answers 'ok' to a dwell only after it has run)"""
    out = []
    while dt > 1e-3:
        d = min(dt, 60.0); out.append(f"G4 P{d:.3f}"); dt -= d
    return out


def seg_lines(xa, ya, xb, yb, dt):
    """one straight segment that must take dt seconds.  Slower than GRBL's minimum feed: the move runs at the
    minimum feed and a dwell fills the rest of the time, so the timing stays right."""
    dist = math.hypot(xb - xa, yb - ya)
    if dt <= 0:
        return []
    if dist < 1e-5:
        return dwell_lines(dt)
    F = dist / dt * 60.0
    if F >= GRBL_MIN_F:
        return [f"G90 G1 X{xb:.4f} Y{yb:.4f} F{F:.3f}"]
    tm = dist / GRBL_MIN_F * 60.0
    return [f"G90 G1 X{xb:.4f} Y{yb:.4f} F{GRBL_MIN_F:.3f}"] + dwell_lines(dt - tm)


def ramp_lines(xa, ya, xb, yb, dt, chunk=1.0):
    """constant-rate ramp; below GRBL's minimum feed it is cut into 'chunk'-second pieces (move + dwell each), a
    staircase that follows the requested rate on average"""
    dist = math.hypot(xb - xa, yb - ya)
    if dt <= 0 or dist / dt * 60.0 >= GRBL_MIN_F:
        return seg_lines(xa, ya, xb, yb, dt)
    n = max(1, int(math.ceil(dt / chunk))); out = []; px, py = xa, ya
    for i in range(1, n + 1):
        qx, qy = xa + (xb - xa) * i / n, ya + (yb - ya) * i / n
        out += seg_lines(px, py, qx, qy, dt / n); px, py = qx, qy
    return out


def grip_speed(knots, L0):
    return max(abs(eb - ea) / 100 * L0 / 2 / max(tb - ta, 1e-9) * 60.0 for (ta, ea), (tb, eb) in zip(knots[:-1], knots[1:]))


class Acq:
    def __init__(self):
        self.lock = threading.Lock(); self.running = False
        self.sweeps = []; self.track = []; self.events = []; self.meta = {}; self.status = {}; self.err = ""; self.device = ""
        self.ref21 = None; self.ref_key = None; self.busy = False; self.dev = None; self.dev_key = None; self.out = None
        self.log_lines = []; self.durs = []; self.track_rev = 0
        self.stage = Stage(self.log)
        self.prog = dict(active=False, phase="idle", text="")
        self.phist = [(0.0, "idle", None)]          # (time, phase, step) for tagging sweeps
        self.pstop = threading.Event(); self.next_evt = threading.Event()
        self.temp = Temp(self.log); self.last_gate = None; self.last_res = None

    def log(self, s):
        line = time.strftime("%H:%M:%S ") + str(s); print(line, flush=True)
        self.log_lines = (self.log_lines + [line])[-40:]

    def set_phase(self, phase, **kw):
        self.prog.update(phase=phase, **kw)
        self.phist.append((time.time(), phase, self.prog.get("step")))

    def phase_at(self, t):
        i = bisect.bisect_right([h[0] for h in self.phist], t) - 1
        return self.phist[max(i, 0)]

    # ---- analyzer -----------------------------------------------------------
    def cycles_at(self, t):
        P = self.prog
        if P.get("phase") == "cycling" and P.get("t_cyc"):
            return P.get("c0", 0) + (t - P["t_cyc"]) / max(P.get("Tc", 1), 1e-6)
        return P.get("cycles_done", P.get("cycle") or 0) if P.get("kind") == "cycling" else 0

    def mount_now(self):
        P = self.prog
        if str(P.get("cond", "")).lower() in ("mount", "mounting") and P.get("cond_value") is not None:
            v = str(P["cond_value"]).lower()
            return "face_down" if "down" in v else ("face_up" if "up" in v else None)
        return None

    def _open(self, m):
        an = m.get("analyzer", "nanovna")
        key = (an, m["visa"] if an == "anritsu" else m["port"], m.get("seg"))
        if self.dev is None or self.dev_key != key:
            if self.dev is not None:
                self.dev.close()
            if an == "anritsu":
                if not m["visa"]:
                    raise RuntimeError("Anritsu: give the VISA resource (e.g. TCPIP0::192.168.0.10::inst0::INSTR)")
                self.dev = V.AnritsuVNA(m["visa"], log=self.log)
            else:
                self.dev = V.NanoVNA(m["port"], seg=m.get("seg", 301), settle=m.get("settle"), log=self.log)
            self.dev_key = key
        return self.dev

    def params(self, p):
        return dict(name=p.get("name", "run"), port=p.get("port") or None, fmin=float(p["fmin"]), fmax=float(p["fmax"]),
                    points=int(p["points"]), every_s=float(p.get("every") or 0), mode=p.get("mode", "s11"),
                    ref_gain_dBi=float(p.get("ref_gain", 2.0)), distance_m=float(p.get("distance", 0.5)),
                    simulated=False, seg=int(p.get("seg") or 301),
                    analyzer=str(p.get("analyzer") or "nanovna"), visa=str(p.get("visa") or "").strip(),
                    mount=str(p.get("mount") or ""), taudie=float(p.get("taudie") or 20.0),
                    fit=str(p.get("fit") or "complex"), full=bool(p.get("full", True)),
                    settle=float(p["settle"]) if str(p.get("settle", "")).strip() else None,
                    exp=str(p.get("exp", "")), device_id=str(p.get("device_id", "")), config=str(p.get("config", "")),
                    notes=str(p.get("notes", "")), rsrc=p.get("rsrc", "auto"),
                    rf1=float(p["rf1"]) * 1e6 if str(p.get("rf1", "")).strip() else None,
                    rf2=float(p["rf2"]) * 1e6 if str(p.get("rf2", "")).strip() else None,
                    npk=int(p.get("npk") or 2), avg=max(1, int(p.get("avg") or 1)),
                    ifbw=float(p["ifbw"]) if str(p.get("ifbw", "")).strip() else None,
                    gate=bool(p.get("gate")), gt1=float(p.get("gt1") or 0.6) * 1e-6, gt2=float(p.get("gt2") or 6) * 1e-6,
                    bands=parse_bands(p.get("bands", "")), startcmd=str(p.get("startcmd", "")).strip(),
                    criteria=dict(p.get("crit") or {}, set_at=time.strftime("%Y-%m-%d %H:%M:%S")) if p.get("crit") else None,
                    started=time.strftime("%Y-%m-%d %H:%M:%S"))

    def start(self, p):
        if self.running:
            return "already running"
        th = getattr(self, "thread", None)
        if th is not None and th.is_alive():
            th.join(timeout=60)                    # let the previous run finish writing its files
        self.meta = self.params(p)
        self.meta["name"] = "".join(c for c in self.meta["name"] if c.isalnum() or c in "-_ .") or "run"
        if self.meta["mode"] == "scatter" and self.ref21 is None:
            return "scattering mode: take the reference first (tag removed)"
        self.out = os.path.join(ROOT, self.meta["name"]); os.makedirs(os.path.join(self.out, "sweeps"), exist_ok=True)
        with self.lock:
            self.sweeps, self.track, self.events, self.err = [], [], [], ""
        self.running = True; self.run_id = getattr(self, "run_id", 0) + 1
        self.thread = threading.Thread(target=self._loop, args=(self.run_id,), daemon=True); self.thread.start(); return ""

    def stop(self):
        self.running = False

    def bands_of(self, m):
        return m.get("bands") or [(m["fmin"], m["fmax"])]

    def _sweep(self, dev, m):
        """one (averaged) measurement.  full span (default): ONE sweep From..To (e.g. 350-500 MHz), the bands are only the
        fit windows inside it (index ranges).  Otherwise: one sweep per band, concatenated."""
        if m.get("full", True):
            fs, s = dev.sweep(m["fmin"], m["fmax"], m["points"]); s21 = dev.last_s21
            for _ in range(m.get("avg", 1) - 1):
                _, sb = dev.sweep(m["fmin"], m["fmax"], m["points"]); s = s + sb
                if s21 is not None:
                    s21 = s21 + dev.last_s21
            if m.get("avg", 1) > 1:
                s = s / m["avg"]; s21 = None if s21 is None else s21 / m["avg"]
            idx = []
            for (fa, fb) in (m.get("bands") or [(m["fmin"], m["fmax"])]):
                a, b = int(np.searchsorted(fs, fa)), int(np.searchsorted(fs, fb, side="right"))
                if b - a < 30 and not getattr(self, "_warned_band", False):
                    self.log(f"band {fa/1e6:g}-{fb/1e6:g} MHz is outside the swept {m['fmin']/1e6:g}-{m['fmax']/1e6:g} MHz (or < 30 points): no fit there")
                    self._warned_band = True
                idx.append((a, b))
            return fs, s, s21, idx
        F, S, S2, idx = [], [], [], []
        k = 0
        for (fa, fb) in self.bands_of(m):
            fs, s = dev.sweep(fa, fb, m["points"]); s21 = dev.last_s21
            for _ in range(m.get("avg", 1) - 1):
                _, sb = dev.sweep(fa, fb, m["points"]); s = s + sb
                if s21 is not None:
                    s21 = s21 + dev.last_s21
            if m.get("avg", 1) > 1:
                s = s / m["avg"]; s21 = None if s21 is None else s21 / m["avg"]
            F.append(fs); S.append(s); S2.append(s21); idx.append((k, k + fs.size)); k += fs.size
        s21 = None if any(x is None for x in S2) else np.concatenate(S2)
        return np.concatenate(F), np.concatenate(S), s21, idx

    def reference(self, p):
        if self.running or self.busy:
            return "busy"
        try:
            m = self.params(p); m["mode"] = "scatter"; n = max(1, int(p.get("refn") or 5))
        except (KeyError, ValueError) as e:
            return f"bad setting: {e}"
        self.busy = True; self.err = ""

        def job():
            try:
                dev = self._open(m)
                acc = []
                for _ in range(n):
                    fs, _s, s21, _ = self._sweep(dev, dict(m, avg=1)); acc.append(s21)
                A = np.array(acc); self.ref21 = A.mean(0); self.ref_fs = fs; self.ref_key = (tuple(self.bands_of(m)), m["points"])
                self.ref_noise = float(20 * np.log10(np.median(np.abs(A - self.ref21)) + 1e-12)) if n > 1 else None
                os.makedirs(ROOT, exist_ok=True)
                np.savetxt(os.path.join(ROOT, "last_reference_s21.csv"), np.c_[fs, self.ref21.real, self.ref21.imag],
                           delimiter=",", header="f_Hz,re,im", comments="")
                self.log(f"reference: {n} sweeps averaged" + (f", scatter {self.ref_noise:.1f} dB" if self.ref_noise else ""))
            except Exception as e:
                self.err = f"reference: {e}"
            finally:
                self.busy = False
        threading.Thread(target=job, daemon=True).start(); return ""

    def mark(self, note):
        with self.lock:
            t = time.time() - self.t0 if self.running else 0.0
            e = self.stage.at(time.time())[0]
            self.events.append((round(t, 1), note))
        if self.out:
            with open(os.path.join(self.out, "events.csv"), "a") as fh:
                if fh.tell() == 0:
                    fh.write("t_s,strain_pct,note\n")
                fh.write(f"{t:.1f},{'' if e is None else f'{e:.4f}'},{note}\n")

    def tags(self, a0, a1):
        """strain at the middle of the sweep and the program state during it"""
        tm = 0.5 * (a0 + a1)
        e, x, y = self.stage.at(tm) if self.stage.dev else (None, None, None)
        h0, h1 = self.phase_at(a0), self.phase_at(a1)
        state = h1[1]
        if h0[1] == "hold" and h1[1] == "hold" and h0[2] == h1[2]:
            state = "hold"
        elif "hold" in (h0[1], h1[1]):
            state = "settle"
        P = self.prog
        tg = dict(strain=e, X=x, Y=y, state=state, step=None, target=None, leg=None, cycle=None, rev=None, rphase=None)
        if state == "hold":
            tg.update(step=P.get("step"), target=P.get("target"), leg=P.get("leg"), cycle=P.get("cycle"))
        if state == "rolling" and P.get("t_roll"):
            el = (tm - P["t_roll"]) / P["T"]
            tg.update(rev=int(el) + 1, rphase=el - int(el), leg="rolling")
        if state == "cycling" and P.get("t_cyc"):
            tg.update(cycle=P["c0"] + int((tm - P["t_cyc"]) / P["Tc"]) + 1, leg="cycling")
        tg.update(cond=P.get("cond"), cond_value=P.get("cond_value"), temp=self.temp.at(tm))
        return tg

    def _loop(self, rid):
        m = self.meta; dev = None; tfh = None; out = self.out
        try:
            dev = self._open(m); self.device = f"{dev.kind} {getattr(dev, 'version', '')}".strip()
            json.dump(dict(m, device=self.device, stage=self.stage.cfg), open(os.path.join(out, "meta.json"), "w"), indent=1, default=str)
            if m["mode"] == "scatter":
                if self.ref_key != (tuple(self.bands_of(m)), m["points"]):
                    raise RuntimeError("reference was taken with another span/points: retake it")
                np.savetxt(os.path.join(out, "reference_s21.csv"), np.c_[self.ref_fs, self.ref21.real, self.ref21.imag],
                           delimiter=",", header="f_Hz,re,im", comments="")
            tfh = open(os.path.join(out, "track.csv"), "a")
            if tfh.tell() == 0:
                tfh.write(",".join(TRACK_COLS) + "\n")
            lam = 3e8 / 433.9e6; path_dB = 20 * math.log10(lam / (4 * math.pi * m["distance_m"]))
            if m.get("ifbw"):
                try:
                    self.log(f"IF bandwidth {m['ifbw']:g} Hz: device answered '{dev.set_bandwidth(m['ifbw'])}'")
                except Exception as e:
                    self.log(f"IF bandwidth not set ({e}): use averaging")
            for c in [x.strip() for x in m.get("startcmd", "").split(";") if x.strip()]:
                try:
                    self.log(f"device command '{c}': {(dev.raw(c) or '').strip() or 'no answer'}")
                except Exception as e:
                    self.log(f"device command '{c}' failed: {e}")
            self.t0 = time.time()
            while self.running and self.run_id == rid:
                a0 = time.time(); t = a0 - self.t0
                fs, s, s21, bidx = self._sweep(dev, m)
                a1 = time.time(); self.durs = (self.durs + [(a1 - a0)])[-10:]
                tg = self.tags(a0, a1)
                cols = [fs, s.real, s.imag] + ([s21.real, s21.imag] if s21 is not None else [])
                np.savetxt(os.path.join(out, "sweeps", f"sweep_{t:010.1f}.csv"), np.c_[tuple(cols)], delimiter=",",
                           header="f_Hz,re,im" + (",s21_re,s21_im" if s21 is not None else ""), comments="",
                           fmt=["%.1f"] + ["%.7g"] * (len(cols) - 1))
                r = V.analyse(fs, s)
                s21_dip = gain = f_res = pk = Q = float("nan")
                if s21 is not None and m["mode"] == "link":
                    k = int(np.argmin(np.abs(fs - r["f_dip"]))); s21_dip = 20 * math.log10(abs(s21[k]) + 1e-12)
                    gain = s21_dip - m["ref_gain_dBi"] - path_dB
                if s21 is not None and m["mode"] == "scatter":
                    rs = V.analyse_scatter(fs, s21, self.ref21); f_res, pk, Q = rs["f_res"], rs["peak_dB"], rs["Q"]
                src = m["rsrc"] if m["rsrc"] != "auto" else {"link": "s21", "scatter": "scatter"}.get(m["mode"], "s11")
                z = s if (src == "s11" or s21 is None) else (s21 - self.ref21 if (src == "scatter" and self.ref21 is not None and len(self.ref21) == len(s21)) else s21)
                RES = V.saw_resonances if (m.get("fit") == "complex" and (src == "s11" or s21 is None)) else V.analyse_res
                if len(bidx) == 1 and m.get("full", True) and m.get("bands"):     # one band inside the full sweep
                    a, b = bidx[0]
                    rr, rf, rdb = RES(fs[a:b], z[a:b], m["rf1"], m["rf2"], m["npk"]) if b - a >= 30 else ([], fs[:0], fs[:0])
                    r1 = rr[0] if rr else {}; r2 = rr[1] if len(rr) > 1 else {}
                    self.last_res = dict(f=(rf / 1e6).round(6).tolist(), dB=np.round(rdb, 2).tolist(), src=src)
                elif len(bidx) > 1:                                # one resonance per band: band 1 -> f1, band 2 -> f2
                    rr, RF, RD = [], [], []
                    for a, b in bidx[:2]:
                        q, rf_, rd_ = RES(fs[a:b], z[a:b], None, None, 1) if b - a >= 30 else ([], fs[:0], fs[:0])
                        rr.append(q[0] if q else {}); RF += (rf_ / 1e6).round(6).tolist() + [None]; RD += np.round(rd_, 2).tolist() + [None]
                    r1, r2 = rr[0], (rr[1] if len(rr) > 1 else {})
                    self.last_res = dict(f=RF, dB=RD, src=src)
                else:
                    rr, rf, rdb = RES(fs, z, m["rf1"], m["rf2"], m["npk"])
                    r1 = rr[0] if rr else {}; r2 = rr[1] if len(rr) > 1 else {}
                    self.last_res = dict(f=(rf / 1e6).round(6).tolist(), dB=np.round(rdb, 2).tolist(), src=src)
                gd = {}
                if m["gate"]:
                    a, b = bidx[0]
                    gd = V.gate(fs[a:b], z[a:b], m["gt1"], m["gt2"])
                    self.last_gate = dict(t=gd["t"], h=gd["h_dB"], t1=m["gt1"] * 1e6, t2=m["gt2"] * 1e6)
                e_a, e_b = (self.stage.at(a0)[0], self.stage.at(a1)[0]) if self.stage.dev else (None, None)
                de_sw = abs(e_b - e_a) if (e_a is not None and e_b is not None) else None
                g_ = lambda d, k: nz(d.get(k, float("nan")))
                row = [round(t, 1), r["f_dip"], r["s11_dB"], r["R"], r["X"], r["bw10"], nz(r["f_saw"]), nz(s21_dip), nz(gain),
                       nz(f_res), nz(pk), nz(Q), tg["strain"], tg["X"], tg["Y"], tg["state"], tg["step"], tg["target"],
                       tg["leg"], tg["cycle"], tg["rev"], tg["rphase"],
                       g_(r1, "f"), g_(r1, "Q"), g_(r1, "dB"), g_(r2, "f"), g_(r2, "Q"), g_(r2, "dB"),
                       g_(gd, "f_gate"), g_(gd, "f_gate2"), g_(gd, "gate_dB"), g_(gd, "Q_ring"),
                       tg["temp"], tg["cond"], tg["cond_value"], g_(r1, "Q0"), g_(r2, "Q0"), de_sw]
                tfh.write(",".join(cell(v) for v in row) + "\n"); tfh.flush()
                with self.lock:
                    extra = None if s21 is None else (np.abs(s21 - self.ref21) if m["mode"] == "scatter" else np.abs(s21))
                    ki = thin_idx(fs, bidx)                    # for the page: full span thinned, fit windows at full resolution
                    self.sweeps.append((round(t, 1), fs[ki].tolist(), s.real[ki].round(5).tolist(), s.imag[ki].round(5).tolist(),
                                        None if extra is None else (20 * np.log10(extra[ki] + 1e-12)).round(3).tolist()))
                    self.track.append(row)
                    self.status = dict(t=t, n=len(self.sweeps), s21_dip=nz(s21_dip), gain=nz(gain), f_res=nz(f_res), peak=nz(pk),
                                       Q=nz(Q), strain=tg["strain"], r1=g_(r1, "f"), Q1=g_(r1, "Q"), r2=g_(r2, "f"), Q2=g_(r2, "Q"),
                                       fg=g_(gd, "f_gate"), Qr=g_(gd, "Q_ring"), gdb=g_(gd, "gate_dB"), temp=tg["temp"],
                                       cond=tg["cond"], cond_value=tg["cond_value"], dur=a1 - a0, **{k: nz(v) for k, v in r.items()})
                time.sleep(m["every_s"])
        except Exception as e:
            self.err = str(e); self.log(f"acquisition: {e}")
        finally:
            if tfh:
                tfh.close()
            with self.lock:
                sweeps, track = list(self.sweeps), [list(r) for r in self.track]
            self.save_track(out, track)
            try:
                save_hysteresis(out, track)
                save_tables(out, track)
                json.dump(dict(m, device=self.device, stage=self.stage.cfg), open(os.path.join(out, "meta.json"), "w"), indent=1, default=str)
            except Exception as e:
                self.log(f"result tables: {e}")
            try:
                if sweeps:
                    final_png(out, sweeps, track, m)
            except Exception as e:
                self.err = f"plot: {e}"
            self.running = False

    def save_track(self, out, track):
        """track.csv rewritten from memory at the end (rolling turn numbers are corrected after the run)"""
        if not out or not track:
            return
        with open(os.path.join(out, "track.csv"), "w") as fh:
            fh.write(",".join(TRACK_COLS) + "\n")
            for row in track:
                fh.write(",".join(cell(v) for v in row) + "\n")

    # ---- strain program and rolling profile -----------------------------------
    def _need_ready(self, p, stage=True):
        if stage and not self.stage.dev:
            return "connect the stage first"
        if stage and self.stage.cfg["x0"] is None:
            return "set zero strain first (grips at the unstretched length)"
        if self.prog["active"]:
            return "a program is already running"
        if not self.running:
            e = self.start(p)                  # sweeps run continuously during the program
            if e:
                return e
        return ""

    def program(self, p):
        e = self._need_ready(p)
        if e:
            return e
        if str(p.get("list", "")).strip():
            up = [float(x) for x in str(p["list"]).replace(";", ",").split(",") if x.strip()]; down = []
        else:
            a, b, st = float(p.get("pstart", 0)), float(p["pstop"]), abs(float(p["pstep"]))
            n = int(round(abs(b - a) / st)) if st > 0 else 0
            up = [round(a + math.copysign(st, b - a) * k, 6) for k in range(n + 1)]
            down = up[-2::-1] if p.get("unload", True) else []
        targets = []
        for c in range(1, int(p.get("cycles") or 1) + 1):
            targets += [(x, "load", c) for x in up] + [(x, "unload", c) for x in down]
        bad = [x for x, _, _ in targets if abs(x) > self.stage.cfg["max_strain"]]
        if bad:
            return f"steps up to {max(map(abs, bad))} % exceed the strain limit"
        dwell = float(p.get("dwell") or 5); nsw = max(1, int(p.get("nsweeps") or 3))
        self.pstop.clear(); self.prog = dict(active=True, phase="start", text="", n=len(targets))
        json.dump(dict(kind="strain program", targets=targets, dwell=dwell, nsweeps=nsw, stage=self.stage.cfg),
                  open(os.path.join(self.out, "program.json"), "w"), indent=1)

        def job():
            try:
                for k, (x, leg, cyc) in enumerate(targets, 1):
                    if self.pstop.is_set() or not self.running:
                        break
                    self.set_phase("move", step=k, target=x, leg=leg, cycle=cyc, text=f"step {k}/{len(targets)}: to {x:g} % ({leg}, cycle {cyc})")
                    self.stage.goto(x, self.pstop)
                    self.set_phase("settle", text=f"step {k}/{len(targets)}: {x:g} %, settling {dwell:g} s")
                    if self.pstop.wait(dwell):
                        break
                    self.set_phase("hold", text=f"step {k}/{len(targets)}: {x:g} %, {nsw} sweeps")
                    n0 = len(self.sweeps)
                    while self.running and len(self.sweeps) < n0 + nsw + 1 and not self.pstop.is_set():
                        time.sleep(0.1)
                self.set_phase("done", text="program finished" if not self.pstop.is_set() else "program aborted")
                if p.get("back_to_zero", True) and not self.pstop.is_set():
                    self.set_phase("move", step=None, text="returning to 0 %"); self.stage.goto(0.0, self.pstop)
            except Exception as ex:
                self.err = f"program: {ex}"; self.log(f"program stopped: {ex}")
            finally:
                self.set_phase("idle", text=self.prog.get("text", "") + " (ended)"); self.prog["active"] = False
                if p.get("stop_after", True):
                    self.stop()
        threading.Thread(target=job, daemon=True).start(); return ""

    def _hold(self, nsw):
        n0 = len(self.sweeps)
        while self.running and len(self.sweeps) < n0 + nsw + 1 and not self.pstop.is_set():
            time.sleep(0.1)

    def _end(self, p, label):
        try:
            if p.get("back_to_zero", True) and not self.pstop.is_set() and self.stage.dev and self.stage.cfg["x0"] is not None:
                self.set_phase("move", step=None, text="returning to 0 %"); self.stage.goto(0.0, self.pstop)
        except Exception as ex:
            self.err = f"{label}: {ex}"
        self.set_phase("idle", text=self.prog.get("text", "") + " (ended)")
        self.prog["active"] = False; self.prog.pop("cond", None); self.prog.pop("cond_value", None)
        if p.get("stop_after", True):
            self.stop()

    def series(self, p):
        """condition series: for each value (distance, temperature, a label ...) wait until it is set -- Next button,
        a timer, or the temperature reading within the tolerance for the stable time -- then, optionally at each
        strain of a list, settle and take N sweeps tagged with the condition"""
        name = "".join(c for c in str(p.get("sname") or "condition") if c.isalnum() or c in "_-%°") or "condition"
        vals = []
        for x in str(p.get("svalues", "")).replace(";", ",").split(","):
            x = x.strip()
            if x:
                try:
                    vals.append(float(x))
                except ValueError:
                    vals.append(x)
        if not vals:
            return "give the condition values"
        strains = [float(x) for x in str(p.get("sstrains", "")).replace(";", ",").split(",") if x.strip()]
        e = self._need_ready(p, stage=bool(strains))
        if e:
            return e
        adv = p.get("sadvance", "next"); wait_s = float(p.get("swait") or 60); tol = float(p.get("stol") or 0.5)
        stable = float(p.get("sstable") or 120); dwell = float(p.get("ssettle") or 30); nsw = max(1, int(p.get("snsw") or 3))
        if adv == "temp" and self.temp.mode == "none":
            return "temperature advance: choose a temperature source first"
        self.pstop.clear(); self.prog = dict(active=True, phase="start", text="", cond=name)
        json.dump(dict(kind="condition series", name=name, values=vals, strains=strains, advance=adv, wait_s=wait_s, tol=tol,
                       stable_s=stable, settle=dwell, nsweeps=nsw, stage=self.stage.cfg), open(os.path.join(self.out, "program.json"), "w"), indent=1)

        def job():
            try:
                k = 0
                for i, v in enumerate(vals, 1):
                    if self.pstop.is_set() or not self.running:
                        break
                    self.prog.update(cond=name, cond_value=v); self.next_evt.clear()
                    lab = f"{name} = {v}"
                    if adv == "next":
                        self.set_phase("wait", text=f"{i}/{len(vals)}: set {lab}, then press Next")
                        while not self.next_evt.wait(0.2):
                            if self.pstop.is_set() or not self.running:
                                break
                    elif adv == "timer":
                        self.set_phase("wait", text=f"{i}/{len(vals)}: {lab}, waiting {wait_s:g} s (Next skips)")
                        t_end = time.time() + wait_s
                        while time.time() < t_end and not self.next_evt.is_set() and not self.pstop.wait(0.2):
                            pass
                    else:
                        if self.temp.mode == "sim" and isinstance(v, float):
                            self.temp.set(value=v)
                        t_ok = None
                        while not self.pstop.is_set() and self.running and not self.next_evt.is_set():
                            T = self.temp.at(time.time()); now = time.time()
                            inside = T is not None and isinstance(v, float) and abs(T - v) <= tol
                            t_ok = (t_ok or now) if inside else None
                            left = stable - (now - t_ok) if t_ok else None
                            self.set_phase("wait", text=f"{i}/{len(vals)}: waiting for {v} ± {tol:g} °C for {stable:g} s; now "
                                                        f"{'—' if T is None else f'{T:.2f}'} °C" + (f", stable, {left:.0f} s to go" if t_ok else "") + " (Next skips)")
                            if t_ok and left <= 0:
                                break
                            time.sleep(1.0)
                    if self.pstop.is_set() or not self.running:
                        break
                    for x in (strains or [None]):
                        k += 1
                        if x is not None:
                            self.set_phase("move", step=k, target=x, leg="series", cycle=1, text=f"{lab}: to {x:g} %")
                            self.stage.goto(x, self.pstop)
                            self.set_phase("settle", text=f"{lab}: {x:g} %, settling {dwell:g} s")
                            if self.pstop.wait(dwell):
                                break
                        self.set_phase("hold", step=k, target=x, leg="series", cycle=1, text=f"{lab}" + ("" if x is None else f", {x:g} %") + f": {nsw} sweeps")
                        self._hold(nsw)
                self.set_phase("done", text="series finished" if not self.pstop.is_set() else "series aborted")
            except Exception as ex:
                self.err = f"series: {ex}"; self.log(f"series stopped: {ex}")
            finally:
                self._end(p, "series")
        threading.Thread(target=job, daemon=True).start(); return ""

    def cycling(self, p):
        """fatigue cycling lo <-> hi at a fixed strain rate, streamed to GRBL in blocks; before the first cycle and
        after every block the grips stop: settle and N sweeps at lo and at hi (leg 'check', cycle = cycles done)"""
        e = self._need_ready(p)
        if e:
            return e
        lo, hi = float(p.get("clo") or 0), float(p["chi"]); N = int(p.get("cn") or 1000); K = max(1, int(p.get("cevery") or 50))
        rate = float(p.get("crate") or 4); dwell = float(p.get("csettle") or 30); nsw = max(1, int(p.get("cnsw") or 3))
        st = self.stage
        if max(abs(lo), abs(hi)) > st.cfg["max_strain"]:
            return "beyond the strain limit"
        (xa, ya), (xb, yb) = st.xy(lo), st.xy(hi); d = math.hypot(xb - xa, yb - ya); tl = abs(hi - lo) / rate
        F = d / tl * 60.0
        gs = getattr(st.dev, "gs", {}); lim = min(gs.get(110, math.inf), gs.get(111, math.inf))
        ax = F * max(abs(xb - xa), abs(yb - ya)) / max(d, 1e-9)
        if math.isfinite(lim) and ax > 0.8 * lim:
            return f"{rate:g} %/s needs {ax:.0f} mm/min per grip, GRBL max is {lim:.0f}: lower the rate"
        self.pstop.clear(); self.prog = dict(active=True, phase="start", text="", kind="cycling")
        json.dump(dict(kind="cycling", lo=lo, hi=hi, cycles=N, every=K, rate_pct_s=rate, feed_mm_min=F, settle=dwell, nsweeps=nsw,
                       stage=st.cfg), open(os.path.join(self.out, "program.json"), "w"), indent=1)

        def check(c, k0):
            for j, x in enumerate((lo, hi)):
                if self.pstop.is_set():
                    return
                self.set_phase("move", step=k0 + j, target=x, leg="check", cycle=c, text=f"check after {c} cycles: to {x:g} %")
                st.goto(x, self.pstop)
                self.set_phase("settle", text=f"check after {c} cycles: {x:g} %, settling {dwell:g} s")
                if self.pstop.wait(dwell):
                    return
                self.set_phase("hold", step=k0 + j, target=x, leg="check", cycle=c, text=f"check after {c} cycles: {x:g} %, {nsw} sweeps")
                self._hold(nsw)
            self.set_phase("move", step=None, text="back to the lower strain"); st.goto(lo, self.pstop)

        def job():
            try:
                done = 0; k0 = 1
                self.set_phase("move", text=f"to {lo:g} %"); st.goto(lo, self.pstop)
                check(0, k0); k0 += 2
                while done < N and not self.pstop.is_set() and self.running:
                    k = min(K, N - done)
                    lines = []
                    leg = ramp_lines(xa, ya, xb, yb, tl) + ramp_lines(xb, yb, xa, ya, tl)
                    for _ in range(k):
                        lines += leg
                    t_c = time.time()
                    self.set_phase("cycling", step=None, t_cyc=t_c, c0=done, Tc=2 * tl, text=f"cycles {done + 1}–{done + k} of {N} ({2 * tl:.1f} s each)")
                    st.dev.stream(lines, self.pstop); st.dev.wait_idle(self.pstop, timeout=k * 2 * tl * 2 + 300)
                    T_meas = (time.time() - t_c) / k
                    with self.lock:                                  # acceleration stretches the cycle: correct the numbers
                        for row in self.track:
                            tt = row[0] + self.t0
                            if row[CI["state"]] == "cycling" and t_c <= tt <= t_c + k * T_meas + 1:
                                row[CI["cycle"]] = done + min(k, int((tt - t_c) / T_meas) + 1)
                        self.track_rev += 1
                    done += k
                    self.log(f"cycling: {done}/{N} cycles, {T_meas:.2f} s per cycle")
                    check(done, k0); k0 += 2
                self.set_phase("done", text=f"cycling finished: {done} cycles" if not self.pstop.is_set() else "cycling aborted")
            except Exception as ex:
                self.err = f"cycling: {ex}"; self.log(f"cycling stopped: {ex}")
            finally:
                self._end(p, "cycling")
        threading.Thread(target=job, daemon=True).start(); return ""

    def ramps(self, p):
        """strain-rate sweep: for each rate (%/s) ramp lo -> hi -> lo, n times, with a pause at lo between ramps;
        sweeps run continuously, tagged cond = rate_pct_s and state 'ramp'; each sweep also records how much the
        strain changed while it ran (de_sweep_pct), so smeared sweeps can be left out"""
        e = self._need_ready(p)
        if e:
            return e
        rates = [float(x) for x in str(p.get("rrates", "")).replace(";", ",").split(",") if x.strip()]
        if not rates:
            return "give the strain rates"
        lo, hi = float(p.get("rlo") or 0), float(p["rhi"]); n = max(1, int(p.get("rrep") or 1)); pause = float(p.get("rpause") or 30)
        st = self.stage
        if max(abs(lo), abs(hi)) > st.cfg["max_strain"]:
            return "beyond the strain limit"
        (xa, ya), (xb, yb) = st.xy(lo), st.xy(hi); d = math.hypot(xb - xa, yb - ya)
        gs = getattr(st.dev, "gs", {}); lim = min(gs.get(110, math.inf), gs.get(111, math.inf))
        plan = []
        for r in rates:
            tl = abs(hi - lo) / r; F = d / tl * 60.0; ax = F * max(abs(xb - xa), abs(yb - ya)) / max(d, 1e-9)
            if math.isfinite(lim) and ax > 0.8 * lim:
                self.log(f"{r:g} %/s skipped: needs {ax:.0f} mm/min per grip, GRBL max {lim:.0f}"); continue
            plan.append((r, F, tl))
        if not plan:
            return "no rate in the list is possible on this rig"
        self.pstop.clear(); self.prog = dict(active=True, phase="start", text="")
        json.dump(dict(kind="strain-rate ramps", lo=lo, hi=hi, repeats=n, pause_s=pause, rates=[dict(rate=r, feed=F, ramp_s=tl) for r, F, tl in plan],
                       stage=st.cfg), open(os.path.join(self.out, "program.json"), "w"), indent=1)

        def job():
            try:
                self.set_phase("move", text=f"to {lo:g} %"); st.goto(lo, self.pstop)
                for r, F, tl in plan:
                    for k in range(n):
                        if self.pstop.is_set() or not self.running:
                            break
                        self.prog.update(cond="rate_pct_s", cond_value=r)
                        self.set_phase("settle", text=f"{r:g} %/s, ramp {k + 1}/{n}: pause {pause:g} s at {lo:g} %")
                        if self.pstop.wait(pause):
                            break
                        self.set_phase("ramp", step=k + 1, text=f"{r:g} %/s, ramp {k + 1}/{n}: {lo:g} → {hi:g} → {lo:g} % ({2 * tl:.1f} s)")
                        st.dev.stream(ramp_lines(xa, ya, xb, yb, tl) + ramp_lines(xb, yb, xa, ya, tl), self.pstop)
                        st.dev.wait_idle(self.pstop, timeout=2 * tl * 2 + 300)
                self.set_phase("done", text="ramps finished" if not self.pstop.is_set() else "ramps aborted")
            except Exception as ex:
                self.err = f"ramps: {ex}"; self.log(f"ramps stopped: {ex}")
            finally:
                self._end(p, "ramps")
        threading.Thread(target=job, daemon=True).start(); return ""

    def roll_derive(self, p):
        v = float(p.get("speed") or 0) / 3.6; D = float(p.get("diameter") or 0) / 1000.0
        if v <= 0 or D <= 0:
            return None
        C = math.pi * D; T_real = C / v
        patch = float(p.get("patch") or 0) / 1000.0
        frac = patch / C if patch > 0 else float(p["contact"]) / 100.0
        gs = getattr(self.stage.dev, "gs", {}) if self.stage.dev else {}
        lim_v = min(gs.get(110, math.inf), gs.get(111, math.inf)); lim_a = min(gs.get(120, math.inf), gs.get(121, math.inf))
        v_real = grip_speed(roll_knots(dict(p, period=T_real, contact=frac * 100)), self.stage.cfg["L0"])
        why = {}
        if math.isfinite(lim_v):
            why["grip speed"] = v_real / (0.8 * lim_v)
        if math.isfinite(lim_a) and lim_a > 0:
            why["acceleration"] = math.sqrt(v_real / 60.0 / (lim_a * 0.1 * frac * T_real))
        if self.durs:
            why["sweep time"] = 10 * float(np.median(self.durs)) / (frac * T_real)
        kr = roll_knots(dict(p, period=T_real, contact=frac * 100))      # GRBL needs ~20 ms per move
        dtr = min(tb - ta for (ta, _), (tb, _) in zip(kr[:-1], kr[1:]) if tb > ta)
        why["point spacing"] = 0.02 / dtr
        rate_real = max(abs(eb - ea) / (tb - ta) for (ta, ea), (tb, eb) in zip(kr[:-1], kr[1:]) if tb > ta)   # %/s
        vr = float(p.get("vrate") or 0)
        if vr > 0:
            why["validated rate"] = rate_real / vr
        auto = max([1.0] + list(why.values()))
        mm = 10 ** math.floor(math.log10(auto)); auto = math.ceil(auto / mm * 2) / 2 * mm
        user = float(p.get("slowdown") or 0); sd = user if user > 0 else auto
        p["period"] = T_real * sd; p["contact"] = frac * 100.0
        return dict(T_real=T_real, contact_real_ms=frac * T_real * 1e3, frac_pct=frac * 100, circumference_m=C, slowdown=sd,
                    slowdown_auto=auto, limited_by=max(why, key=why.get) if why and auto > 1 else None, T_rig=T_real * sd,
                    contact_rig_s=frac * T_real * sd, rig_speed_kmh=float(p.get("speed") or 0) / sd, too_fast=bool(0 < user < auto),
                    rate_real=rate_real, rate_rig=rate_real / sd)

    def roll_check(self, p):
        der = self.roll_derive(p); knots = roll_knots(p); warn = []
        gs = getattr(self.stage.dev, "gs", {}) if self.stage.dev else {}
        vmax = grip_speed(knots, self.stage.cfg["L0"])
        lim_v = min(gs.get(110, math.inf), gs.get(111, math.inf))
        if min(x for _, x in knots) < 0:
            warn.append("the profile goes into compression: the grips can only pull, keep the inflation strain above the valleys")
        if math.isfinite(lim_v) and vmax > lim_v:
            warn.append(f"needs {vmax:.0f} mm/min per grip, GRBL max rate is {lim_v:.0f} mm/min: make the period longer")
        pulse = float(p["contact"]) / 100.0 * float(p["period"])
        if self.durs and np.median(self.durs) > 0.1 * pulse:
            warn.append(f"one sweep takes {np.median(self.durs):.2f} s but the contact pulse lasts {pulse:.2f} s: each sweep averages over the pulse")
        if max(abs(x) for _, x in knots) > self.stage.cfg["max_strain"]:
            warn.append(f"the profile exceeds the strain limit {self.stage.cfg['max_strain']} %")
        if der and der["too_fast"]:
            warn.append(f"slow-down x{der['slowdown']:g} is below the x{der['slowdown_auto']:g} the rig needs ({der['limited_by']})")
        steps_mm = gs.get(100) or 0
        es = [x for _, x in knots]
        if steps_mm:
            de = 2.0 / steps_mm / self.stage.cfg["L0"] * 100.0          # one motor step on each grip, in % strain
            nsteps = (max(es) - min(es)) / de
            if nsteps < 20:
                warn.append(f"one motor step is {de:.4f} % strain, so the profile spans only {nsteps:.0f} steps: "
                            f"the curve will be visibly stepped (more points do not help; a shorter L0 or finer microstepping does)")
        dt = min((tb - ta) for (ta, _), (tb, _) in zip(knots[:-1], knots[1:]))
        if dt < 0.02:
            warn.append(f"points are {dt * 1000:.0f} ms apart: GRBL needs about 20 ms per move; use fewer points or a longer turn")
        return knots, dict(v_mm_min=vmax, period=float(p["period"]), contact=float(p["contact"]), derived=der, npts=len(knots),
                           limits=dict(rate=gs.get(110), accel=gs.get(120), steps_mm=gs.get(100))), warn

    def roll(self, p):
        e = self._need_ready(p)
        if e:
            return e
        sds = [float(x) for x in str(p.get("slowdowns", "")).replace(";", ",").split(",") if x.strip()]
        batches = []
        for sd in (sds or [None]):
            q = dict(p) if sd is None else dict(p, slowdown=sd)
            knots, need, warn = self.roll_check(q)
            hard = [w for w in warn if "compression" in w or "limit" in w]
            if hard:
                if not sds:
                    return "; ".join(hard)
                self.log(f"slow-down x{sd:g} skipped: " + "; ".join(hard)); continue
            batches.append((sd, knots, need, warn, float(q["period"]), float(q["contact"])))
        if not batches:
            return "no slow-down in the list is possible on this rig"
        N = int(p.get("nrev") or 10); pre = float(p.get("prehold") or 0)
        self.pstop.clear(); self.prog = dict(active=True, phase="start", text="")
        json.dump(dict(kind="rolling tyre", profile=p, prehold_s=pre, batches=[dict(slowdown=b[0], knots=b[1], need=b[2], warnings=b[3]) for b in batches],
                       stage=self.stage.cfg), open(os.path.join(self.out, "program.json"), "w"), indent=1, default=str)
        self.meta["rolling_batches"] = []
        st = self.stage

        def job():
            try:
                self.set_phase("move", text="to the inflation strain"); st.goto(batches[0][1][0][1], self.pstop)
                if pre > 0:
                    self.set_phase("settle", text=f"pre-hold at {batches[0][1][0][1]:g} % for {pre:g} s")
                    self.pstop.wait(pre)
                for sd, knots, need, warn, T, cpct in batches:
                    if self.pstop.is_set() or not self.running:
                        break
                    if sd is not None:
                        self.prog.update(cond="slowdown", cond_value=sd)
                    lines = []
                    for _ in range(N):
                        for (ta, ea), (tb, eb) in zip(knots[:-1], knots[1:]):
                            dt = tb - ta
                            if dt <= 0:
                                continue
                            xa, ya = st.xy(ea); xb, yb = st.xy(eb)
                            lines += seg_lines(xa, ya, xb, yb, dt)
                    t_roll = time.time()
                    self.set_phase("rolling", t_roll=t_roll, T=T, text=f"rolling: {N} turns of {T:.2f} s" + (f" (slow-down x{sd:g})" if sd else ""))
                    st.dev.stream(lines, self.pstop); st.dev.wait_idle(self.pstop, timeout=N * T * 2 + 300)
                    t_end = time.time(); scale = (t_end - t_roll) / (N * T)
                    with self.lock:                     # GRBL acceleration stretches the turn: correct the turn numbers
                        for row in self.track:
                            tt = row[0] + self.t0
                            if row[15] == "rolling" and row[20] is not None and t_roll - 1 <= tt <= t_end + 1:
                                el = (tt - t_roll) / (T * scale)
                                row[20], row[21] = int(el) + 1, el - int(el)
                        self.track_rev += 1
                    d = need.get("derived") or {}
                    self.meta["rolling_batches"].append(dict(slowdown=sd or d.get("slowdown"), T_rig=T * scale, contact_frac=cpct / 100.0,
                                                             contact_rig_s=cpct / 100.0 * T * scale, T_real=d.get("T_real"), t0=t_roll - self.t0, t1=t_end - self.t0))
                    self.log(f"rolling finished: {N} turns in {t_end - t_roll:.1f} s (turn {T * scale:.2f} s)")
                    self.set_phase("settle", t_roll=None, text="between slow-downs")
                    if pre > 0 and sd is not None and not self.pstop.is_set():
                        self.pstop.wait(min(pre, 30))
                self.set_phase("done", text="rolling finished")
            except Exception as ex:
                self.err = f"rolling: {ex}"; self.log(f"rolling stopped: {ex}")
            finally:
                self._end(p, "rolling")
        threading.Thread(target=job, daemon=True).start(); return ""

    def abort(self):
        self.pstop.set(); self.next_evt.set()
        if self.stage.dev:
            self.stage.dev.stop()


ACQ = Acq()


HQ = {9: "scatter_resonance", 6: "saw_notch", 1: "antenna_dip", 22: "resonance_1", 25: "resonance_2", 28: "gated_resonance"}      # frequency quantities, reported in kHz


def drift_fit(S):
    """linear drift per second from the step means: q = a + b*strain + d*t + h*(unload); 0 if not separable"""
    if len(S) < 6:
        return 0.0
    t0 = min(v["t"] for v in S)
    A = np.array([[1.0, v["e"], v["t"] - t0, 1.0 if v["leg"] == "unload" else 0.0] for v in S])
    if np.linalg.matrix_rank(A) < 4:
        return 0.0
    return float(np.linalg.lstsq(A, np.array([v["q"] for v in S]), rcond=None)[0][2])


def hysteresis(track, qi, scale=1e-3, drift=False):
    """step means (hold sweeps only) per cycle, leg and target strain; per cycle: unload - load at the same
    target, H max, % of the load span, strain equivalent (H / load slope), 3 sigma of the difference,
    return to the start value; between cycles: largest load(cycle c) - load(cycle 1)"""
    g = {}
    for r in track:
        if r[15] != "hold" or r[qi] is None or r[17] is None or r[12] is None:
            continue
        k = (int(r[19] or 1), r[18], float(r[17]))
        o = g.setdefault(k, dict(step=r[16] or 0, e=[], q=[], t=[]))
        o["e"].append(r[12]); o["q"].append(r[qi] * scale); o["t"].append(r[0])
    S = {k: dict(step=o["step"], leg=k[1], e=float(np.mean(o["e"])), q=float(np.mean(o["q"])), t=float(np.mean(o["t"])), n=len(o["q"]),
                 sd=float(np.std(o["q"], ddof=1)) if len(o["q"]) > 1 else float("nan")) for k, o in g.items()}
    d_s = drift_fit(list(S.values())) if drift else 0.0
    if d_s and S:
        t0 = min(v["t"] for v in S.values())
        for v in S.values():
            v["q"] -= d_s * (v["t"] - t0)
    rows, cyc = [], []
    for c in sorted({k[0] for k in S}):
        L = {k[2]: v for k, v in S.items() if k[0] == c and k[1] == "load"}
        U = {k[2]: v for k, v in S.items() if k[0] == c and k[1] == "unload"}
        if len(L) < 2:
            continue
        le = np.array([v["e"] for v in L.values()]); lq = np.array([v["q"] for v in L.values()])
        slope = float(np.polyfit(le, lq, 1)[0])
        pr = []
        for t in sorted(U):
            if t in L:
                l, u = L[t], U[t]
                err = math.sqrt(l["sd"] ** 2 / l["n"] + u["sd"] ** 2 / u["n"])
                pr.append(dict(t=t, e=(l["e"] + u["e"]) / 2, load=l["q"], unload=u["q"], d=u["q"] - l["q"], err=err))
                rows.append([c, t, l["e"], l["q"], l["sd"], l["n"], u["e"], u["q"], u["sd"], u["n"], u["q"] - l["q"], err])
        if not pr:
            continue
        h = max(pr, key=lambda p: abs(p["d"])); span = float(lq.max() - lq.min())
        t0 = min(L, key=lambda t: L[t]["step"])
        z = next((p["d"] for p in pr if p["t"] == t0), float("nan"))
        md = float(np.mean([q["d"] for q in pr])); me = math.sqrt(sum(q["err"] ** 2 for q in pr)) / len(pr)
        cyc.append(dict(cycle=c, mean=md, mean3s=3 * me, H=h["d"], at=h["t"], pfs=100 * abs(h["d"]) / span if span else float("nan"),
                        eq=abs(h["d"] / slope) if slope else float("nan"), sig3=3 * h["err"], slope=slope, ret=z))
    L1 = {k[2]: v["q"] for k, v in S.items() if k[0] == 1 and k[1] == "load"}
    for cy in cyc:
        Lc = {k[2]: v["q"] for k, v in S.items() if k[0] == cy["cycle"] and k[1] == "load"}
        d = [Lc[t] - L1[t] for t in Lc if t in L1]
        cy["rep"] = max(d, key=abs) if d and cy["cycle"] > 1 else float("nan")
    for cy in cyc:
        cy["drift_per_min"] = d_s * 60
    return rows, cyc


def save_hysteresis(out, track):
    """hysteresis.csv: per frequency quantity, cycle and target strain, load and unload step means (kHz)"""
    lines = []
    for (qi, name), dr in [(x, d) for d in (False, True) for x in HQ.items()]:
        rows, cyc = hysteresis(track, qi, drift=dr)
        name = name + ("_drift_corrected" if dr else "")
        for r in rows:
            lines.append([name] + r)
        for c in cyc:
            lines.append([name, c["cycle"], "summary", "drift_kHz_per_min", c["drift_per_min"], "H_max_kHz", c["H"], "at_pct", c["at"], "pct_of_span", c["pfs"],
                          "strain_equiv_pct", c["eq"], "mean_kHz", c["mean"], "mean_3sigma_kHz", c["mean3s"], "3sigma_kHz", c["sig3"], "return_kHz", c["ret"], "vs_cycle1_kHz", c["rep"]])
    if lines:
        with open(os.path.join(out, "hysteresis.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["quantity", "cycle", "target_pct", "load_strain_pct", "load_kHz", "load_sd_kHz", "load_n",
                        "unload_strain_pct", "unload_kHz", "unload_sd_kHz", "unload_n", "unload_minus_load_kHz", "err_kHz"])
            w.writerows([[f"{v:.10g}" if isinstance(v, float) else v for v in r] for r in lines])


FQ = {"f_r1_Hz": 1e-3, "f_r2_Hz": 1e-3, "f_gate_Hz": 1e-3, "f_res_Hz": 1e-3, "f_saw_Hz": 1e-3, "f_dip_Hz": 1e-3,
      "Q_r1": 1, "Q_r2": 1, "Q_ring": 1, "Q": 1}


def save_tables(out, track):
    """series.csv (condition series: mean per condition value and strain), fatigue.csv (cycling checks: value at
    the low and high strain, zero shift and sensitivity per check), for the frequency and Q columns"""
    def stats(v):
        v = np.array(v, float)
        return float(v.mean()), (float(v.std(ddof=1)) if v.size > 1 else float("nan")), int(v.size)
    rows = [r for r in track if r[CI["state"]] == "hold"]
    ser = [r for r in rows if r[CI["leg"]] == "series"]
    if ser:
        with open(os.path.join(out, "series.csv"), "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["quantity", "condition", "value", "target_pct", "strain_pct", "temp_C", "mean", "sd", "n", "unit"])
            for q, sc in FQ.items():
                g = {}
                for r in ser:
                    if isinstance(r[CI[q]], float):
                        g.setdefault((r[CI["cond"]], r[CI["cond_value"]], r[CI["target_pct"]]), []).append(r)
                for (c, v, tg), R in g.items():
                    m, sd, n = stats([r[CI[q]] * sc for r in R])
                    e = [r[CI["strain_pct"]] for r in R if isinstance(r[CI["strain_pct"]], float)]
                    T = [r[CI["temp_C"]] for r in R if isinstance(r[CI["temp_C"]], float)]
                    w.writerow([q, c, v, "" if tg is None else tg, f"{np.mean(e):.5g}" if e else "", f"{np.mean(T):.4g}" if T else "",
                                f"{m:.10g}", f"{sd:.4g}", n, "kHz" if sc != 1 else ""])
    chk = [r for r in rows if r[CI["leg"]] == "check"]
    if chk:
        with open(os.path.join(out, "fatigue.csv"), "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["quantity", "cycles_done", "low_pct", "low_mean", "low_sd", "high_pct", "high_mean", "high_sd",
                                            "zero_shift_vs_first", "sensitivity_per_pct", "sensitivity_change_pct", "unit"])
            for q, sc in FQ.items():
                g = {}
                for r in chk:
                    if isinstance(r[CI[q]], float):
                        g.setdefault(int(r[CI["cycle"]] or 0), {}).setdefault(r[CI["target_pct"]], []).append(r[CI[q]] * sc)
                first = None
                for c in sorted(g):
                    if len(g[c]) < 2:
                        continue
                    (lo, L), (hi, Hh) = sorted(g[c].items())[0], sorted(g[c].items())[-1]
                    ml, sl, _ = stats(L); mh, sh, _ = stats(Hh); sens = (mh - ml) / (hi - lo) if hi != lo else float("nan")
                    first = first or (ml, sens)
                    w.writerow([q, c, lo, f"{ml:.10g}", f"{sl:.4g}", hi, f"{mh:.10g}", f"{sh:.4g}", f"{ml - first[0]:.6g}", f"{sens:.6g}",
                                f"{100 * (sens / first[1] - 1):.4g}" if first[1] else "", "kHz" if sc != 1 else ""])


def final_png(out, sweeps, track, m):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.2))
    f = np.array(sweeps[0][1]) / 1e6
    for i, s in enumerate(sweeps):
        ax[0].plot(f, 20 * np.log10(np.hypot(s[2], s[3]) + 1e-12), color=plt.cm.viridis(i / max(1, len(sweeps) - 1)), lw=0.8)
    ax[0].set(xlabel="MHz", ylabel="|S11| (dB)", title=f"{m['name']}: {len(sweeps)} sweeps")
    t = np.array([r[0] for r in track]) / 60
    q = 9 if m["mode"] == "scatter" else 6
    y = np.array([np.nan if r[q] is None else r[q] for r in track], float) / 1e6
    ax[1].plot(t, y, ".-", lw=0.8); ax[1].set(xlabel="min", ylabel=("scatter resonance" if q == 9 else "SAW notch") + " (MHz)")
    e = np.array([np.nan if r[12] is None else r[12] for r in track], float)
    if np.isfinite(e).any():
        ax[2].plot(e, y, "o", ms=3, color="0.75"); ax[2].set(xlabel="strain (%)", ylabel="MHz", title="vs strain")
    rows, cyc = hysteresis(track, q, drift=True)
    dash = ["-", "--", ":", "-."]
    for c in sorted({r[0] for r in rows}):
        R = [r for r in rows if r[0] == c]
        for leg, cl, ie, iq in (("load", "C0", 2, 3), ("unload", "C3", 6, 7)):
            ax[2].plot([r[ie] for r in R], [r[iq] / 1e3 for r in R], dash[(c - 1) % 4], color=cl, marker="o", ms=4, label=f"cycle {c} {leg}")
        ax[3].errorbar([r[2] for r in R], [r[10] for r in R], yerr=[3 * r[11] for r in R], fmt=dash[(c - 1) % 4] + "o", ms=4, capsize=2, label=f"cycle {c}")
    if rows:
        ax[2].legend(fontsize=7); ax[3].axhline(0, color="0.5", lw=0.8); ax[3].legend(fontsize=7)
        ax[3].set(xlabel="strain (%)", ylabel="unload - load (kHz), bars 3 sigma",
                  title=f"unload - load (linear drift {cyc[0]['drift_per_min'] if cyc else 0:+.2f} kHz/min removed), mean ± 3σ\n" + ", ".join(f"cycle {c['cycle']}: {c['mean']:+.1f} ± {c['mean3s']:.1f} kHz" for c in cyc))
        ax[3].title.set_fontsize(9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "final.png"), dpi=120); plt.close(fig)


def thin_idx(fs, bidx=(), nmax=1500):
    """indices kept for display: the whole span thinned to ~nmax points plus every point of the fit windows"""
    n = fs.size
    if n <= nmax + 500:
        return np.arange(n)
    keep = [np.arange(0, n, max(1, n // nmax)), [n - 1]]
    for a, b in bidx:
        if b - a <= 4000:
            keep.append(np.arange(a, b))
    return np.unique(np.concatenate(keep)).astype(int)


def load_run(p):
    sw = []
    d = os.path.join(p, "sweeps")
    for fn in sorted(os.listdir(d), key=lambda s: float(s[6:-4]) if s.startswith("sweep_") else 0):
        if fn.endswith(".csv"):
            a = np.loadtxt(os.path.join(d, fn), delimiter=",", skiprows=1, ndmin=2)
            sw.append((float(fn[6:-4]), a))
    track = A.load_track(p, TRACK_COLS)
    ev = []
    ep = os.path.join(p, "events.csv")
    if os.path.isfile(ep):
        with open(ep) as fh:
            for r in csv.DictReader(fh):
                ev.append((float(r["t_s"]), r["note"]))
    return sw, track, ev


def mcr_sweeps(source):
    def f(path):
        meta = A.load_meta(path); ref = None
        rp = os.path.join(path, "reference_s21.csv")
        if os.path.isfile(rp):
            rr = np.loadtxt(rp, delimiter=",", skiprows=1); ref = rr[:, 1] + 1j * rr[:, 2]
        out = []
        for t, a in load_run(path)[0]:
            s11 = a[:, 1] + 1j * a[:, 2]; s21 = a[:, 3] + 1j * a[:, 4] if a.shape[1] >= 5 else None
            if source == "s11" or s21 is None:
                z = s11
            elif source == "scatter" and ref is not None and len(ref) == len(s21):
                z = s21 - ref
            else:
                z = s21
            if source == "resid":                                 # background-free residual of the trace
                zz = s21 if (meta.get("mode") in ("link", "scatter") and s21 is not None) else s11
                rr, ff, db = V.analyse_res(a[:, 0], zz)
                z = np.interp(a[:, 0], ff, 10 ** (db / 20)) if ff.size else np.abs(zz)
            out.append((t, a[:, 0], z))
        return out
    return f


PAGE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "page.html")


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj):
        b = json.dumps(clean(obj), default=lambda o: None).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path); q = urllib.parse.parse_qs(u.query)
        if u.path == "/":
            b = open(PAGE_FILE, "rb").read()
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(b)))
            self.end_headers(); self.wfile.write(b)
        elif u.path == "/api/ports":
            self._json([dict(device=p["port"], desc=p["desc"]) for p in list_ports()])
        elif u.path == "/api/visa":
            self._json(V.list_visa())
        elif u.path == "/api/data":
            since = int(q.get("since", ["0"])[0])
            with ACQ.lock:
                n = len(ACQ.sweeps); reset = since > n
                self._json(dict(running=ACQ.running, busy=ACQ.busy, has_ref=ACQ.ref21 is not None, n=n, reset=reset,
                                sweeps=ACQ.sweeps[0 if reset else since:], track=ACQ.track[0 if reset else since:],
                                track_rev=ACQ.track_rev,
                                events=ACQ.events, status=ACQ.status, meta=ACQ.meta, err=ACQ.err, device=ACQ.device,
                                stage=ACQ.stage.status(), prog={k: v for k, v in ACQ.prog.items() if k != "t_roll"},
                                ref_noise=getattr(ACQ, "ref_noise", None), log=ACQ.log_lines[-8:], gate=ACQ.last_gate, res=ACQ.last_res,
                                temp=dict(mode=ACQ.temp.mode, status=ACQ.temp.status, value=ACQ.temp.at(time.time()), url=ACQ.temp.url)))
        elif u.path == "/api/compare":
            names = [n for n in q.get("names", [""])[0].split("|") if n]
            self._json(A.compare(ROOT, names, TRACK_COLS, q.get("q", ["f_r1_Hz"])[0]))
        elif u.path == "/api/runinfo":
            out = []
            if os.path.isdir(ROOT):
                for d in sorted(os.listdir(ROOT)):
                    if os.path.isdir(os.path.join(ROOT, d, "sweeps")):
                        m = A.load_meta(os.path.join(ROOT, d))
                        out.append(dict(name=d, exp=m.get("exp", ""), device=m.get("device_id", ""), config=m.get("config", ""), mode=m.get("mode", "")))
            self._json(out)
        elif u.path == "/api/runs":
            self._json(sorted(d for d in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, d, "sweeps")) and os.listdir(os.path.join(ROOT, d, "sweeps"))) if os.path.isdir(ROOT) else [])
        elif u.path == "/api/load":
            name = q.get("name", [""])[0]; p = os.path.normpath(os.path.join(ROOT, name))
            if not p.startswith(ROOT) or not os.path.isdir(os.path.join(p, "sweeps")):
                self._json(dict(err="no such run")); return
            sw, track, ev = load_run(p)
            meta = json.load(open(os.path.join(p, "meta.json"))) if os.path.isfile(os.path.join(p, "meta.json")) else dict(name=name)
            ref = None
            rp = os.path.join(p, "reference_s21.csv")
            if os.path.isfile(rp):
                rr = np.loadtxt(rp, delimiter=",", skiprows=1); ref = rr[:, 1] + 1j * rr[:, 2]
            out = []
            Bm = meta.get("bands") or []; last_full = sw[-1][1] if sw else None
            for i, (t, s) in enumerate(sw):
                bi = [(int(np.searchsorted(s[:, 0], fa)), int(np.searchsorted(s[:, 0], fb, side="right"))) for fa, fb in Bm]
                sw[i] = (t, s[thin_idx(s[:, 0], bi)]); s = sw[i][1]
                extra = None
                if s.shape[1] >= 5:
                    s21 = s[:, 3] + 1j * s[:, 4]
                    extra = (20 * np.log10(np.abs(s21 - ref) + 1e-12) if (ref is not None and len(ref) == len(s21) and meta.get("mode") == "scatter") else 20 * np.log10(np.abs(s21) + 1e-12)).round(3).tolist()
                out.append((t, s[:, 0].tolist(), s[:, 1].round(5).tolist(), s[:, 2].round(5).tolist(), extra))
            gt = rs = None
            if sw:
                a = last_full; s11 = a[:, 1] + 1j * a[:, 2]; s21 = a[:, 3] + 1j * a[:, 4] if a.shape[1] >= 5 else None
                src = meta.get("rsrc", "auto"); src = src if src != "auto" else {"link": "s21", "scatter": "scatter"}.get(meta.get("mode"), "s11")
                z = s11 if (src == "s11" or s21 is None) else (s21 - ref if (src == "scatter" and ref is not None and len(ref) == len(s21)) else s21)
                B = meta.get("bands") or []
                RESm = V.saw_resonances if (meta.get("fit") == "complex" and (src == "s11" or s21 is None)) else V.analyse_res
                if len(B) > 1:
                    RF, RD = [], []
                    for fa, fb in B[:2]:
                        sel = (a[:, 0] >= fa - 1) & (a[:, 0] <= fb + 1)
                        _, rf, rdb = RESm(a[sel, 0], z[sel], None, None, 1) if sel.sum() >= 30 else ([], np.zeros(0), np.zeros(0))
                        RF += (rf / 1e6).round(6).tolist() + [None]; RD += np.round(rdb, 2).tolist() + [None]
                    rs = dict(f=RF, dB=RD, src=src)
                else:
                    if len(B) == 1:
                        sel = (a[:, 0] >= B[0][0] - 1) & (a[:, 0] <= B[0][1] + 1); a, z = a[sel], z[sel]
                    rr, rf, rdb = RESm(a[:, 0], z, meta.get("rf1"), meta.get("rf2"), meta.get("npk", 2))
                    rs = dict(f=(rf / 1e6).round(6).tolist(), dB=np.round(rdb, 2).tolist(), src=src)
                if meta.get("gate"):
                    sel = (a[:, 0] >= B[0][0] - 1) & (a[:, 0] <= B[0][1] + 1) if B else np.ones(a.shape[0], bool)
                    g = V.gate(a[sel, 0], z[sel], meta["gt1"], meta["gt2"]); gt = dict(t=g["t"], h=g["h_dB"], t1=meta["gt1"] * 1e6, t2=meta["gt2"] * 1e6)
            self._json(dict(sweeps=out, track=track, events=ev, meta=meta, gate=gt, res=rs))
        elif u.path.startswith("/files/"):
            rel = urllib.parse.unquote(u.path[7:]); p = os.path.normpath(os.path.join(ROOT, rel))
            if not p.startswith(ROOT):
                self.send_error(403); return
            if os.path.isdir(p):
                items = "".join(f'<a href="{urllib.parse.quote(f)}">{f}</a><br>' for f in sorted(os.listdir(p)))
                b = f"<html><body style='font-family:system-ui'>{items}</body></html>".encode()
                self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers(); self.wfile.write(b); return
            if not os.path.isfile(p):
                self.send_error(404); return
            ct = "image/png" if p.endswith(".png") else "text/csv" if p.endswith(".csv") else "application/json" if p.endswith(".json") else "application/octet-stream"
            b = open(p, "rb").read(); self.send_response(200); self.send_header("Content-Type", ct); self.send_header("Content-Length", str(len(b)))
            self.end_headers(); self.wfile.write(b)
        else:
            self.send_error(404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0)); body = json.loads(self.rfile.read(n) or b"{}")
        st = ACQ.stage
        try:
            if self.path == "/api/start":
                self._json(dict(err=ACQ.start(body)))
            elif self.path == "/api/ref":
                self._json(dict(err=ACQ.reference(body)))
            elif self.path == "/api/stop":
                if ACQ.prog.get("active"):
                    ACQ.abort()                     # stopping the measurement also ends a running program
                ACQ.stop(); self._json(dict(err=""))
            elif self.path == "/api/mark":
                ACQ.mark(body.get("note", "")); self._json(dict(err=""))
            elif self.path == "/api/stage/connect":
                st.connect(body.get("port") or None, bool(body.get("simulate"))); ACQ.log("stage connected"); self._json(dict(err=""))
            elif self.path == "/api/stage/disconnect":
                if ACQ.prog["active"]:
                    self._json(dict(err="abort the program first")); return
                st.close(); self._json(dict(err=""))
            elif self.path == "/api/stage/config":
                for k in ("L0", "feed", "max_strain", "scale"):
                    if str(body.get(k, "")).strip() != "" and float(body[k]) > 0:
                        st.cfg[k] = float(body[k])
                for k in ("sx", "sy"):
                    if k in body:
                        st.cfg[k] = 1.0 if float(body[k]) >= 0 else -1.0
                try:
                    json.dump({k: st.cfg[k] for k in ("L0", "feed", "sx", "sy", "max_strain", "scale")}, open(st._settings, "w"), indent=1)
                except Exception:
                    pass
                self._json(dict(err=""))
            elif self.path == "/api/stage/zero":
                if not st.dev:
                    self._json(dict(err="stage not connected")); return
                st.dev.set_zero(); st.cfg["x0"], st.cfg["y0"] = 0.0, 0.0
                ACQ.log(f"zero strain set here: X 0, Y 0 (L0 {st.cfg['L0']} mm)"); self._json(dict(err=""))
            elif self.path == "/api/stage/jog":
                if not st.dev or ACQ.prog["active"]:
                    self._json(dict(err="stage not connected or a program is running")); return
                step = float(body.get("step") or 0.1); sg = 1.0 if float(body.get("dir", 1)) >= 0 else -1.0; ax = body.get("axis", "X")
                if ax in ("X", "Y"):
                    st.dev.jog(ax, sg * step / st.cfg["scale"], st.cfg["feed"] / st.cfg["scale"])
                else:
                    p = st.dev.pos; k = 1.0 if ax == "S" else -1.0
                    threading.Thread(target=st.dev.move_xy, args=(p[0] + k * st.cfg["sx"] * step / 2 / st.cfg["scale"], p[1] + k * st.cfg["sy"] * step / 2 / st.cfg["scale"], st.cfg["feed"] / st.cfg["scale"]), daemon=True).start()
                self._json(dict(err=""))
            elif self.path == "/api/stage/goto":
                if ACQ.prog["active"]:
                    self._json(dict(err="a program is running")); return
                e = float(body["strain"])
                if st.cfg["x0"] is None or abs(e) > st.cfg["max_strain"]:
                    self._json(dict(err="set zero strain first" if st.cfg["x0"] is None else "beyond the strain limit")); return
                threading.Thread(target=lambda: _safe(st.goto, e), daemon=True).start(); self._json(dict(err=""))
            elif self.path == "/api/stage/stop":
                ACQ.abort(); ACQ.log("STAGE STOP (feed hold + reset)"); self._json(dict(err=""))
            elif self.path == "/api/stage/unlock":
                st.dev and st.dev.unlock(); self._json(dict(err=""))
            elif self.path == "/api/stage/home":
                st.dev and threading.Thread(target=st.dev.home, daemon=True).start(); self._json(dict(err=""))
            elif self.path == "/api/program":
                self._json(dict(err=ACQ.program(body)))
            elif self.path == "/api/roll/preview":
                knots, need, warn = ACQ.roll_check(body)
                self._json(dict(err="", t=[k[0] for k in knots], e=[k[1] for k in knots], need=need, warn=warn))
            elif self.path == "/api/roll":
                self._json(dict(err=ACQ.roll(body)))
            elif self.path == "/api/series":
                self._json(dict(err=ACQ.series(body)))
            elif self.path == "/api/ramps":
                self._json(dict(err=ACQ.ramps(body)))
            elif self.path == "/api/invert":
                self._json(dict(err="", **A.invert(ROOT, TRACK_COLS, body)))
            elif self.path == "/api/cycle":
                self._json(dict(err=ACQ.cycling(body)))
            elif self.path == "/api/next":
                ACQ.next_evt.set(); self._json(dict(err=""))
            elif self.path == "/api/temp":
                if body.get("sim"):
                    ACQ.temp.set_sim(body["sim"])
                ACQ.temp.set(body.get("mode"), body.get("value"), body.get("url")); self._json(dict(err="", simp=ACQ.temp.simp))
            elif self.path == "/api/mcr":
                self._json(dict(err="", **A.mcr(ROOT, TRACK_COLS, mcr_sweeps(body.get("source", "s11")), body)))
            elif self.path == "/api/abort":
                ACQ.abort(); self._json(dict(err=""))
            else:
                self.send_error(404)
        except Exception as ex:
            self._json(dict(err=str(ex)))


def _safe(fn, *a):
    try:
        fn(*a)
    except Exception as ex:
        ACQ.err = str(ex); ACQ.log(str(ex))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8076); ap.add_argument("--host", default="0.0.0.0")
    a = ap.parse_args(); os.makedirs(ROOT, exist_ok=True)
    print(f"open http://localhost:{a.port}  (runs saved under {ROOT})")
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()
