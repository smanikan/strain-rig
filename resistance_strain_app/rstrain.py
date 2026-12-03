"""rstrain.py -- resistance of a printed line under strain: GRBL strain stage + Keithley 2450.

Run:  python rstrain.py [--port 8078]   then open http://localhost:8078

Strain = (opening of the two grips) / L0, in percent.  L0 is the free length of the sample between the grips at
zero strain.  "Set zero strain here" makes the present grip position X 0, Y 0, so X and Y are the grip travel
from zero strain.  Both grips move outward by half the elongation each.
"""
import argparse, csv, json, math, os, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np

from stage import Grbl, SimGrbl, StageError, list_ports
from smu import K2450, SimSmu, SmuError, list_resources

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = os.path.join(HERE, "settings.json")
GRBL_MIN_F = 1.0          # mm/min: GRBL 1.1 runs any slower feed at this rate
COLS = ["t_s", "strain_pct", "x_mm", "y_mm", "R_ohm", "V_V", "I_A", "dR_R0_pct", "phase", "cycle", "target_pct"]


def fnum(v, d=None):
    try:
        if v is None or str(v).strip() == "":
            return d
        return float(v)
    except (TypeError, ValueError):
        return d


# ---------------------------------------------------------------- stage
class Stage:
    def __init__(self, log):
        self.log = log; self.dev = None; self.moving = False
        # scale: real travel of a grip in mm for 1 mm commanded.  1 if the steps/mm of the controller are right;
        # 10 if a commanded 1 mm moves the grip 1 cm.  Everything typed and shown in the page is in real mm.
        self.cfg = dict(L0=20.0, feed=60.0, sx=-1.0, sy=1.0, zeroed=False, max_strain=60.0, scale=1.0)
        try:
            saved = json.load(open(SETTINGS))
            for k in ("L0", "feed", "sx", "sy", "max_strain", "scale"):
                if isinstance(saved.get(k), (int, float)) and (k in ("sx", "sy") or saved[k] > 0):
                    self.cfg[k] = float(saved[k])
        except Exception:
            pass

    def save(self):
        try:
            json.dump({k: self.cfg[k] for k in ("L0", "feed", "sx", "sy", "max_strain", "scale")}, open(SETTINGS, "w"), indent=1)
        except Exception:
            pass

    def connect(self, port, simulate):
        self.close()
        self.dev = SimGrbl(log=self.log) if simulate else Grbl(port, 115200, log=self.log)
        self.cfg["zeroed"] = False

    def close(self):
        if self.dev:
            self.dev.close(); self.dev = None

    def zero(self):
        """zero strain here: the present position becomes X 0, Y 0"""
        if not self.dev:
            raise StageError("stage not connected")
        self.dev.set_zero(); self.cfg["zeroed"] = True

    def strain_of(self, x, y):
        c = self.cfg
        if not c["zeroed"] or not c["L0"]:
            return None
        return (c["sx"] * x + c["sy"] * y) * c["scale"] / c["L0"] * 100.0        # x, y: controller coordinates

    def xy(self, e):
        c = self.cfg; d = e / 100.0 * c["L0"]                 # total elongation in mm; each grip takes half
        return c["sx"] * d / 2.0 / c["scale"], c["sy"] * d / 2.0 / c["scale"]     # controller coordinates

    def at(self, t):
        if not self.dev:
            return None, None, None
        h = list(self.dev.hist)[-3000:]
        if len(h) < 2:
            p = self.dev.pos; k = self.cfg["scale"]; return self.strain_of(p[0], p[1]), p[0] * k, p[1] * k
        a = np.array(h); k = self.cfg["scale"]
        x = float(np.interp(t, a[:, 0], a[:, 1])); y = float(np.interp(t, a[:, 0], a[:, 2]))
        return self.strain_of(x, y), x * k, y * k                             # real mm

    def now(self):
        if not self.dev:
            return None
        p = self.dev.pos; return self.strain_of(p[0], p[1])

    def goto(self, e, stop_evt=None, feed=None):
        c = self.cfg
        if not self.dev:
            raise StageError("stage not connected")
        if not c["zeroed"]:
            raise StageError("set zero strain first")
        if abs(e) > c["max_strain"]:
            raise StageError(f"{e:.2f} % exceeds the strain limit {c['max_strain']} %")
        x, y = self.xy(e); self.moving = True
        try:
            self.dev.move_xy(x, y, (feed or c["feed"]) / c["scale"], stop_evt)
        finally:
            self.moving = False

    def status(self):
        if not self.dev:
            return dict(connected=False, cfg=self.cfg)
        p = self.dev.pos; e = self.strain_of(p[0], p[1])
        return dict(connected=True, state=self.dev.state, pos=[round(v * self.cfg["scale"], 4) for v in p], moving=self.moving,
                    strain=None if e is None else round(e, 4), cfg=self.cfg, sim=isinstance(self.dev, SimGrbl),
                    gs={k: v for k, v in getattr(self.dev, "gs", {}).items() if k in (100, 101, 110, 111, 120, 121)})


def dwell_lines(dt):
    out = []
    while dt > 1e-3:
        d = min(dt, 60.0); out.append(f"G4 P{d:.3f}"); dt -= d
    return out


def seg_lines(xa, ya, xb, yb, dt):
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
    dist = math.hypot(xb - xa, yb - ya)
    if dt <= 0 or dist / dt * 60.0 >= GRBL_MIN_F:
        return seg_lines(xa, ya, xb, yb, dt)
    n = max(1, int(math.ceil(dt / chunk))); out = []; px, py = xa, ya
    for i in range(1, n + 1):
        qx, qy = xa + (xb - xa) * i / n, ya + (yb - ya) * i / n
        out += seg_lines(px, py, qx, qy, dt / n); px, py = qx, qy
    return out


# ---------------------------------------------------------------- acquisition
class App:
    def __init__(self):
        self.lock = threading.Lock(); self.logs = []
        self.stage = Stage(self.log); self.smu = None
        self.rows = []; self.recording = False; self.out = None; self.fh = None; self.wr = None; self.t0 = None
        self.R0 = None; self.last = None; self.err = ""; self.interval = 0.2
        self.phase = dict(phase="idle", cycle="", target="", text="")
        self.prog = dict(active=False, kind="", text="")
        self.pstop = threading.Event(); self.cyc = None; self.steps = []

    def log(self, s):
        with self.lock:
            self.logs.append(time.strftime("%H:%M:%S ") + str(s)); self.logs = self.logs[-300:]

    # ---- SMU
    def smu_connect(self, resource, simulate):
        self.smu_close()
        self.smu = SimSmu(self.stage.now, log=self.log) if simulate else K2450(resource, log=self.log)
        self.log(f"SMU connected: {self.smu.idn}")

    def smu_close(self):
        if self.smu:
            self.smu.close(); self.smu = None

    def smu_config(self, p):
        if not self.smu:
            raise SmuError("SMU not connected")
        mode = "V" if str(p.get("mode", "I")).upper().startswith("V") else "I"
        level = fnum(p.get("level"), 1e-3 if mode == "I" else 0.1); limit = fnum(p.get("limit"), 2.0 if mode == "I" else 0.01)
        self.smu.configure(mode=mode, level=level, limit=limit, four_wire=bool(p.get("four_wire", True)), nplc=fnum(p.get("nplc"), 1.0))
        self.log(f"SMU: source {'current' if mode == 'I' else 'voltage'} {level:g} {'A' if mode == 'I' else 'V'}, limit {limit:g} "
                 f"{'V' if mode == 'I' else 'A'}, {'4-wire' if p.get('four_wire', True) else '2-wire'}, NPLC {fnum(p.get('nplc'), 1.0):g}")

    def read_once(self):
        if not self.smu:
            raise SmuError("SMU not connected")
        t = time.time(); V, I = self.smu.read()
        R = V / I if I else float("nan")
        e, x, y = self.stage.at(t)
        self.last = dict(t=t, R=R, V=V, I=I, strain=e)
        return self.last

    def take_r0(self, n):
        v = [self.read_once()["R"] for _ in range(max(1, int(n)))]
        self.R0 = float(np.mean(v)); self.log(f"R0 = {self.R0:.6g} ohm (mean of {len(v)} readings, sd {np.std(v):.3g})")
        if self.out:
            json.dump(dict(R0=self.R0, n=len(v), t=time.time()), open(os.path.join(self.out, "R0.json"), "w"))

    # ---- recording
    def rec_start(self, p):
        if self.recording:
            return "already recording"
        if not self.smu or not self.smu.cfg:
            return "connect and configure the SMU first"
        if not self.smu.on:
            self.smu.output(True)
        name = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(p.get("name") or "run"))[:40]
        self.out = os.path.join(HERE, "runs", time.strftime("%Y%m%d_%H%M%S_") + name); os.makedirs(self.out, exist_ok=True)
        self.interval = max(0.02, fnum(p.get("interval"), 0.2))
        with self.lock:
            self.rows = []; self.steps = []
        self.t0 = time.time(); self.err = ""
        self.fh = open(os.path.join(self.out, "data.csv"), "w", newline=""); self.wr = csv.writer(self.fh); self.wr.writerow(COLS)
        json.dump(dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), name=name, interval_s=self.interval, smu=self.smu.cfg, smu_idn=self.smu.idn,
                       stage=self.stage.cfg, R0=self.R0, note=str(p.get("note") or "")), open(os.path.join(self.out, "meta.json"), "w"), indent=1)
        self.recording = True
        threading.Thread(target=self._loop, daemon=True).start()
        self.log(f"recording to {self.out}"); return ""

    def _loop(self):
        nflush = 0
        while self.recording:
            t = time.time()
            try:
                V, I = self.smu.read()
            except Exception as ex:
                self.err = f"SMU: {ex}"; self.log(f"recording stopped: {ex}"); self.recording = False; break
            tm = (t + time.time()) / 2.0
            R = V / I if I else float("nan")
            e, x, y = self.stage.at(tm)
            ph = dict(self.phase)
            cyc = ph["cycle"]
            c = self.cyc
            if ph["phase"] == "cycling" and c:
                cyc = c["c0"] + min(c["k"], int((tm - c["t"]) / c["Tc"]) + 1)
            if self.R0 is None and e is not None and abs(e) < 0.02:
                self.R0 = R; self.log(f"R0 = {R:.6g} ohm (first reading at zero strain)")
            d = None if not self.R0 else (R / self.R0 - 1) * 100.0
            row = [round(tm - self.t0, 4), None if e is None else round(e, 5), None if x is None else round(x, 4), None if y is None else round(y, 4),
                   R, V, I, None if d is None else round(d, 6), ph["phase"], cyc, ph["target"]]
            with self.lock:
                self.rows.append(row)
            self.wr.writerow(["" if v is None else v for v in row]); nflush += 1
            if nflush >= 20:
                self.fh.flush(); nflush = 0
            self.last = dict(t=tm, R=R, V=V, I=I, strain=e)
            dt = self.interval - (time.time() - t)
            if dt > 0:
                time.sleep(dt)
        try:
            self.fh.close()
        except Exception:
            pass

    def rec_stop(self):
        if not self.recording and not self.out:
            return ""
        self.recording = False; time.sleep(min(1.0, self.interval + 0.3))
        try:
            self.summary()
        except Exception as ex:
            self.log(f"summary failed: {ex}")
        self.log("recording stopped"); return ""

    def summary(self):
        with self.lock:
            rows = [r for r in self.rows if r[1] is not None]; steps = list(self.steps)
        if not rows or not self.out:
            return
        e = np.array([r[1] for r in rows], float); R = np.array([r[4] for r in rows], float); t = np.array([r[0] for r in rows], float)
        R0 = self.R0 or float(R[np.argmin(np.abs(e))])
        s = dict(R0_ohm=R0, n=len(rows), duration_s=float(t[-1] - t[0]), strain_min_pct=float(e.min()), strain_max_pct=float(e.max()),
                 R_min_ohm=float(np.nanmin(R)), R_max_ohm=float(np.nanmax(R)))
        ok = np.isfinite(R)
        if e[ok].max() - e[ok].min() > 0.05:
            a, b = np.polyfit(e[ok] / 100.0, R[ok] / R0 - 1.0, 1)
            s["gauge_factor"] = float(a); s["gauge_factor_note"] = "slope of dR/R0 against strain (as a fraction), all readings"
        cyc = sorted({r[9] for r in rows if isinstance(r[9], int) and r[8] in ("cycling", "check")})
        if cyc:
            with open(os.path.join(self.out, "cycles.csv"), "w", newline="") as f:
                w = csv.writer(f); w.writerow(["cycle", "R_at_low_ohm", "R_at_high_ohm", "dR_R0_low_pct", "dR_R0_high_pct"])
                for c in cyc:
                    m = [r for r in rows if r[9] == c and r[8] == "cycling"]
                    if len(m) < 4:
                        continue
                    ee = np.array([r[1] for r in m]); rr = np.array([r[4] for r in m]); lo, hi = rr[np.argmin(ee)], rr[np.argmax(ee)]
                    w.writerow([c, lo, hi, (lo / R0 - 1) * 100, (hi / R0 - 1) * 100])
        if steps:
            with open(os.path.join(self.out, "steps.csv"), "w", newline="") as f:
                w = csv.writer(f); w.writerow(["step", "target_pct", "strain_pct", "R_mean_ohm", "R_sd_ohm", "dR_R0_pct", "n", "leg", "repeat"])
                for q in steps:
                    w.writerow([q["step"], q["target"], q["strain"], q["R"], q["sd"], (q["R"] / R0 - 1) * 100, q["n"], q["leg"], q["rep"]])
        json.dump(s, open(os.path.join(self.out, "summary.json"), "w"), indent=1)
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig, ax = plt.subplots(3, 1, figsize=(8, 9))
            ax[0].plot(t, e, lw=1.2, color="#0072B2"); ax[0].set_ylabel("strain (%)")
            ax[1].plot(t, R, lw=1.2, color="#D55E00"); ax[1].set_ylabel("R (ohm)"); ax[1].set_xlabel("time (s)")
            ax[2].plot(e, (R / R0 - 1) * 100, lw=0.9, color="#333333"); ax[2].set_xlabel("strain (%)"); ax[2].set_ylabel("ΔR/R0 (%)")
            for a_ in ax:
                a_.grid(alpha=0.25)
            fig.tight_layout(); fig.savefig(os.path.join(self.out, "summary.png"), dpi=130); plt.close(fig)
        except Exception as ex:
            self.log(f"no summary figure: {ex}")

    # ---- programs
    def set_phase(self, phase, cycle="", target="", text=""):
        self.phase = dict(phase=phase, cycle=cycle, target=target, text=text)
        if text:
            self.prog["text"] = text

    def _ready(self):
        if self.prog["active"]:
            return "a program is already running"
        if not self.stage.dev:
            return "stage not connected"
        if not self.stage.cfg["zeroed"]:
            return "set zero strain first (grips at the unstretched length)"
        if not self.recording:
            return "start the recording first"
        return ""

    def _begin(self, kind, meta):
        self.pstop.clear(); self.prog = dict(active=True, kind=kind, text="")
        json.dump(dict(kind=kind, stage=self.stage.cfg, **meta), open(os.path.join(self.out, f"program_{kind}_{time.strftime('%H%M%S')}.json"), "w"), indent=1)

    def _finish(self, p, label):
        try:
            if p.get("back_to_zero") and not self.pstop.is_set():
                self.set_phase("move", target=0.0, text="back to zero strain"); self.stage.goto(0.0, self.pstop)
        except Exception as ex:
            self.log(f"{label}: {ex}")
        self.set_phase("idle", text=self.prog.get("text", "")); self.prog["active"] = False; self.cyc = None
        if p.get("stop_after"):
            self.rec_stop()

    def _hold(self, seconds, step, target, leg, rep):
        """stay for 'seconds'; the mean of the readings taken in that time is the value of this step"""
        t_a = time.time() - self.t0
        if self.pstop.wait(seconds):
            return
        t_b = time.time() - self.t0
        with self.lock:
            m = [r for r in self.rows if t_a <= r[0] <= t_b]
        if m:
            R = np.array([r[4] for r in m], float); e = [r[1] for r in m if r[1] is not None]
            self.steps.append(dict(step=step, target=target, strain=float(np.mean(e)) if e else None, R=float(np.nanmean(R)), sd=float(np.nanstd(R)), n=len(m), leg=leg, rep=rep))

    def steps_prog(self, p):
        e = self._ready()
        if e:
            return e
        lo, hi, de = fnum(p.get("lo"), 0.0), fnum(p.get("hi")), abs(fnum(p.get("step"), 5.0))
        if hi is None or de <= 0:
            return "give the highest strain and the step"
        settle, hold, reps = fnum(p.get("settle"), 5.0), fnum(p.get("hold"), 5.0), max(1, int(fnum(p.get("repeats"), 1)))
        n = int(round(abs(hi - lo) / de)); up = [lo + (hi - lo) * i / max(n, 1) for i in range(n + 1)]
        seq = [(x, "up") for x in up] + ([(x, "down") for x in up[-2::-1]] if p.get("and_back", True) else [])
        st = self.stage
        if max(abs(lo), abs(hi)) > st.cfg["max_strain"]:
            return f"beyond the strain limit {st.cfg['max_strain']} %"
        self._begin("steps", dict(lo=lo, hi=hi, step=de, settle=settle, hold=hold, repeats=reps, and_back=bool(p.get("and_back", True))))

        def job():
            try:
                k = 0
                for r in range(1, reps + 1):
                    for x, leg in seq:
                        if self.pstop.is_set():
                            break
                        k += 1
                        self.set_phase("move", cycle=r, target=round(x, 4), text=f"repeat {r}/{reps}: to {x:g} %"); st.goto(x, self.pstop)
                        self.set_phase("settle", cycle=r, target=round(x, 4), text=f"repeat {r}/{reps}: {x:g} %, settling {settle:g} s")
                        if self.pstop.wait(settle):
                            break
                        self.set_phase("hold", cycle=r, target=round(x, 4), text=f"repeat {r}/{reps}: {x:g} %, reading {hold:g} s")
                        self._hold(hold, k, round(x, 4), leg, r)
                self.prog["text"] = "steps finished" if not self.pstop.is_set() else "steps aborted"
            except Exception as ex:
                self.err = f"steps: {ex}"; self.log(f"steps stopped: {ex}")
            finally:
                self._finish(p, "steps")
        threading.Thread(target=job, daemon=True).start(); return ""

    def geometry(self, lo, hi, rate):
        st = self.stage; (xa, ya), (xb, yb) = st.xy(lo), st.xy(hi)
        d = math.hypot(xb - xa, yb - ya); tl = abs(hi - lo) / rate; F = d / tl * 60.0
        gs = getattr(st.dev, "gs", {}); lim = min(gs.get(110, math.inf), gs.get(111, math.inf))
        ax = F * max(abs(xb - xa), abs(yb - ya)) / max(d, 1e-9)
        if math.isfinite(lim) and ax > 0.8 * lim:
            raise StageError(f"{rate:g} %/s needs {ax:.0f} mm/min per grip, GRBL max is {lim:.0f}: lower the rate")
        return xa, ya, xb, yb, tl, F

    def cycling(self, p):
        e = self._ready()
        if e:
            return e
        lo, hi = fnum(p.get("lo"), 0.0), fnum(p.get("hi")); N = max(1, int(fnum(p.get("cycles"), 100))); K = max(1, int(fnum(p.get("block"), 50)))
        rate = fnum(p.get("rate"), 2.0); pause = fnum(p.get("pause"), 0.0)
        if hi is None or hi == lo or not rate or rate <= 0:
            return "give the low and high strain and a rate above zero"
        st = self.stage; L0 = st.cfg["L0"]
        if max(abs(lo), abs(hi)) > st.cfg["max_strain"]:
            return f"beyond the strain limit {st.cfg['max_strain']} %"
        try:
            xa, ya, xb, yb, tl, F = self.geometry(lo, hi, rate)
        except StageError as ex:
            return str(ex)
        self._begin("cycling", dict(lo=lo, hi=hi, cycles=N, block=K, rate_pct_s=rate, pause_s=pause, feed_mm_min=F,
                                    elongation_mm=dict(lo=lo / 100 * L0, hi=hi / 100 * L0), scale=st.cfg["scale"],
                                    grip_xy_mm=dict(lo=[xa * st.cfg["scale"], ya * st.cfg["scale"]], hi=[xb * st.cfg["scale"], yb * st.cfg["scale"]])))
        self.log(f"cycling {lo:g} <-> {hi:g} % with L0 = {L0:g} mm: elongation {lo / 100 * L0:.3f} <-> {hi / 100 * L0:.3f} mm, "
                 f"X {xa * st.cfg['scale']:.3f} <-> {xb * st.cfg['scale']:.3f} mm, Y {ya * st.cfg['scale']:.3f} <-> {yb * st.cfg['scale']:.3f} mm"
                 + (f" (commanded 1/{st.cfg['scale']:g} of that)" if st.cfg["scale"] != 1 else "") + f", {2 * tl + 2 * pause:.1f} s per cycle")

        def job():
            try:
                done = 0
                self.set_phase("move", cycle=0, target=lo, text=f"to {lo:g} %"); st.goto(lo, self.pstop)
                leg = ramp_lines(xa, ya, xb, yb, tl) + dwell_lines(pause) + ramp_lines(xb, yb, xa, ya, tl) + dwell_lines(pause)
                Tc = 2 * tl + 2 * pause
                while done < N and not self.pstop.is_set() and self.recording:
                    k = min(K, N - done); t_c = time.time()
                    self.cyc = dict(t=t_c, c0=done, Tc=Tc, k=k)
                    self.set_phase("cycling", cycle=done + 1, target=hi, text=f"cycles {done + 1}–{done + k} of {N} ({Tc:.1f} s each)")
                    st.dev.stream(leg * k, self.pstop); st.dev.wait_idle(self.pstop, timeout=k * Tc * 2 + 300)
                    T_meas = (time.time() - t_c) / k
                    with self.lock:                                   # acceleration stretches a cycle: correct the cycle numbers
                        for row in self.rows:
                            tt = row[0] + self.t0
                            if row[8] == "cycling" and t_c <= tt <= t_c + k * T_meas + 1:
                                row[9] = done + min(k, int((tt - t_c) / T_meas) + 1)
                    done += k; self.log(f"cycling: {done}/{N} cycles, {T_meas:.2f} s per cycle")
                self.prog["text"] = f"cycling finished: {done} cycles" if not self.pstop.is_set() else f"cycling aborted after about {done} cycles"
            except Exception as ex:
                self.err = f"cycling: {ex}"; self.log(f"cycling stopped: {ex}")
            finally:
                self._finish(p, "cycling")
        threading.Thread(target=job, daemon=True).start(); return ""

    def abort(self):
        self.pstop.set()
        if self.stage.dev:
            self.stage.dev.stop()
            if isinstance(self.stage.dev, Grbl):
                time.sleep(1.5)
                try:
                    self.stage.dev.cmd("G21"); self.stage.dev.cmd("G90")
                except Exception:
                    pass
        self.log("abort: motion stopped"); return ""

    def state(self, since):
        with self.lock:
            n = len(self.rows); rows = self.rows[since:since + 4000]; logs = list(self.logs[-80:])
        if since == 0 and n > 6000:                         # first load of a long run: thin it out
            stp = n // 3000 + 1
            with self.lock:
                rows = self.rows[::stp]
            nxt = n
        else:
            nxt = since + len(rows)
        last = self.last
        return dict(stage=self.stage.status(), smu=dict(connected=bool(self.smu), idn=getattr(self.smu, "idn", ""), cfg=getattr(self.smu, "cfg", None),
                                                        on=getattr(self.smu, "on", False), sim=isinstance(self.smu, SimSmu)),
                    rec=dict(on=self.recording, out=self.out, n=n, interval=self.interval), R0=self.R0, last=last, prog=self.prog, phase=self.phase,
                    err=self.err, logs=logs, next=nxt, steps=self.steps[-200:],
                    rows=[[r[0], r[1], r[4], r[7], r[8], r[9]] for r in rows])


APP = App()


def clean(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj):
        b = json.dumps(clean(obj)).encode(); self.send_response(200)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.send_header("Cache-Control", "no-store")
        self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path == "/":
            b = open(os.path.join(HERE, "page.html"), "rb").read(); self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        elif u.path == "/api/ports":
            self._json(dict(serial=list_ports(), visa=list_resources()))
        elif u.path == "/api/state":
            self._json(APP.state(int(q.get("since", ["0"])[0])))
        else:
            self.send_error(404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0); body = json.loads(self.rfile.read(n) or b"{}"); st = APP.stage; p = self.path
        try:
            if p == "/api/stage/connect":
                st.connect(body.get("port") or None, bool(body.get("simulate"))); APP.log("stage connected: set zero strain before any program"); e = ""
            elif p == "/api/stage/disconnect":
                e = "abort the program first" if APP.prog["active"] else (st.close() or "")
            elif p == "/api/stage/config":
                for k in ("L0", "feed", "max_strain", "scale"):
                    v = fnum(body.get(k))
                    if v is not None and v > 0:
                        st.cfg[k] = v
                for k in ("sx", "sy"):
                    if k in body:
                        st.cfg[k] = 1.0 if float(body[k]) >= 0 else -1.0
                st.save()
                e = ""
            elif p == "/api/stage/zero":
                if APP.prog["active"]:
                    e = "a program is running"
                else:
                    st.zero(); APP.log(f"zero strain set here: X 0, Y 0 (free length L0 = {st.cfg['L0']:g} mm)"); e = ""
            elif p == "/api/stage/jog":
                if not st.dev or APP.prog["active"]:
                    e = "stage not connected or a program is running"
                else:
                    step = fnum(body.get("step"), 0.1); sg = 1.0 if float(body.get("dir", 1)) >= 0 else -1.0; ax = body.get("axis", "X")
                    if ax in ("X", "Y"):
                        st.dev.jog(ax, sg * step / st.cfg["scale"], st.cfg["feed"] / st.cfg["scale"])
                    else:                                         # both grips: apart (S) or together (R) by 'step' mm in total
                        q = st.dev.pos; k = 1.0 if ax == "S" else -1.0
                        threading.Thread(target=st.dev.move_xy, args=(q[0] + k * st.cfg["sx"] * step / 2 / st.cfg["scale"], q[1] + k * st.cfg["sy"] * step / 2 / st.cfg["scale"], st.cfg["feed"] / st.cfg["scale"]), daemon=True).start()
                    if st.cfg["zeroed"]:
                        APP.log("jogged after the zero was set: the strain shown includes this move")
                    e = ""
            elif p == "/api/stage/goto":
                if APP.prog["active"]:
                    e = "a program is running"
                else:
                    x = fnum(body.get("e"), 0.0); APP.pstop.clear()
                    threading.Thread(target=lambda: _safe(st.goto, x, APP.pstop), daemon=True).start(); e = ""
            elif p == "/api/stage/calib":
                ax = body.get("axis", "X"); n = 100 if ax == "X" else 101
                cmdd, meas = fnum(body.get("commanded")), fnum(body.get("measured"))
                if not st.dev or APP.prog["active"]:
                    e = "stage not connected or a program is running"
                elif not cmdd or not meas or cmdd <= 0 or meas <= 0:
                    e = "give the commanded and the measured travel in mm (both above zero)"
                elif n not in st.dev.gs:
                    e = "the steps/mm of this controller could not be read"
                else:
                    old = st.dev.gs[n]; new = old * cmdd / meas
                    if not 0.02 < new / old < 50:
                        e = f"that would change steps/mm by a factor {new / old:.3f}: check the two numbers"
                    else:
                        st.dev.set_setting(n, new)
                        APP.log(f"{ax}: steps/mm ${n} changed from {old:.3f} to {new:.3f} (commanded {cmdd:g} mm, measured {meas:g} mm)"); e = ""
            elif p == "/api/stage/unlock":
                st.dev.unlock(); st.dev.cmd("G21"); st.dev.cmd("G90"); e = ""
            elif p == "/api/stage/home":
                threading.Thread(target=lambda: _safe(st.dev.home), daemon=True).start(); st.cfg["zeroed"] = False; e = ""
            elif p == "/api/smu/connect":
                APP.smu_connect(body.get("resource") or "", bool(body.get("simulate"))); APP.smu_config(body); e = ""
            elif p == "/api/smu/disconnect":
                e = "stop the recording first" if APP.recording else (APP.smu_close() or "")
            elif p == "/api/smu/config":
                e = "stop the recording first" if APP.recording else (APP.smu_config(body) or "")
            elif p == "/api/smu/output":
                if APP.recording and not body.get("on"):
                    e = "stop the recording first"
                else:
                    APP.smu.output(bool(body.get("on"))); e = ""
            elif p == "/api/smu/read":
                if APP.recording:
                    e = ""
                else:
                    if not APP.smu.on:
                        APP.smu.output(True)
                    r = APP.read_once(); APP.log(f"R = {r['R']:.6g} ohm (V {r['V']:.5g} V, I {r['I']:.5g} A)"); e = ""
            elif p == "/api/r0":
                if APP.recording:
                    with APP.lock:
                        v = [r[4] for r in APP.rows[-max(1, int(fnum(body.get("n"), 10))):]]
                    if not v:
                        e = "no readings yet"
                    else:
                        APP.R0 = float(np.mean(v)); APP.log(f"R0 = {APP.R0:.6g} ohm (mean of the last {len(v)} readings)"); e = ""
                else:
                    if not APP.smu.on:
                        APP.smu.output(True)
                    APP.take_r0(fnum(body.get("n"), 10)); e = ""
            elif p == "/api/rec/start":
                e = APP.rec_start(body)
            elif p == "/api/rec/stop":
                e = "abort the program first" if APP.prog["active"] else APP.rec_stop()
            elif p == "/api/prog/steps":
                e = APP.steps_prog(body)
            elif p == "/api/prog/cycling":
                e = APP.cycling(body)
            elif p == "/api/prog/abort":
                e = APP.abort()
            elif p == "/api/clear_error":
                APP.err = ""; e = ""
            else:
                self.send_error(404); return
            self._json(dict(err=e or ""))
        except (StageError, SmuError) as ex:
            self._json(dict(err=str(ex)))
        except AttributeError:
            self._json(dict(err="not connected"))
        except Exception as ex:
            msg = f"{type(ex).__name__}: {ex}"
            if "Access is denied" in msg or "PermissionError" in msg:
                msg = ("The serial port is already open in another program. Close the other strain app, the Arduino Serial Monitor, "
                       "UGS or Candle (or end leftover python.exe in Task Manager), then connect again. [" + msg + "]")
            self._json(dict(err=msg))


def _safe(fn, *a):
    try:
        fn(*a)
    except Exception as ex:
        APP.err = str(ex); APP.log(str(ex))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8078); a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"resistance-strain app: http://localhost:{a.port}   (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        APP.recording = False; APP.smu_close(); APP.stage.close()
