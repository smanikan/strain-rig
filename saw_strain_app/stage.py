"""stage.py -- GRBL strain stage (Arduino + CNC shield) over a serial port, plus a simulator.

X and Y carry the two opposed grips.  Stretching moves both outward by the same amount at the same
time (one G1 move with X and Y), so the middle of the sample -- where the SAW chip sits between the two
reference antennas -- does not move.

GRBL 1.1 protocol used:
  '?'              real-time status report  <Idle|MPos:x,y,z|...>   (polled 5x per second)
  G21 G90          millimetres, absolute coordinates
  G1 X.. Y.. F..   coordinated move of both grips
  $J=G91 X.. F..   jog one axis (cancelled with 0x85)
  $X / $H          unlock after an alarm / home (only if homing is configured)
  '!' then 0x18    feed hold and soft reset = stop now
  G92.1, G10 L20 P1 X0 Y0   make the present position X 0, Y 0 (zero strain = X 0, Y 0)

Positions are WORK positions everywhere: G1 moves are in work coordinates, while GRBL reports machine
positions by default ($10=1).  The work offset (WCO, sent with the status reports) is subtracted, so that the
position that is shown, the zero-strain position and the G1 targets all use the same coordinates.
"""
import queue, re, threading, time
from collections import deque

STATUS_RE = re.compile(r"<([^|>]+)\|(?:[^>]*?)(MPos|WPos):([-\d.]+),([-\d.]+),([-\d.]+)")
WCO_RE = re.compile(r"WCO:([-\d.]+),([-\d.]+),([-\d.]+)")


class StageError(RuntimeError):
    pass


def list_ports():
    try:
        from serial.tools import list_ports as lp
        return [dict(port=p.device, desc=p.description) for p in lp.comports()]
    except Exception:
        return []


class Grbl:
    def __init__(self, port, baud=115200, log=print):
        import serial
        self.log = log
        self.ser = serial.Serial(port, int(baud), timeout=0.1, write_timeout=2)
        self.wlock = threading.Lock()
        self.resp = queue.Queue()
        self.state, self.pos, self.t_status = "?", [0.0, 0.0, 0.0], 0.0
        self.mpos, self.wco, self.wco_seen = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], False
        self.hist = deque(maxlen=200000)            # (time, x, y) of every status report: strain at any moment
        self.gs = {}                                 # GRBL settings ($100 steps/mm, $110 max rate, $120 accel ...)
        self.alive = True
        time.sleep(0.2)
        self.ser.write(b"\r\n\r\n")                  # wake up; the Arduino resets on connect
        time.sleep(2.0)
        self.ser.reset_input_buffer()
        self.reader = threading.Thread(target=self._read, daemon=True); self.reader.start()
        self.poller = threading.Thread(target=self._poll, daemon=True); self.poller.start()
        time.sleep(0.5)
        if self.state.startswith("Alarm"):
            self.log("stage is in ALARM (normal after power-up when homing is enabled): press Unlock or Home")
        else:
            self.cmd("G21"); self.cmd("G90")
            self.read_settings()
            t0 = time.time()
            while not self.wco_seen and time.time() - t0 < 4.0:      # the work offset comes with every 10th-30th report
                time.sleep(0.1)

    # ---- serial plumbing ----------------------------------------------------
    def _read(self):
        buf = b""
        while self.alive:
            try:
                chunk = self.ser.read(256)
            except Exception as ex:
                self.log(f"stage serial error: {ex}"); self.alive = False; break
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                s = line.decode(errors="replace").strip()
                if not s:
                    continue
                if s.startswith("<"):
                    m = STATUS_RE.match(s)
                    if m:
                        self.state = m.group(1)
                        w = WCO_RE.search(s)
                        if w:
                            self.wco = [float(w.group(i)) for i in (1, 2, 3)]; self.wco_seen = True
                        p = [float(m.group(3)), float(m.group(4)), float(m.group(5))]
                        if m.group(2) == "MPos":
                            self.mpos = p; self.pos = [a - b for a, b in zip(p, self.wco)]
                        else:
                            self.pos = p; self.mpos = [a + b for a, b in zip(p, self.wco)]
                        self.t_status = time.time()
                        self.hist.append((self.t_status, self.pos[0], self.pos[1]))
                elif s == "ok" or s.startswith("error"):
                    self.resp.put(s)
                elif s.startswith("ALARM"):
                    self.state = "Alarm"; self.log(f"stage {s}"); self.resp.put(s)
                elif s.startswith("$") and "=" in s:
                    k, v = s[1:].split("=", 1)
                    try:
                        self.gs[int(k)] = float(v.split()[0])
                    except ValueError:
                        pass
                elif s.startswith("Grbl") or s.startswith("[MSG"):
                    self.log(f"stage: {s}")

    def _poll(self):
        while self.alive:
            try:
                with self.wlock:
                    self.ser.write(b"?")
            except Exception:
                pass
            time.sleep(0.1)

    def realtime(self, byte):
        with self.wlock:
            self.ser.write(byte)

    def cmd(self, line, timeout=10.0):
        while not self.resp.empty():
            self.resp.get_nowait()
        with self.wlock:
            self.ser.write((line.strip() + "\n").encode())
        try:
            r = self.resp.get(timeout=timeout)
        except queue.Empty:
            raise StageError(f"no answer from GRBL to '{line}'")
        if r != "ok":
            raise StageError(f"GRBL answered '{r}' to '{line}'")
        return r

    # ---- motion -----------------------------------------------------------
    def wait_idle(self, stop_evt=None, timeout=600.0):
        t0 = time.time()
        time.sleep(0.3)                                # let the status show 'Run' first
        while time.time() - t0 < timeout:
            if stop_evt is not None and stop_evt.is_set():
                self.stop(); raise StageError("stopped")
            if self.state.startswith("Alarm"):
                raise StageError("stage went into ALARM (limit switch or reset)")
            if self.state == "Idle" and self.t_status > t0 + 0.25:
                return
            time.sleep(0.1)
        raise StageError("move did not finish in time")

    def move_xy(self, x, y, feed, stop_evt=None):
        self.cmd(f"G90 G1 X{x:.4f} Y{y:.4f} F{feed:.1f}")
        self.wait_idle(stop_evt)

    def jog(self, axis, dist, feed):
        self.cmd(f"$J=G91 {axis}{dist:.4f} F{feed:.1f}")

    def read_settings(self):
        try:
            self.cmd("$$", timeout=5)
        except Exception as ex:
            self.log(f"stage: could not read $$ settings ({ex})")
        return dict(self.gs)

    def stream(self, lines, stop_evt=None):
        """send G-code lines one after the other; GRBL answers 'ok' as soon as a line fits in its
        planner buffer, so consecutive moves run without stopping in between"""
        for ln in lines:
            if stop_evt is not None and stop_evt.is_set():
                self.stop(); raise StageError("stopped")
            self.cmd(ln, timeout=600)

    def set_setting(self, n, value):
        """write one GRBL setting ($100, $101 ... are stored in the controller) and read all of them back"""
        if self.state != "Idle":
            raise StageError(f"stage is '{self.state}': it must be idle to change a setting")
        self.cmd(f"${int(n)}={value:.4f}"); time.sleep(0.3); self.read_settings()

    def set_zero(self):
        """the present position becomes X 0, Y 0 in work coordinates (G92 offsets cleared, G54 set)"""
        if self.state != "Idle":
            raise StageError(f"stage is '{self.state}': it must be idle to set the zero")
        self.cmd("G92.1"); self.cmd("G10 L20 P1 X0 Y0")
        time.sleep(0.4)
        self.wco[0], self.wco[1] = self.mpos[0], self.mpos[1]
        self.pos = [a - b for a, b in zip(self.mpos, self.wco)]

    def unlock(self):
        self.cmd("$X")

    def home(self):
        self.cmd("$H", timeout=180)

    def stop(self):
        """feed hold then soft reset: motion stops at once (position may need re-zeroing)"""
        try:
            self.realtime(b"!"); time.sleep(0.2); self.realtime(b"\x18")
        except Exception:
            pass

    def close(self):
        self.alive = False
        try:
            self.ser.close()
        except Exception:
            pass


class SimGrbl:
    """executes G1 moves at their feed (no acceleration), G4 dwells and jogs from a planner queue of 15
    blocks, so the GUI, strain programs and rolling-tyre profiles can be tried without the rig"""
    def __init__(self, log=print, **_):
        self.log = log
        self.state, self.pos, self.t_status = "Idle", [0.0, 0.0, 0.0], time.time()
        self.hist = deque(maxlen=200000)
        self.gs = {100: 400.0, 101: 400.0, 110: 1200.0, 111: 1200.0, 120: 50.0, 121: 50.0}
        self.q, self._cur, self._lock = deque(), None, threading.Lock()
        self.alive = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        dt = 0.02
        while self.alive:
            with self._lock:
                if self._cur is None and self.q:
                    self._cur = self.q.popleft()
                    if self._cur[0] == "dwell":
                        self._cur = ("dwell", time.time() + self._cur[1])
                c = self._cur
                if c is not None:
                    if c[0] == "dwell":
                        self.state = "Run"
                        if time.time() >= c[1]:
                            self._cur = None
                    else:
                        _, tgt, feed = c
                        d = [t - p for t, p in zip(tgt, self.pos)]
                        dist = max(1e-12, sum(x * x for x in d) ** 0.5)
                        stp = feed / 60.0 * dt
                        if dist <= stp:
                            self.pos = list(tgt); self._cur = None
                        else:
                            self.pos = [p + x / dist * stp for p, x in zip(self.pos, d)]
                        self.state = "Run"
                if self._cur is None and not self.q:
                    self.state = "Idle"
                self.t_status = time.time()
                self.hist.append((self.t_status, self.pos[0], self.pos[1]))
            time.sleep(dt)

    def _enqueue(self, item):
        while self.alive:
            with self._lock:
                if len(self.q) < 15:
                    self.q.append(item); return
            time.sleep(0.01)

    def cmd(self, line, timeout=10.0):
        m = re.match(r"G90 G1 X([-\d.]+) Y([-\d.]+) F([\d.]+)", line.strip())
        if m:                                                  # GRBL runs feeds below 1 mm/min at 1 mm/min
            self._enqueue(("move", [float(m.group(1)), float(m.group(2)), self.pos[2]], max(1.0, float(m.group(3)))))
        g = re.match(r"G4 P([\d.]+)", line.strip())
        if g:
            self._enqueue(("dwell", float(g.group(1))))
        return "ok"

    def read_settings(self):
        return dict(self.gs)

    def stream(self, lines, stop_evt=None):
        for ln in lines:
            if stop_evt is not None and stop_evt.is_set():
                self.stop(); raise StageError("stopped")
            self.cmd(ln)

    def wait_idle(self, stop_evt=None, timeout=600.0):
        t0 = time.time(); time.sleep(0.3)
        while time.time() - t0 < timeout:
            if stop_evt is not None and stop_evt.is_set():
                self.stop(); raise StageError("stopped")
            if self.state == "Idle":
                return
            time.sleep(0.05)
        raise StageError("move did not finish in time")

    def move_xy(self, x, y, feed, stop_evt=None):
        self.cmd(f"G90 G1 X{x:.4f} Y{y:.4f} F{feed:.1f}")
        self.wait_idle(stop_evt)

    def jog(self, axis, dist, feed):
        t = list(self.pos); t["XYZ".index(axis)] += dist
        self._enqueue(("move", t, feed))

    def set_setting(self, n, value):
        self.gs[int(n)] = float(value)

    def set_zero(self):
        with self._lock:
            if self._cur is not None or self.q:
                raise StageError("stage is moving: it must be idle to set the zero")
            self.pos[0] = self.pos[1] = 0.0

    def unlock(self):
        pass

    def home(self):
        self._enqueue(("move", [0.0, 0.0, 0.0], 500.0))

    def stop(self):
        with self._lock:
            self.q.clear(); self._cur = None; self.state = "Idle"

    def close(self):
        self.alive = False
