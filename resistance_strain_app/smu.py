"""smu.py -- Keithley 2450 SourceMeter (SCPI command set, through VISA) for resistance, plus a simulator.

The 2450 must be set to the SCPI command set:  MENU > System > Settings > Command Set > SCPI  (not TSP, not SCPI 2400).
Two ways to measure:
  mode "I"  source a current, measure the voltage   (use this for a printed line: low resistance, 4-wire possible)
  mode "V"  source a voltage, measure the current   (for high resistances)
Each reading returns the measured value and the source value, R = V / I.
"""
import math, random, threading, time


class SmuError(RuntimeError):
    pass


def list_resources():
    try:
        import pyvisa
        return list(pyvisa.ResourceManager().list_resources())
    except Exception:
        return []


class K2450:
    def __init__(self, resource, log=print):
        try:
            import pyvisa
        except ImportError:
            raise SmuError("pyvisa is not installed: pip install pyvisa (and NI-VISA or Keysight VISA)")
        self.log = log; self.lock = threading.Lock(); self.cfg = None; self.on = False
        self.inst = pyvisa.ResourceManager().open_resource(resource)
        self.inst.timeout = 15000; self.inst.read_termination = "\n"; self.inst.write_termination = "\n"
        self.idn = self.inst.query("*IDN?").strip()
        try:
            lang = self.inst.query("*LANG?").strip().upper()
        except Exception:
            lang = "?"
        if lang != "SCPI":
            self.inst.close()
            raise SmuError(f"the instrument uses the command set '{lang}': set MENU > System > Settings > Command Set to SCPI, then connect again")
        self.log(f"SMU: {self.idn}")

    def configure(self, mode="I", level=1e-3, limit=2.0, four_wire=True, nplc=1.0):
        w = self.inst.write
        with self.lock:
            w("*RST"); self.on = False
            if mode == "I":
                w(':SENS:FUNC "VOLT"'); w(":SENS:VOLT:RANG:AUTO ON"); w(f":SENS:VOLT:RSEN {'ON' if four_wire else 'OFF'}"); w(f":SENS:VOLT:NPLC {nplc:g}")
                w(":SOUR:FUNC CURR"); w(f":SOUR:CURR {level:.6g}"); w(f":SOUR:CURR:VLIM {limit:.6g}")
            else:
                w(':SENS:FUNC "CURR"'); w(":SENS:CURR:RANG:AUTO ON"); w(f":SENS:CURR:RSEN {'ON' if four_wire else 'OFF'}"); w(f":SENS:CURR:NPLC {nplc:g}")
                w(":SOUR:FUNC VOLT"); w(f":SOUR:VOLT {level:.6g}"); w(f":SOUR:VOLT:ILIM {limit:.6g}")
            err = self.inst.query(":SYST:ERR?").strip()
            if not err.startswith("0"):
                raise SmuError(f"the 2450 reported: {err}")
            self.cfg = dict(mode=mode, level=level, limit=limit, four_wire=bool(four_wire), nplc=nplc)

    def output(self, on):
        with self.lock:
            self.inst.write(f":OUTP {'ON' if on else 'OFF'}"); self.on = bool(on)

    def read(self):
        """one reading: (V, I).  The output must be on."""
        if not self.cfg:
            raise SmuError("configure the SMU first")
        with self.lock:
            a = self.inst.query(':READ? "defbuffer1", READ, SOUR').strip().split(",")
        meas, sour = float(a[0]), float(a[1])
        return (meas, sour) if self.cfg["mode"] == "I" else (sour, meas)

    def close(self):
        try:
            self.inst.write(":OUTP OFF"); self.inst.close()
        except Exception:
            pass


class SimSmu:
    """a printed line: R = R0 (1 + GF e + q e^2) with a slow drift, a little hysteresis memory and noise"""
    def __init__(self, strain_fn, log=print, R0=42.0, GF=2.4):
        self.fn = strain_fn; self.log = log; self.R0, self.GF = R0, GF
        self.idn = "simulated 2450"; self.cfg = None; self.on = False; self.t0 = time.time(); self.emax = 0.0

    def configure(self, mode="I", level=1e-3, limit=2.0, four_wire=True, nplc=1.0):
        self.cfg = dict(mode=mode, level=level, limit=limit, four_wire=bool(four_wire), nplc=nplc); self.on = False

    def output(self, on):
        self.on = bool(on)

    def read(self):
        if not self.cfg:
            raise SmuError("configure the SMU first")
        if not self.on:
            raise SmuError("the output is off")
        time.sleep(0.02 + 0.02 * self.cfg["nplc"])
        e = (self.fn() or 0.0) / 100.0; self.emax = max(self.emax, e)
        R = self.R0 * (1 + self.GF * e + 3.0 * e * e + 0.05 * self.emax) * (1 + 2e-6 * (time.time() - self.t0))
        R *= 1 + random.gauss(0, 2e-4)
        if not self.cfg["four_wire"]:
            R += 0.6
        if self.cfg["mode"] == "I":
            I = self.cfg["level"]; V = I * R
            if abs(V) > self.cfg["limit"]:
                V = math.copysign(self.cfg["limit"], V); I = V / R
        else:
            V = self.cfg["level"]; I = V / R
            if abs(I) > self.cfg["limit"]:
                I = math.copysign(self.cfg["limit"], I); V = I * R
        return V, I

    def close(self):
        pass
