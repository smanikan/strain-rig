# strain-rig

Local web apps for the motorized strain rig (Arduino + CNC shield running GRBL 1.1).
Each app is a small Python server that opens a page in the browser; nothing runs in the cloud.

| Folder | Measures | Instruments | Page |
|---|---|---|---|
| `resistance_strain_app` | Resistance of a printed line under strain | GRBL stage, Keithley 2450 (VISA, SCPI command set) | http://localhost:8078 |
| `saw_strain_app` | Resonances of a device on the stage, read by a network analyzer | GRBL stage, NanoVNA or Anritsu VectorStar | http://localhost:8076 |

## Start

Windows: double-click `start.bat` in the app folder. Otherwise:

```
cd resistance_strain_app
pip install -r requirements.txt
python rstrain.py
```

The app has a simulator for the stage and for the instrument, so it can be tried without hardware.
The folder has its own `README.txt` with the details.

## Strain and length

Strain = (opening of the two grips) / L0. L0 is the free length of the sample between the grips at zero
strain, in mm, and has to be typed in after mounting. "Set zero strain here" makes the present position
X 0, Y 0; both grips then move outward by half the elongation each.

## Status

- `stage.py` uses work coordinates throughout.
- The Keithley 2450 driver (`resistance_strain_app/smu.py`) was written from the SCPI manual and tested
  only against the simulator, not yet on an instrument.
- Measurement data are written to `runs/` inside the app folder; that folder is not tracked by git.
