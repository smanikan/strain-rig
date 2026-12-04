Network-analyzer strain app -- GRBL strain stage (Arduino + CNC shield) with a vector network analyzer

Install once:  pip install -r requirements.txt     (numpy, scipy, pyserial, matplotlib; pyvisa + NI-VISA for the Anritsu)
Run:           start.bat   (or: python saw_strain.py)   ->  http://localhost:8076

WHAT IT DOES
 Sweeps the analyzer continuously while the stage stretches the sample, and tags every sweep with the strain at
 that moment.  The resonances in each sweep are fitted (frequency, Q, depth) and followed against strain, time
 and temperature.

ANALYZER (Measurement card)
 Anritsu VectorStar   VISA resource ("List" shows what NI-VISA sees).  The calibration of the instrument is used.
 NanoVNA              serial port, points per sweep, sweep wait.
 Frequency span, number of points, IF bandwidth and averaging are set in the page.  "Bands" are the fit windows
 inside the sweep; leave the field empty to fit over the whole span.

STRAIN STAGE (GRBL 1.1, 115200 baud; X and Y grips opposed)
 Connect -> (Unlock if it shows Alarm) -> type the free length L0 -> small "Stretch": both grips must move apart,
 otherwise flip "X/Y grip outward" -> "Set zero strain here" with the sample flat and not stretched.
 Strain = (X opening + Y opening) / L0.  Each grip moves half of the elongation.
 "Real grip travel for 1 mm commanded": 1 if the controller is right; 10 if a 1 mm jog moves a grip 1 cm.
 "Simulated stage" lets you try the stage controls without hardware.
 STOP = feed hold + soft reset (unlock and set the zero again afterwards).

PROGRAMS
 Strain steps      from / to / step (or a list), settle time, sweeps per step, optional unloading and cycles.
 Cycling (fatigue) low <-> high strain at a set rate, with check sweeps every N cycles.
 Strain-rate ramps the same ramp at several rates.
 Condition series  a list of conditions (for example temperatures); "Next" moves on when the condition is reached.
 Periodic profile  a strain profile over one period, repeated (card "Rolling tyre").

TEMPERATURE
 None, a typed value, the reading of a separate temperature app, or a simulated chuck for trying things out.

FILES OF A RUN  (runs/<name>/)
 sweeps/sweep_<t>.csv   f, re, im (and S21 if measured): every sweep is saved whole
 track.csv              one line per sweep: fitted resonances, strain, stage position, program state, temperature
 events.csv, meta.json  marks and all settings of the run
 final.png              summary figure

NOTES
 * L0 is the length of the sample between the two grips at zero strain, not the length of the device.
 * A saved run can be loaded and looked at again without any instrument connected.
 * Nothing is uploaded: the app runs on this computer only, and runs/ is not tracked by git.
