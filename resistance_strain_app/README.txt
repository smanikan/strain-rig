Resistance under strain -- GRBL strain stage (Arduino + CNC shield) + Keithley 2450 SourceMeter

Install once:  pip install -r requirements.txt      (numpy, pyserial, pyvisa, matplotlib; NI-VISA or Keysight VISA for the 2450)
Run:           start.bat   (or: python rstrain.py)  ->  http://localhost:8078

ORDER OF WORK
 1 Strain stage   Connect (or Simulate).  Type the free length L0.  Jog until the sample is flat but not stretched.
                  "Set zero strain here": the present position becomes X 0, Y 0.  From then on X and Y are the grip
                  travel from zero strain, and strain = (X opening + Y opening) / L0.
 2 Keithley 2450  Connect with the VISA resource (USB or LAN).  Default: source 1 mA, measure voltage, 4-wire, limit 2 V.
                  "Read once" shows R.  The 2450 must be set to the SCPI command set (MENU > System > Settings > Command Set).
 3 Recording      Start recording: R is read every "interval" seconds together with the strain at that moment.
                  R0 is the first reading at zero strain, or "Take R0 now".
 4 Program        Cycling: low <-> high strain at a rate in %/s, N cycles, optional pause at both ends.
                  Steps: from..to in steps, settle, then read for a set time (the mean is the value of the step), and back.
                  ABORT stops the motion at once.

STRAIN AND LENGTH (please check this on the rig)
 L0 is the length of the sample between the two grips at zero strain, in mm.  It is NOT the length of the printed line.
 A strain e (%) lengthens the sample by e/100 * L0; each grip moves half of that.
   Example: L0 = 20 mm, 20 % -> 4 mm longer, each grip 2 mm.  The page shows these numbers under the L0 field and under
   the cycling fields, and the log prints the X and Y end positions when cycling starts.
 If the grips travel a different distance than the page says, the steps/mm of GRBL are wrong: compare a 10 mm jog with a
 calliper and correct $100 (X) and $101 (Y).

WHAT WAS WRONG BEFORE (stage.py)
 GRBL reports MACHINE positions, but G1 moves use WORK coordinates.  The old driver took the zero-strain position from
 the reported machine position and then sent it as a work coordinate.  Whenever the two differ (after homing, after a
 G92 or a stored G54 offset), every target was shifted by that offset: the first move after "zero" jumped, and the
 cycling ran between the wrong positions.  Now the driver subtracts the work offset, and "Set zero strain" sends
 G92.1 and G10 L20 P1 X0 Y0, so zero strain is X 0, Y 0 in the coordinates that the moves use.

FILES OF A RUN  (runs/<date>_<time>_<name>/)
 data.csv      t_s, strain_pct, x_mm, y_mm, R_ohm, V_V, I_A, dR_R0_pct, phase, cycle, target_pct   (one line per reading)
 cycles.csv    per cycle: R at the lowest and highest strain, and both as dR/R0
 steps.csv     per step: mean R, standard deviation, strain, up or down leg
 summary.json  R0, strain range, R range, gauge factor (slope of dR/R0 against strain)
 summary.png   strain and R against time, dR/R0 against strain
 meta.json, program_*.json   settings of the SMU, the stage and each program

NOTES
 * dR_R0_pct in data.csv uses the R0 known at that moment; if you take R0 later, recompute it from R_ohm.
 * 4-wire needs the SENSE HI/LO terminals wired to the line; untick it for a 2-wire measurement (lead resistance included).
 * Halve the current once and check that R stays the same: if it changes, the line is heating.
 * The simulator (stage and SMU) lets you try everything without hardware.
 * The 2450 driver was written from the SCPI manual and tested only against the simulator, not on an instrument.
