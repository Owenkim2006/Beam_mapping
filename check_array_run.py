r"""
check_array_run.py - run right before array_scan.py, with the needle at the START point (~1-2 min).
Checks the settings in array_scan.py, the scope (trigger edge, rate, CH1 headroom), the real time per point, and
walks the needle to both edges of the map (y only, never x) so you can SEE it clears the bowl/holder.
Run (PowerShell, same folder):   python check_array_run.py
"""
import time, numpy as np
import array_scan as A

ok = True
def say(good, msg):
    global ok; ok &= good; print(f'[{"OK" if good else "FIX"}] {msg}')

# 1 settings ------------------------------------------------------------------------------------------------
dx = A.STEP / A.STEPS_PER_MM
rows = int(round(A.DEPTH_LEN / dx)) + 1; cols = int(round(A.LAT_SPAN / dx)) + int(round(A.LAT_NEG / dx)) + 1
lo, hi = A.START_MM + max(A.FOCUS_GUESS - 5, 1), A.START_MM + A.FOCUS_GUESS + 7
print(f'settings: HV {A.HV} V, apod {A.APOD}, PRF {A.PRF} Hz, water "{A.WATER}", motor {A.MOTOR_PORT}')
print(f'  start {A.START_MM} mm from the centre face -> map {A.START_MM:.1f} to {A.START_MM + A.DEPTH_LEN:.1f} mm, '
      f'y -{A.LAT_NEG} to +{A.LAT_SPAN} mm, {rows} rows x {cols} cols')
print(f'  focus search {lo:.1f} to {hi:.1f} mm from the centre face (design focus {A.FOCUS_MM} mm)')
say(A.START_MM > 0, 'START_MM set (measured distance needle -> centre element face)')
say(A.START_MM + A.DEPTH_LEN > A.FOCUS_MM + 5, 'map reaches past the focus')
say(input(f'  is the VSX HV slider at {A.HV} V? [y/n] ').strip().lower() == 'y', f'HV label = slider ({A.HV} V)')

# 2 scope ---------------------------------------------------------------------------------------------------
slope = A.scope.query('TRIG:A:EDGE:SLO?').strip().upper()
say(slope.startswith('FALL'), f'trigger edge {slope} (Trig Out pulses low -> FALL)')
waits = []
for _ in range(5):
    A.scope.write('ACQ:STOPA SEQ'); A.scope.write('ACQ:STATE ON'); t0 = time.time()
    while A.scope.query('ACQ:STATE?').strip() != '0':
        if time.time() - t0 > 2: break
        time.sleep(0.002)
    waits.append(time.time() - t0)
w = np.array(waits)
say(w.max() < 1.5, f'triggers arriving: every ~{w.mean() * 1e3:.0f} ms (~{1 / w.mean():.1f} Hz)' if w.max() < 1.5
    else 'NO TRIGGER - is VSX running, Trig Out on CH2?')

v, t = A.capture_one(); t_trig = A.t_trigger()
a = A.a480_of(v, t, t_trig)
scale = float(A.scope.query('CH1:SCA?')); pos = float(A.scope.query('CH1:POS?'))
top, bot = (5 - pos) * scale, -(5 + pos) * scale                   # screen limits (V), 10 divisions
use = max(v.max() / top if top > 0 else 9, v.min() / bot if bot < 0 else 9)
print(f'  here: A480 {a * 1e3:.1f} mV ({a * 1e3 / A.SENS:.3f} MPa), burst uses {use * 100:.0f} % of the CH1 screen '
      f'({scale * 1e3:g} mV/div)')
say(use < 0.9, 'CH1 not clipping')
if use < 0.9 and use > 0.4:
    print('  note: the focus will be bigger than here - over ~40 % of the screen at the start may clip at the focus')

# 3 motor: time per point + edge clearance (y only) --------------------------------------------------------
fm = A.FastMotor(A.MOTOR_PORT)
try:
    t0 = time.time()
    for k in range(4):
        A.mv(fm, 1, A.STEP if k % 2 == 0 else -A.STEP); A.read_shots(A.N_SHOTS)
    tp = (time.time() - t0) / 4
    say(tp < 3, f'{tp:.2f} s per map point -> map ~{rows * cols * tp / 3600:.1f} h (+ ~10 min centring/focus)')

    S = int(round(A.LAT_SPAN * A.STEPS_PER_MM)); SN = int(round(A.LAT_NEG * A.STEPS_PER_MM))
    print(f'\n  clearance: the needle now moves to y +{A.LAT_SPAN} mm, then y -{A.LAT_NEG} mm (depth unchanged).')
    print('  also watch the STAGE: it must not hit the end of its travel (a stall loses steps).')
    print('  WATCH THE TIP. Ctrl+C stops at once if it gets close.')
    if input('  start? [y/n] ').strip().lower() == 'y':
        A.mv(fm, 1, S); r1 = input(f'  at y +{A.LAT_SPAN}: clear of the bowl/holder, stage not at its end? [y/n] ').strip().lower() == 'y'
        if r1:
            A.mv(fm, 1, -(S + SN)); r2 = input(f'  at y -{A.LAT_NEG}: clear, stage not at its end? [y/n] ').strip().lower() == 'y'
            A.mv(fm, 1, SN)
        else:
            A.mv(fm, 1, -S); r2 = False
        say(r1 and r2, 'both map edges clear at the start depth (needle back at the centre)')
        if not (r1 and r2):
            print('  -> move further out in x (mm(x=...)), re-measure START_MM, or reduce LAT_SPAN / LAT_NEG, then rerun')
    else:
        say(False, 'clearance not checked')
finally:
    fm.close(); A.scope_free_run()

print('\nALL OK - run: python array_scan.py' if ok else '\nfix the [FIX] lines above, then rerun this check')