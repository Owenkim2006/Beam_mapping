r"""
array_scan.py - 2D pressure map of the six_B array, driven by the Verasonics.

What it does (one run):
  1. You place the hydrophone at the START: in front of the centre element, centred by eye in y and z
     (the closest it is allowed to get). Nothing ever goes closer than this point.
  2. CENTRE_FIRST = True (default): steps out to FOCUS_GUESS, centres on the beam in y and z, searches depth for
     the focus, re-centres there, then PAUSES so you can set the CH1 V/div on the focus burst. Then it goes back
     to the start depth (x only - y and z stay at the focus) and maps the y-depth plane THROUGH the focus.
     CENTRE_FIRST = False: maps straight away from here, at the needle's current z (by eye).
  3. The map: each row sweeps y from -LAT_NEG to +LAT_SPAN mm, then steps one row AWAY from the array.
The on-axis (1D axial) and lateral-at-focus (1D lateral) profiles are taken from this map by plot_array_map.py.

Capture at every point: move (returns when done) -> SETTLE -> arm the scope for ONE acquisition -> the next
Verasonics Trig Out captures one burst (time zero = trigger) -> read it -> A480. N_SHOTS separate bursts per point.
No trigger Arduino. The scope is put back to normal free-run at the end.

Before running:
  - Verasonics: VSX firing the pattern in APOD (e.g. filename = 'FUS_array_111111'; VSX); HV below = the VSX slider
  - scope: CH1 hydrophone (50 ohm, DC, 20 MHz BW), CH2 Trig Out (idles high, pulses LOW); trigger CH2 falling ~1.5 V, Normal
  - nothing within +/-LAT_SPAN of the start point (the first row sweeps there) - the bowl curves toward the needle
Run (PowerShell):  python check_array_run.py   (checks everything)   then   python array_scan.py
Data:  <TX>/HV<hv>_<apod>_2Dmap_<y|z>/   (amp map, depths, laterals, params.json)
"""
import numpy as np, time, os, json, datetime, serial, pyvisa
from xyz_positioner import Motor

try:                                            # keep the PC awake while this script runs (Windows)
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
except Exception:
    pass
# ------------------------------------------------ settings ------------------------------------------------
TX           = 'ARRAY_sixB'                     # top folder for all array data
HV           = 15.7                              # Verasonics high voltage (V) - same as the VSX slider
APOD         = '111111'                         # pattern loaded in VSX (1 = element on)
PRF          = 5                                # bursts per second actually reached (returnToMatlab each burst -> ~5 Hz)
WATER        = '22.58 C, 2.63 mg/L O2'            # temperature / O2 - update each session

START_MM     = START_MM    = 25.0#<measured focus distance from the centre face> - 10 #UPDATE                             # MEASURE: distance of the start point (needle now) from the CENTRE element
                                                #   face (mm). Sets the focus guess and the plot's depth axis.
FOCUS_MM     = 32.0                             # six_B design focus, mm from the centre element face
FOCUS_GUESS  = FOCUS_MM - START_MM               # mm from the start to the expected focus (search -15 / +7 around it,
                                                #   never closer than 1 mm from the start)
DEPTH_LEN    = 20.0                             # map length, from the start, away from the array (mm)
LAT_SPAN     = 12.0                             # map extent on the +y side of the beam axis (mm): ring reaches ~31 mm
LAT_NEG      = 12.0                             # map extent on the -y side (mm). Set smaller if the stage runs out of travel
                                                #   on -y (measured free travel from the axis minus ~3 mm margin)
MAP_AXIS     = 'y'                              # 'y' = horizontal map, 'z' = vertical map
N_SHOTS      = 2                                # bursts averaged per point
CENTRE_FIRST = False                             # True = find the focus first (centre y/z, search depth, re-centre), then map
                                                #   the plane THROUGH the focus. False = map from right here.
PRE_BACK_MM  = 10.0                              # with CENTRE_FIRST = False: first move this far TOWARD the array, x only
                                                #   (y, z untouched), and start the map there. Use it after find_array_focus.py
                                                #   has parked the needle on the focus. 0 = no move.
RUN_TAG      = 'fine'                           # added to the folder name so earlier maps are never overwritten
RESUME       = False                            # True = continue a stopped map (see the bottom of this file)

SCOPE_IP     = '172.16.43.220'
MOTOR_PORT   = 'COM8'
STEPS_PER_MM = 194                              # measured: 8000 steps = 41.3 mm
DEPTH_SIGN   = +1                               # +x moves AWAY from the array
SENS         = 169.1                            # hydrophone sensitivity (mV/MPa)
F0, C_WATER  = 480e3, 1487                      # drive frequency (Hz), speed of sound (m/s, ~21 C)
LAM_MM       = C_WATER / F0 * 1e3               # 3.098 mm
STEP         = 75                               # map step: 150 = 0.773 mm (lambda/4, quick look); 75 = 0.387 mm (lambda/8, fine)
SETTLE       = 0.3                              # s after each move before capturing (stage / hydrophone at rest)
ARM_TIMEOUT  = max(1.0, 5 / PRF)                # s to wait for a trigger after arming before calling it a fault
# ----------------------------------------------------------------------------------------------------------

scope = None


def connect_scope():
    """(Re)open the scope link and set trigger + waveform transfer (CH1, 16-bit)."""
    global scope
    try: scope.close()
    except Exception: pass
    scope = pyvisa.ResourceManager('@py').open_resource(f'TCPIP0::{SCOPE_IP}::inst0::INSTR')
    scope.timeout = 10000
    scope.write('TRIG:A:EDGE:SOU CH2'); scope.write('TRIG:A:EDGE:SLO FALL'); scope.write('TRIG:A:LEV:CH2 1.5')
    scope.write('TRIG:A:MOD NORM')
    scope.write('DATA:SOU CH1'); scope.write('DATA:ENC RIB'); scope.write('WFMO:BYT_N 2')
    scope.write('DATA:START 1'); scope.write('DATA:STOP 100000000')


def scope_free_run():
    """Back to normal continuous acquisition (so the screen updates for you)."""
    try: scope.write('ACQ:STOPA RUNST'); scope.write('ACQ:STATE RUN')
    except Exception: pass


connect_scope()


class FastMotor(Motor):
    """Motor with the serial port kept open. If a WRITE fails (USB dropped), the command was never sent,
    so it reopens the port and resends - the stage position is unaffected. Read failures still stop the run."""
    def __init__(self, com_port, step_size=1, speed=1, timeout=30):
        super().__init__(com_port=com_port, baudrate=9600, step_size=step_size, speed=speed)
        self._ser = serial.Serial(com_port, 9600, timeout=timeout); time.sleep(2.5)

    def send_command(self, command):
        for attempt in range(12):
            try:
                self._ser.reset_input_buffer(); self._ser.write(command); break
            except (serial.SerialException, OSError) as e:
                print(f'  motor port error ({type(e).__name__}) - reopening ({attempt + 1}/12)')
                try: self._ser.close()
                except Exception: pass
                time.sleep(5)
                try: self._ser.open(); time.sleep(2.5)
                except Exception: pass
        else:
            raise RuntimeError('motor Arduino not responding')
        return self._ser.readline().decode(errors='ignore').strip()

    def close(self):
        self._ser.close()


# ------------------------------------------------ capture ------------------------------------------------
def read_ch1():
    """Read the frozen CH1 record. t = 0 at the first sample, so the trigger is at -XZERO (see t_trigger)."""
    ymult = float(scope.query('WFMO:YMU?')); yoff = float(scope.query('WFMO:YOF?'))
    yzero = float(scope.query('WFMO:YZE?')); xinc = float(scope.query('WFMO:XIN?'))
    raw = np.array(scope.query_binary_values('CURVE?', datatype='h', is_big_endian=True), dtype=float)
    return (raw - yoff) * ymult + yzero, np.arange(len(raw)) * xinc


def capture_one():
    """Arm a SINGLE acquisition, wait for the next Trig Out, return that one burst (v, t)."""
    scope.write('ACQ:STOPA SEQ'); scope.write('ACQ:STATE ON')
    t0 = time.time()
    while scope.query('ACQ:STATE?').strip() != '0':                     # 1 = armed, waiting for the trigger
        if time.time() - t0 > ARM_TIMEOUT:
            raise TimeoutError('no trigger - is VSX firing and Trig Out on CH2?')
        time.sleep(0.005)
    return read_ch1()


def read_shots(n):
    """Settle once after the move, then n SEPARATE bursts, each captured fresh after arming.
    Reconnects the scope if the network link drops."""
    time.sleep(SETTLE)
    out = []
    for _ in range(n):
        for attempt in range(8):
            try:
                out.append(capture_one()); break
            except Exception as e:
                print(f'  {type(e).__name__}: {e} - retrying ({attempt + 1}/8)'); time.sleep(5)
                try: connect_scope()
                except Exception: pass
        else:
            raise RuntimeError('scope not responding')
    return out


def t_trigger():
    return -float(scope.query('WFMO:XZE?'))


def a480_of(v, t, t_trig):
    """480 kHz amplitude of the sound only (V): lock-in envelope, skipping 5 us after the trigger."""
    k = int(round(1 / (F0 * (t[1] - t[0]))))
    env = 2 * np.abs(np.convolve((v - np.median(v)) * np.exp(-2j * np.pi * F0 * t), np.ones(k) / k, 'same'))
    return env[t > t_trig + 5e-6].max()


def amp_at_point(n, t_trig):
    return np.mean([a480_of(v, t, t_trig) for v, t in read_shots(n)])


def mv(motor, axis, steps):
    d = [0, 0, 0]; d[axis] = int(steps)
    if d[axis]: motor.move(*d)


def go_depth(motor, here_mm, target_mm):
    """x only. Depths are mm from the START (0); refuses to go closer than the start."""
    if target_mm < 0: raise ValueError(f'{target_mm:.2f} mm is closer than the start point - not allowed')
    mv(motor, 0, DEPTH_SIGN * int(round((target_mm - here_mm) * STEPS_PER_MM)))
    return target_mm


# ------------------------------------------------ centring and focus ------------------------------------------------
def centre_line(motor, axis, span, step_mm, n=N_SHOTS):
    """Scan one lateral axis +/-span around here; park on the centroid of the half-max region around the peak.
    (Centroid only - the array's ~50 % sidelobes would fool an edge-based estimate.) Returns the shift (mm)."""
    t_trig = t_trigger()
    s = int(round(step_mm * STEPS_PER_MM)); m = int(round(span / step_mm))
    offs = np.arange(-m, m + 1) * s; a = []; here = 0
    for off in offs:
        mv(motor, axis, off - here); here = off
        a.append(amp_at_point(n, t_trig))
    a = np.array(a); pos = offs / STEPS_PER_MM
    i = int(a.argmax()); l = r = i
    while l > 0 and a[l - 1] >= a.max() / 2: l -= 1
    while r < len(a) - 1 and a[r + 1] >= a.max() / 2: r += 1
    c = float(np.sum(pos[l:r + 1] * a[l:r + 1]) / np.sum(a[l:r + 1]))
    pre = int(round(1.0 * STEPS_PER_MM))                                   # anti-backlash: overshoot 1 mm, approach
    mv(motor, axis, int(round(c * STEPS_PER_MM)) - here - pre); mv(motor, axis, pre)
    print(f'  axis {"xyz"[axis]}: centre {c:+.2f} mm, peak {a.max() * 1e3:.1f} mV ({a.max() * 1e3 / SENS:.3f} MPa)'
          + ('   <-- peak at the scan edge: place the hydrophone closer to the middle of the holder' if i in (0, len(a) - 1) else ''))
    return c


def find_center(motor):
    """Coarse (+/-10 mm, 0.5 mm) then fine (+/-3 mm, 0.25 mm), y and z. ~4 min."""
    for span, step in ((10, 0.5), (3, 0.25)):
        centre_line(motor, 1, span, step); centre_line(motor, 2, span, step)


def find_focus(motor, here_mm, lo_mm, hi_mm, step_mm=0.25, n=N_SHOTS):
    """Search depths lo..hi (mm from the start) along the axis; park on the maximum. Returns (depth, peak V)."""
    t_trig = t_trigger(); s = int(round(step_mm * STEPS_PER_MM))
    go_depth(motor, here_mm, lo_mm)
    depths = lo_mm + np.arange(int(round((hi_mm - lo_mm) / step_mm)) + 1) * s / STEPS_PER_MM
    a = []
    for i, d in enumerate(depths):
        if i: mv(motor, 0, DEPTH_SIGN * s)
        a.append(amp_at_point(n, t_trig)); print(f'  {d:5.2f} mm: {a[-1] * 1e3:6.1f} mV')
    i = int(np.argmax(a)); pre = int(round(1.0 * STEPS_PER_MM))           # anti-backlash, approach moving away
    mv(motor, 0, DEPTH_SIGN * (int(round((depths[i] - depths[-1]) * STEPS_PER_MM)) - pre)); mv(motor, 0, DEPTH_SIGN * pre)
    print(f'FOCUS {depths[i]:.2f} mm from the start: {a[i] * 1e3:.1f} mV = {a[i] * 1e3 / SENS:.3f} MPa'
          + ('   <-- at the edge of the search: change FOCUS_GUESS' if i in (0, len(a) - 1) else ''))
    return float(depths[i]), float(a[i])


# ------------------------------------------------ the map ------------------------------------------------
def record_map(motor, here_mm, focus_mm, focus_peak, folder, resume=False):
    """Start: on the beam axis at here_mm (mm from the start). Rows 0 -> DEPTH_LEN, each sweeping MAP_AXIS
    over +/-LAT_SPAN around the axis, then one step away from the array. Saves after every row.
    resume=True continues from the first unsaved row. Returns the last row's depth (stage left there, on axis)."""
    ax = {'y': 1, 'z': 2}[MAP_AXIS]; S = STEP; dx = S / STEPS_PER_MM
    n_pos = int(round(LAT_SPAN / dx)); n_neg = int(round(LAT_NEG / dx)); n_rows = int(round(DEPTH_LEN / dx)) + 1
    depths = np.arange(n_rows) * dx; laterals = np.arange(-n_neg, n_pos + 1) * dx
    amp_map = np.zeros((n_rows, len(laterals), N_SHOTS)); f_amp = os.path.join(folder, f'{TX}_amp_map.npy')
    if resume and os.path.exists(f_amp) and np.load(f_amp).shape == amp_map.shape:
        amp_map = np.load(f_amp)
    done = amp_map.reshape(n_rows, -1).any(axis=1)
    if done.all(): print('map already complete'); return here_mm
    i0 = int(np.argmin(done)) if done.any() else 0
    if i0 == 0:
        np.save(os.path.join(folder, f'{TX}_depths.npy'), depths)
        np.save(os.path.join(folder, f'{TX}_laterals.npy'), laterals)
        p = dict(date=datetime.datetime.now().isoformat(timespec='seconds'), scan=f'2D map depth x {MAP_AXIS}',
                 drive='Verasonics', hv_V=HV, apod=APOD, prf_Hz=PRF, f0_Hz=F0, c_m_per_s=C_WATER,
                 wavelength_mm=round(LAM_MM, 4), steps_per_mm=STEPS_PER_MM, step_mm=dx, step_over_lambda=dx / LAM_MM,
                 depth_ref='mm from the start point', start_mm_from_centre_face=START_MM,
                 depth_len_mm=float(depths[-1]), lateral_from_mm=float(laterals[0]), lateral_to_mm=float(laterals[-1]), rows=n_rows, cols=len(laterals),
                 shots_per_point=N_SHOTS, settle_s=SETTLE, focus_from_start_mm=focus_mm,
                 focus_peak_MPa=(focus_peak * 1e3 / SENS if focus_peak else None), water=WATER)
        with open(os.path.join(folder, 'params.json'), 'w') as f: json.dump(p, f, indent=2, default=float)
    else:
        with open(os.path.join(folder, 'params.json')) as f: p = json.load(f)
        p.setdefault('resumed', []).append(dict(date=datetime.datetime.now().isoformat(timespec='seconds'),
                                                row=i0 + 1, depth_mm=float(depths[i0])))
        with open(os.path.join(folder, 'params.json'), 'w') as f: json.dump(p, f, indent=2, default=float)
    print(f'2D map depth x {MAP_AXIS}: {n_rows} rows x {len(laterals)} points, step {dx:.3f} mm, from row {i0 + 1}'
          f'  (~{(n_rows - i0) * len(laterals) * 1.2 / 3600:.1f} h)')
    t_trig = t_trigger()
    # SERPENTINE: even rows sweep -y -> +y, odd rows +y -> -y, so there is never a big return move (the long return
    # moves are what lost steps in the T6 vertical map). Before each row the slack is taken up in that row's sweep
    # direction (overshoot 1 mm and come back), so every point is approached the same way within its row.
    pre = int(round(1.0 * STEPS_PER_MM))
    go_depth(motor, here_mm, float(depths[i0]))                                         # to the first row needed
    mv(motor, ax, -n_neg * S if i0 % 2 == 0 else n_pos * S)                             # axis -> this row's start edge
    t0 = time.time()
    for i in range(i0, n_rows):
        fwd = i % 2 == 0                                                                # True: sweep toward +y
        if i > i0: mv(motor, 0, DEPTH_SIGN * S)                                          # one row away from the array
        d = 1 if fwd else -1
        mv(motor, ax, -d * pre); mv(motor, ax, d * pre)                                 # take up slack, sweep direction
        cols = range(len(laterals)) if fwd else range(len(laterals) - 1, -1, -1)
        for c, j in enumerate(cols):
            if c: mv(motor, ax, d * S)
            for k, (v, t) in enumerate(read_shots(N_SHOTS)): amp_map[i, j, k] = a480_of(v, t, t_trig)
        np.save(f_amp, amp_map)
        eta = (time.time() - t0) / (i - i0 + 1) * (n_rows - i - 1) / 60
        print(f'row {i + 1}/{n_rows}: {depths[i]:.2f} mm, peak {amp_map[i].mean(axis=1).max() * 1e3:.1f} mV, ~{eta:.0f} min left')
    mv(motor, ax, -n_pos * S if (n_rows - 1) % 2 == 0 else n_neg * S)                   # back to the axis
    print('2D map saved in', folder)
    return float(depths[-1])


# ------------------------------------------------ run ------------------------------------------------
if __name__ == '__main__':
    folder = os.path.join(TX, f'HV{HV:g}_{APOD}_2Dmap_{MAP_AXIS}' + (f'_{RUN_TAG}' if RUN_TAG else ''))
    os.makedirs(folder, exist_ok=True)
    here = 0.0          # NORMAL RUN: the hydrophone is at the start point.
                        # RESUME after a stop: put the needle back on the start's y/z, set RESUME = True and
                        #   here = the depth (mm from the start) it stopped at; it carries on from the first unsaved row.
    fm = FastMotor(MOTOR_PORT)
    try:
        if RESUME:                                                    # put the needle back on the start's y/z first,
            with open(os.path.join(folder, 'params.json')) as f: p = json.load(f)   # here = depth where it stopped
            focus, peak = p['focus_from_start_mm'], None
        elif CENTRE_FIRST:
            here = go_depth(fm, here, FOCUS_GUESS)                    # step out toward the expected focus
            find_center(fm)                                           # centre on the beam (y, z)
            focus, peak = find_focus(fm, FOCUS_GUESS, max(FOCUS_GUESS - 15, 1), FOCUS_GUESS + 7)
            here = focus; find_center(fm)                             # re-centre exactly at the focus (y AND z)
            amp_now = amp_at_point(4, t_trigger())
            print(f'\nAT THE FOCUS: {focus:.2f} mm from the start ({START_MM + focus:.1f} mm from the centre face), '
                  f'{amp_now * 1e3:.1f} mV = {amp_now * 1e3 / SENS:.3f} MPa')
            scope_free_run()
            input('Set CH1 V/div so this burst fills ~60-70 % of the screen (not clipped), then press Enter to map '
                  'the plane through the focus... ')
        else:
            focus, peak = None, None                                  # map from right here (after PRE_BACK_MM)
            if PRE_BACK_MM > 0:                                       # x only, toward the array; arrive moving AWAY
                b = int(round(PRE_BACK_MM * STEPS_PER_MM)); pre = int(round(1.0 * STEPS_PER_MM))
                print(f'moving {PRE_BACK_MM} mm toward the array (x only) to the map start...')
                mv(fm, 0, -DEPTH_SIGN * (b + pre)); mv(fm, 0, DEPTH_SIGN * pre)
        end = record_map(fm, here, focus, peak, folder, resume=RESUME)   # 2) back to the start, map away from it
        print(f'done - stage at {end:.2f} mm from the start, on axis')
        if focus is not None:                                         # DRIFT CHECK: back to the focus, where y was
            go_depth(fm, end, focus)                                  #   centred before the map; re-find the beam in y
            c = centre_line(fm, 1, span=3, step_mm=0.25)
            print(f'DRIFT CHECK: beam centre is {c:+.2f} mm from where y thinks the axis is '
                  + ('(fine)' if abs(c) < 0.5 else '<-- the y motor lost steps during the map'))
    finally:
        fm.close(); scope_free_run()


#2.09 22.08