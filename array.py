r"""
array_scan.py - hydrophone scans of the six_B array, driven by the Verasonics.

How it works: VSX fires all selected elements on its own clock (PRF, e.g. 20 Hz) and sends a pulse on
Trig Out -> scope CH2. There is NO trigger Arduino here. Each scan point:
  move the stage (returns when the move is done) -> SETTLE (hydrophone stops swinging)
  -> arm the scope for a SINGLE acquisition -> the next Trig Out captures exactly one burst, time-zero = trigger
  -> read that frozen record -> A480 (480 kHz lock-in amplitude). Repeat for each shot (n separate bursts).
The scope is left in normal free-run mode when the script ends.

Before running:
  - Verasonics PC: VSX running the pattern you set in APOD below (filename = 'FUS_array_111111'; VSX)
  - scope: CH1 hydrophone (50 ohm, DC, 20 MHz BW), CH2 Verasonics Trig Out; trigger CH2 rising ~1.5 V, Normal
  - HV / APOD / PRF below = what VSX is actually running (they are written into every params.json)
  - depth = distance from the CENTRE element face (mm); +x moves away from the array (check DEPTH_SIGN)

Run from PowerShell:  python array_scan.py      (edit the block at the bottom first, one step at a time)
Folders:  <TX>/HV<hv>_<apod>_<scan>   e.g. ARRAY_sixB/HV1.6_111111_2Dmap_y
"""
import numpy as np, time, os, json, datetime, serial, pyvisa
from xyz_positioner import Motor

try:                                            # keep the PC awake while this script runs (Windows)
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
except Exception:
    pass

# ------------------------------------------------ settings ------------------------------------------------
SCOPE_IP     = '172.16.43.220'
MOTOR_PORT   = 'COM3'
TX           = 'ARRAY_sixB'                     # top folder for all array data
HV           = 1.6                              # Verasonics high voltage (V) - same as the VSX slider
APOD         = '111111'                         # pattern loaded in VSX (1 = element on)
PRF          = 20                               # bursts per second - as in SetUpFUS_custom_array.m

STEPS_PER_MM = 194                              # measured: 8000 steps = 41.3 mm
DEPTH_SIGN   = +1                               # +x moves AWAY from the array
MIN_MM       = 15                               # never closer than this to the centre face (ring faces at 10.8 mm)
SENS         = 169.1                            # hydrophone sensitivity (mV/MPa)
F0, C_WATER  = 480e3, 1487                      # drive frequency (Hz), speed of sound (m/s, ~21 C)
LAM_MM       = C_WATER / F0 * 1e3               # 3.098 mm
NYQ_MM       = LAM_MM / 4                       # amplitude-map Nyquist step, 0.775 mm
STEP         = 49                               # map step: 49 steps = 0.253 mm (lambda/12) - the focus is only ~2.3 mm wide
STEP_1D      = 19                               # 1D-line step: 19 steps = 0.098 mm (lambda/32)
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
    scope.write('TRIG:A:EDGE:SOU CH2'); scope.write('TRIG:A:EDGE:SLO RIS'); scope.write('TRIG:A:LEV:CH2 1.5')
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


def folder_for(scan):
    f = os.path.join(TX, f'HV{HV:g}_{APOD}_{scan}'); os.makedirs(f, exist_ok=True); return f


def save_params(folder, **kw):
    p = dict(date=datetime.datetime.now().isoformat(timespec='seconds'), drive='Verasonics', hv_V=HV, apod=APOD,
             prf_Hz=PRF, f0_Hz=F0, c_m_per_s=C_WATER, wavelength_mm=round(LAM_MM, 4), steps_per_mm=STEPS_PER_MM,
             depth_ref='centre element face', **kw)
    with open(os.path.join(folder, 'params.json'), 'w') as f:
        json.dump(p, f, indent=2, default=float)


def note_resume(folder, **kw):
    with open(os.path.join(folder, 'params.json')) as f: p = json.load(f)
    p.setdefault('resumed', []).append(dict(date=datetime.datetime.now().isoformat(timespec='seconds'), **kw))
    with open(os.path.join(folder, 'params.json'), 'w') as f: json.dump(p, f, indent=2, default=float)


def mv(motor, axis, steps):
    d = [0, 0, 0]; d[axis] = int(steps)
    if d[axis]: motor.move(*d)


# ------------------------------------------------ centring and focus ------------------------------------------------
def centre_line(motor, axis, span, step_mm, n=2):
    """Scan one lateral axis +/-span around here; park on the centroid of the half-max region around the peak.
    (Centroid only - the array's 51 % sidelobes would fool an edge-based estimate.)"""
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
          + ('   <-- peak at the scan edge: re-place by eye' if i in (0, len(a) - 1) else ''))
    return c


def find_center(motor, n=2):
    """Coarse (+/-8 mm, 0.5 mm) then fine (+/-3 mm, 0.25 mm), y and z. ~3 min."""
    for span, step in ((8, 0.5), (3, 0.25)):
        centre_line(motor, 1, span, step, n); centre_line(motor, 2, span, step, n)


def find_focus(motor, current_mm, start_mm=26, stop_mm=40, step_mm=0.25, n=2):
    """Move to start_mm, step away from the array to stop_mm, park on the maximum. Returns (depth_mm, peak_V)."""
    if start_mm < MIN_MM: raise ValueError(f'start_mm closer than MIN_MM = {MIN_MM} mm')
    t_trig = t_trigger(); s = int(round(step_mm * STEPS_PER_MM))
    mv(motor, 0, DEPTH_SIGN * int(round((start_mm - current_mm) * STEPS_PER_MM)))
    depths = start_mm + np.arange(int(round((stop_mm - start_mm) / step_mm)) + 1) * s / STEPS_PER_MM
    a = []
    for i, d in enumerate(depths):
        if i: mv(motor, 0, DEPTH_SIGN * s)
        a.append(amp_at_point(n, t_trig)); print(f'  {d:5.2f} mm: {a[-1] * 1e3:6.1f} mV')
    i = int(np.argmax(a)); pre = int(round(1.0 * STEPS_PER_MM))
    mv(motor, 0, DEPTH_SIGN * (int(round((depths[i] - depths[-1]) * STEPS_PER_MM)) - pre)); mv(motor, 0, DEPTH_SIGN * pre)
    print(f'FOCUS at {depths[i]:.2f} mm: {a[i] * 1e3:.1f} mV = {a[i] * 1e3 / SENS:.3f} MPa'
          + ('   <-- at the end of the range: widen start/stop' if i in (0, len(a) - 1) else ''))
    return float(depths[i]), float(a[i])


def element_check(motor, current_mm, start_mm=26, stop_mm=40):
    """Per-element (or any APOD) check: centre, find the focus, re-centre there, log one row to
    <TX>/element_checks.csv. Stage is left at that focus. Returns the focus depth."""
    find_center(motor)
    focus, peak = find_focus(motor, current_mm, start_mm, stop_mm)
    find_center(motor)
    loc = motor.location() if hasattr(motor, 'location') else ''
    path = os.path.join(TX, 'element_checks.csv'); os.makedirs(TX, exist_ok=True); new = not os.path.exists(path)
    with open(path, 'a') as f:
        if new: f.write('date,apod,hv_V,focus_mm,peak_mV,peak_MPa,motor_steps\n')
        f.write(f'{datetime.datetime.now():%Y-%m-%d %H:%M},{APOD},{HV},{focus:.2f},{peak * 1e3:.1f},'
                f'{peak * 1e3 / SENS:.3f},"{loc}"\n')
    print(f'logged {APOD}: focus {focus:.2f} mm, {peak * 1e3 / SENS:.3f} MPa  -> {path}')
    return focus


# ------------------------------------------------ scans ------------------------------------------------
def _line(motor, axis, offsets, sign, n, t_trig, folder, name, pos_mm):
    amp = np.zeros((len(offsets), n)); here = 0; t0 = time.time()
    for i, off in enumerate(offsets):
        mv(motor, axis, sign * (off - here)); here = off
        for k, (v, t) in enumerate(read_shots(n)): amp[i, k] = a480_of(v, t, t_trig)
        if i % 25 == 0 or i == len(offsets) - 1:
            np.savez(os.path.join(folder, f'{name}.npz'), pos_mm=pos_mm[:i + 1], amp=amp[:i + 1])
            eta = (time.time() - t0) / (i + 1) * (len(offsets) - i - 1) / 60
            print(f'  {name}: {i + 1}/{len(offsets)}  {pos_mm[i]:+7.2f} mm  {amp[i].mean() * 1e3:6.1f} mV  ~{eta:.0f} min left')


def record_lines(motor, current_mm, n=2, lat_span=8, ax_start_mm=20, ax_stop_mm=45, water=''):
    """Start CENTRED at the focus (current_mm). y and z lines +/-lat_span through it, then the axial line
    ax_start_mm -> ax_stop_mm (0.098 mm steps). Stage is left at ax_stop_mm, on axis."""
    if ax_start_mm < MIN_MM: raise ValueError(f'ax_start_mm closer than MIN_MM = {MIN_MM} mm')
    folder = folder_for('1Dlines'); S = STEP_1D
    m = int(round(lat_span * STEPS_PER_MM / S)); m_ax = int(round((ax_stop_mm - ax_start_mm) * STEPS_PER_MM / S))
    save_params(folder, scan='1D lines', lateral_depth_mm=current_mm, lateral_span_mm=lat_span, step_mm=S / STEPS_PER_MM,
                axial_start_mm=ax_start_mm, axial_stop_mm=ax_stop_mm, shots_per_point=n, water=water)
    t_trig = t_trigger(); offs = np.arange(-m, m + 1) * S
    for axis, name in ((1, 'y_line'), (2, 'z_line')):
        _line(motor, axis, offs, 1, n, t_trig, folder, name, offs / STEPS_PER_MM)
        mv(motor, axis, -offs[-1])                                                     # back to centre
    mv(motor, 0, DEPTH_SIGN * int(round((ax_start_mm - current_mm) * STEPS_PER_MM)))
    offs = np.arange(0, m_ax + 1) * S
    _line(motor, 0, offs, DEPTH_SIGN, n, t_trig, folder, 'axial_line', ax_start_mm + offs / STEPS_PER_MM)
    print(f'1D lines saved in {folder}  (stage at ~{ax_start_mm + offs[-1] / STEPS_PER_MM:.1f} mm, on axis)')
    return ax_start_mm + offs[-1] / STEPS_PER_MM


def record_depth_map(motor, current_mm, axis='y', start_mm=20, stop_mm=45, lat_span=8, n=2, resume=False, water=''):
    """Depth x lateral map (axis 'y' = horizontal, 'z' = vertical), 0.253 mm steps.
    Start CENTRED at current_mm. resume=True continues a stopped map from its first unsaved row
    (start it centred at the same depth scale). Returns the last row's depth (stage left there, on axis)."""
    if start_mm < MIN_MM: raise ValueError(f'start_mm closer than MIN_MM = {MIN_MM} mm')
    ax = {'y': 1, 'z': 2}[axis]; folder = folder_for(f'2Dmap_{axis}'); S = STEP; dx = S / STEPS_PER_MM
    n_lat = int(round(lat_span / dx)); n_rows = int(round((stop_mm - start_mm) / dx)) + 1
    depths = start_mm + np.arange(n_rows) * dx; laterals = np.arange(-n_lat, n_lat + 1) * dx
    amp_map = np.zeros((n_rows, len(laterals), n)); f_amp = os.path.join(folder, f'{TX}_amp_map.npy')
    if resume and os.path.exists(f_amp) and np.load(f_amp).shape == amp_map.shape:
        amp_map = np.load(f_amp)
    done = amp_map.reshape(n_rows, -1).any(axis=1)
    if done.all(): print('map already complete'); return float(depths[-1])
    i0 = int(np.argmin(done)) if done.any() else 0
    if i0 == 0:
        np.save(os.path.join(folder, f'{TX}_depths.npy'), depths); np.save(os.path.join(folder, f'{TX}_laterals.npy'), laterals)
        save_params(folder, scan=f'2D map depth x {axis}', step_mm=dx, step_over_lambda=dx / LAM_MM, start_mm=start_mm,
                    stop_mm=float(depths[-1]), lateral_span_mm=float(laterals[-1]), rows=n_rows, cols=len(laterals),
                    shots_per_point=n, water=water)
    else:
        note_resume(folder, row=i0 + 1, depth_mm=float(depths[i0]))
    print(f'2D map depth x {axis}: {n_rows} x {len(laterals)} points, step {dx:.3f} mm, starting at row {i0 + 1}')
    t_trig = t_trigger()
    mv(motor, 0, DEPTH_SIGN * int(round((depths[i0] - current_mm) * STEPS_PER_MM)))      # to the first row needed
    mv(motor, ax, -n_lat * S)                                                           # centre -> edge
    t0 = time.time()
    for i in range(i0, n_rows):
        if i > i0: mv(motor, 0, DEPTH_SIGN * S)
        for j in range(len(laterals)):
            if j: mv(motor, ax, S)
            for k, (v, t) in enumerate(read_shots(n)): amp_map[i, j, k] = a480_of(v, t, t_trig)
        mv(motor, ax, -2 * n_lat * S)                                                   # back to the edge
        np.save(f_amp, amp_map)
        eta = (time.time() - t0) / (i - i0 + 1) * (n_rows - i - 1) / 60
        print(f'row {i + 1}/{n_rows}: {depths[i]:.2f} mm, peak {amp_map[i].mean(axis=1).max() * 1e3:.1f} mV, ~{eta:.0f} min left')
    mv(motor, ax, n_lat * S)                                                            # back to the axis
    print('2D map saved in', folder)
    return float(depths[-1])


def record_yz(motor, depth_mm, lat_span=6, n=2, resume=False, water=''):
    """y x z cross-section at the current depth (x never moves), 0.253 mm steps. Start CENTRED.
    resume=True continues a stopped scan from its first unsaved z row (start it centred again). Ends on centre."""
    folder = folder_for(f'YZ_{round(depth_mm, 1):g}mm'); S = STEP; dx = S / STEPS_PER_MM
    n_lat = int(round(lat_span / dx)); lat = np.arange(-n_lat, n_lat + 1) * dx
    amp_map = np.zeros((len(lat), len(lat), n)); f_amp = os.path.join(folder, f'{TX}_amp_map.npy')
    if resume and os.path.exists(f_amp) and np.load(f_amp).shape == amp_map.shape:
        amp_map = np.load(f_amp)
    done = amp_map.reshape(len(lat), -1).any(axis=1)
    if done.all(): print('cross-section already complete'); return
    i0 = int(np.argmin(done)) if done.any() else 0
    if i0 == 0:
        np.save(os.path.join(folder, f'{TX}_laterals.npy'), lat)
        save_params(folder, scan='YZ cross-section', depth_mm=depth_mm, step_mm=dx, step_over_lambda=dx / LAM_MM,
                    lateral_span_mm=float(lat[-1]), rows=len(lat), cols=len(lat), shots_per_point=n, water=water)
    else:
        note_resume(folder, row=i0 + 1, z_mm=float(lat[i0]))
    print(f'YZ at {depth_mm:g} mm: {len(lat)} x {len(lat)} points, step {dx:.3f} mm, starting at row {i0 + 1}')
    t_trig = t_trigger()
    motor.move(0, -n_lat * S, (-n_lat + i0) * S)                                        # centre -> start corner
    t0 = time.time()
    for i in range(i0, len(lat)):                                                       # z rows
        if i > i0: mv(motor, 2, S)
        for j in range(len(lat)):                                                       # y across
            if j: mv(motor, 1, S)
            for k, (v, t) in enumerate(read_shots(n)): amp_map[i, j, k] = a480_of(v, t, t_trig)
        mv(motor, 1, -2 * n_lat * S)
        np.save(f_amp, amp_map)
        eta = (time.time() - t0) / (i - i0 + 1) * (len(lat) - i - 1) / 60
        print(f'row {i + 1}/{len(lat)}: z {lat[i]:+.2f} mm, peak {amp_map[i].mean(axis=1).max() * 1e3:.1f} mV, ~{eta:.0f} min left')
    motor.move(0, n_lat * S, -n_lat * S)                                                # back to centre
    print('YZ saved in', folder)


def goto(motor, here_mm, target_mm):
    """x only: from here_mm to target_mm (mm from the centre face)."""
    if target_mm < MIN_MM: raise ValueError(f'{target_mm} mm is closer than MIN_MM = {MIN_MM} mm')
    mv(motor, 0, DEPTH_SIGN * int(round((target_mm - here_mm) * STEPS_PER_MM)))


# ------------------------------------------------ run ------------------------------------------------
if __name__ == '__main__':
    W      = '21.9 C, 2.3 mg/L O2'    # water temperature / O2 - update each session
    here   = 30.0                     # where the hydrophone is NOW: mm from the centre element face
    focus  = 32.0                     # all-elements focus from ARRAY_sixB/element_checks.csv (used by the scans)
    DO     = 'check'                  # 'check' | 'lines' | 'map_y' | 'map_z' | 'yz'
    RESUME = False                    # True = continue a stopped map / cross-section from its first unsaved row

    fm = FastMotor(MOTOR_PORT)
    try:
        if DO == 'check':
            # per-element (or any APOD) check: set APOD at the top to what VSX runs (100000, 010000, ..., 111111).
            # Logs one row to ARRAY_sixB/element_checks.csv; the stage is left centred at that focus.
            end = element_check(fm, current_mm=here, start_mm=26, stop_mm=40)
        else:
            goto(fm, here, focus); find_center(fm)                  # park centred at the focus first
            if DO == 'lines':   end = record_lines(fm, focus, lat_span=8, ax_start_mm=20, ax_stop_mm=45, water=W)
            elif DO == 'map_y': end = record_depth_map(fm, focus, 'y', 20, 45, lat_span=8, resume=RESUME, water=W)
            elif DO == 'map_z': end = record_depth_map(fm, focus, 'z', 20, 45, lat_span=8, resume=RESUME, water=W)
            elif DO == 'yz':    record_yz(fm, focus, lat_span=6, resume=RESUME, water=W); end = focus
            else: raise ValueError(f'unknown DO = {DO}')
        print(f'done - stage now at {end:.2f} mm from the centre face: set here = {end:.2f} for the next run')
    finally:
        fm.close(); scope_free_run()