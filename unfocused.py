import numpy as np, time, serial
from TekronixMDO4000 import take_mesurment
import os
import pyvisa                                                     

from xyz_positioner import Motor

#document this - go through and make the edits for a 2D map

PORT = 'COM7'            # trigger Arduino on THIS PC com7 on verasonics
SCOPE_IP = '172.16.43.220'  # check on the scope: Utility -> I/O
MOTOR_PORT = 'COM8'      # added - motor Arduino on THIS PC com8 on verasonics

STEPS_PER_MM = 194       # added - measured: 8000 steps = 41.3 mm
DEPTH_AXIS = 0           # added - x = depth
DEPTH_SIGN = +1          # added - +x moves AWAY from the face
LAT_AXES = (1, 2)        # added - y, z = lateral

print('opening', PORT)
ser = serial.Serial(PORT, 9600, timeout=1, write_timeout=2); time.sleep(2.5)
print('Arduino ready')

scope = pyvisa.ResourceManager('@py').open_resource(f'TCPIP0::{SCOPE_IP}::inst0::INSTR')   # added
scope.write('TRIG:A:EDGE:SOU CH2'); scope.write('TRIG:A:LEV:CH2 1.5'); scope.write('TRIG:A:MOD NORM')  # added
scope.write('ACQ:STOPA RUNST'); scope.write('ACQ:STATE RUN')      # added - free-running so take_mesurment works



#----------------Nov 23 functions---------------------
def distance_to_transducer(v, t, t_trigger, c=1487, gen_delay=0.45e-6, f0=480e3):
    """distance (mm) = (time received - time triggered) x speed of sound"""
    noise = v[t < t_trigger]                                  # before the trigger = just noise
    v = v - np.median(noise)                                  # remove DC offset
    after = t > t_trigger + 5e-6                              # ignore trigger crosstalk (<7 mm)
    # added - smooth 480 kHz envelope so the threshold can't jump between cycles
    k = int(round(1 / (f0 * (t[1] - t[0]))))
    env = 2 * np.abs(np.convolve(v * np.exp(-2j * np.pi * f0 * t), np.ones(k) / k, 'same'))
    t_arr = t[after][np.argmax(env[after] > 0.5 * env[after].max())]   # first point at 50% of the burst
    return (t_arr - t_trigger - gen_delay) * c * 1e3

# record the start position

def record(vpp, n=5, tx='T10'):
    # find center first - include the function
    folder = os.path.join(tx, f'{vpp:g}Vpp')            # e.g. T5\1Vpp, T5\1.5Vpp ...
    os.makedirs(folder, exist_ok=True)
    for k in range(n):
        ser.write(b'1'); time.sleep(0.2)                  # added sleep - let the new burst land on screen
        print(f'  shot {k}: fired, reading scope...', end=' ', flush=True)
        measurement, t = take_mesurment(ip=SCOPE_IP)
        t_trigger = -float(scope.query('WFMO:XZE?'))     # trigger position on the t axis (s)
        print(f'distance: {distance_to_transducer(measurement, t, t_trigger):.2f} mm', end=' | ')
        np.save(os.path.join(folder, f'{tx}_{vpp:g}Vpp_shot{k}.npy'), np.vstack([t, measurement]))
        print(f'max {measurement.max()*1e3:.1f} mV, min {measurement.min()*1e3:.1f} mV')
    print(f'distance: {distance_to_transducer(measurement, t, t_trigger):.2f} mm')


# For T5
#temp=21.7 gas=3.0mg/L02
# ^ include this in excel sheet for each measurement
# Also include the position maybe? at least how far back the hydrophone is from the transducer


def find_center(motor_object, hifu_object, t_trigger=None, target_mm=18.24, iterations=3, n=3):
    '''
    Part 1: time of flight -> move the hydrophone to target_mm from the face.
    Part 2: find the x-y beam centre at that depth (narrowing scan, like the original).
    hifu_object: the open serial port to the trigger Arduino (ser)
    t_trigger: trigger position on the scope time axis (s) - None = read it from the scope
    Returns the final motor location (steps).
    '''
    # use this for 
    def shoot():
        hifu_object.write(b'1')                             # Arduino trigger and pulse
        time.sleep(0.2)                                     # Let scope capture
        return take_mesurment(ip=SCOPE_IP)

    def move_mm(axis, mm):                                  # added back
        d = [0, 0, 0]
        d[axis] = int(round(mm * STEPS_PER_MM))             
        motor_object.move(*d)                               # move(0, 1000, 0)

    def dist():                                             # added
        v, t = shoot()
        tt = t_trigger if t_trigger is not None else -float(scope.query('WFMO:XZE?'))
        return distance_to_transducer(v, t, tt)

    # ---- part 1: depth from time of flight (move, then re-check and correct once) ----
    # doesn't really work
    """
    for _ in range(0):
        d = np.median([dist() for _ in range(n)])
        steps = int(round((target_mm - d) * STEPS_PER_MM)) * DEPTH_SIGN
        print(f'distance: {d:.2f} mm -> moving {target_mm - d:+.2f} mm ({steps:+d} steps on x)')
        if not 3 < d < 60:
            raise RuntimeError(f'ToF distance {d:.1f} mm looks wrong - check t_trigger / signal')
        if input('  move? (y/n): ').strip().lower() != 'y':   # added - check before moving
            return motor_object.location()
        move_mm(DEPTH_AXIS, DEPTH_SIGN * (target_mm - d))
    """

    # ---- part 2: x-y centre; range halves each iteration (+/-6, 3, 1.5 mm; steps 1, 0.5, 0.25 mm) ----
    for i in range(iterations):
        span, step = 6 / 2**i, 1 / 2**i                         # +/- 6mm, 1mm steps
        for ax in LAT_AXES:                                     # goes over the two axes (y, z) in turn
            pos = np.arange(-span, span + 1e-9, step)
            move_mm(ax, pos[0])                                 # go to the left edge
            a = []
            for k, p in enumerate(pos):
                if k: move_mm(ax, step)
                a.append(np.mean([np.ptp(shoot()[0]) for _ in range(n)]))   # shoots and calculates pp amplitude
            best = pos[np.argmax(a)]                            # position of the largest value
            move_mm(ax, best - pos[-1])                         # go back to the max
            print(f'iter {i} axis {ax}: max {max(a)*1e3:.1f} mV at {best:+.2f} mm')

    print(f'CENTRED - distance now {np.median([dist() for _ in range(n)]):.2f} mm')   # added
    return motor_object.location()                              # Final positions


## 2D map:

# Natural focus = D^2*f/4*V = 15^2*0.48/4*1.481 = 18.24mm
# therefore near field < 18.24mm and far field is > 18.24mm

# similar to protocal 002
# DOCUMENT
def record_2D_map(vpp, n=3, tx='T4', save_raw=True):
    # lambda = c/f = 1487/480e3 = 3.098 mm -> lambda/4 = 0.7745 mm -> x194 steps/mm = 150 steps (0.773 mm)
    STEP = 150
    folder = os.path.join(tx, f'{vpp:g}Vpp_2Dmap')
    os.makedirs(folder, exist_ok=True)
    if save_raw: os.makedirs(os.path.join(folder, 'raw'), exist_ok=True)

    depths = np.arange(53) * STEP / STEPS_PER_MM           # 0 -> 40.2 mm from the start point
    laterals = np.arange(-13, 14) * STEP / STEPS_PER_MM    # -10.05 -> +10.05 mm
    amp_map = np.zeros((len(depths), len(laterals), n))    # A480 per shot (V)   <- for the report
    ptp_map = np.zeros((len(depths), len(laterals), n))    # peak-to-peak per shot (V), for comparison

    t_trig = -float(scope.query('WFMO:XZE?'))              # trigger position on the t axis (s)

    def a480(v, t):                                        # 480 kHz amplitude of the sound only
        k = int(round(1 / (480e3 * (t[1] - t[0]))))        # samples per cycle
        env = 2 * np.abs(np.convolve((v - np.median(v)) * np.exp(-2j*np.pi*480e3*t), np.ones(k)/k, 'same'))
        return env[t > t_trig + 5e-6].max()                # skip the first 5 us (trigger crosstalk)

    motor.move(0, -13 * STEP, 0)                           # centre -> left edge (once)

    for i in range(len(depths)):
        if i: motor.move(STEP, 0, 0)                       # one step AWAY from the face (+x)

        for j in range(len(laterals)):
            if j: motor.move(0, STEP, 0)                   # one step right (+y)
            for k in range(n):
                ser.write(b'1'); time.sleep(0.2)
                measurement, t = take_mesurment(ip=SCOPE_IP)
                amp_map[i, j, k] = a480(measurement, t)
                ptp_map[i, j, k] = np.ptp(measurement)
                if save_raw:
                    np.save(os.path.join(folder, 'raw', f'{tx}_d{i:02d}_l{j:02d}_s{k}.npy'), np.vstack([t, measurement]))

        motor.move(0, -26 * STEP, 0)                       # right edge -> left edge
        np.save(os.path.join(folder, f'{tx}_amp_map.npy'), amp_map)          # saved every row
        np.save(os.path.join(folder, f'{tx}_ptp_map.npy'), ptp_map)
        print(f'row {i+1}/{len(depths)}: depth {depths[i]:.2f} mm, peak {amp_map[i].mean(axis=1).max()*1e3:.1f} mV')

    np.save(os.path.join(folder, f'{tx}_depths.npy'), depths)
    np.save(os.path.join(folder, f'{tx}_laterals.npy'), laterals)
    print('2D map saved in', folder)

# also need to do the area of the face of the trnasducer at the natural focus point
# DOCUMENT THIS
def record_cross_section(vpp, n=3, tx='T4', save_raw=True):
    # lambda/4 = 0.7745 mm -> 150 steps (0.773 mm); grid +/-13 steps = +/-10.05 mm in y and z
    STEP = 150
    folder = os.path.join(tx, f'{vpp:g}Vpp_YZslice')
    os.makedirs(folder, exist_ok=True)
    if save_raw: os.makedirs(os.path.join(folder, 'raw'), exist_ok=True)

    ys = np.arange(-13, 14) * STEP / STEPS_PER_MM          # -10.05 -> +10.05 mm
    zs = np.arange(-13, 14) * STEP / STEPS_PER_MM
    amp_map = np.zeros((len(zs), len(ys), n))              # A480 per shot (V)
    ptp_map = np.zeros((len(zs), len(ys), n))

    t_trig = -float(scope.query('WFMO:XZE?'))

    def a480(v, t):                                        # 480 kHz amplitude of the sound only
        k = int(round(1 / (480e3 * (t[1] - t[0]))))
        env = 2 * np.abs(np.convolve((v - np.median(v)) * np.exp(-2j*np.pi*480e3*t), np.ones(k)/k, 'same'))
        return env[t > t_trig + 5e-6].max()

    motor.move(0, -13 * STEP, -13 * STEP)                  # centre -> corner (y = -10, z = -10), once

    for i in range(len(zs)):
        if i: motor.move(0, 0, STEP)                       # next row: z up one step  (x never moves)

        for j in range(len(ys)):
            if j: motor.move(0, STEP, 0)                   # step right in y
            for k in range(n):
                ser.write(b'1'); time.sleep(0.2)
                measurement, t = take_mesurment(ip=SCOPE_IP)
                amp_map[i, j, k] = a480(measurement, t)
                ptp_map[i, j, k] = np.ptp(measurement)
                if save_raw:
                    np.save(os.path.join(folder, 'raw', f'{tx}_z{i:02d}_y{j:02d}_s{k}.npy'), np.vstack([t, measurement]))

        motor.move(0, -26 * STEP, 0)                       # back to y = -10 for the next row
        np.save(os.path.join(folder, f'{tx}_amp_map.npy'), amp_map)          # saved every row
        np.save(os.path.join(folder, f'{tx}_ptp_map.npy'), ptp_map)
        print(f'row {i+1}/{len(zs)}: z {zs[i]:+.2f} mm, peak {amp_map[i].mean(axis=1).max()*1e3:.1f} mV')

    np.save(os.path.join(folder, f'{tx}_ys.npy'), ys)
    np.save(os.path.join(folder, f'{tx}_zs.npy'), zs)
    print('YZ slice saved in', folder)



#IMPORT MATTS FIND FOCUS AND USE THAT TO FIND THE FOCUS OF THE TRANSDUCER




# =====================================================================================================
#  ADD-ON (Nov 28) - nothing above this line is changed
#  - FastMotor: keeps the motor port open (no 2 s Arduino reset per move) -> ~2x faster scans
#  - find_center_fast / check_alignment: half-max centroid centring in the far field (~3 min)
#  - record_1D_lines: y, z through the centre + axial line, at 8x Nyquist (lambda/32)
#  - record_2D_map_fine: depth x lateral map at 2x Nyquist (lambda/8)
#  - every scan writes params.json with the key values (wavelength, step, ranges, ...)
# =====================================================================================================
import json, datetime

F0       = 480e3                                # drive frequency (Hz)
C_WATER  = 1487                                 # speed of sound in water (m/s), ~21 C
LAM_MM   = C_WATER / F0 * 1e3                   # wavelength = 3.098 mm
NYQ_MM   = LAM_MM / 4                           # Nyquist step for an amplitude map = lambda/4 = 0.775 mm
STEP_1D  = 19                                   # lambda/32 = 8x Nyquist  -> 19 steps = 0.098 mm
STEP_2D  = 75                                   # lambda/8  = 2x Nyquist  -> 75 steps = 0.387 mm
MIN_MM   = 1                                    # never move closer to the face than this (mm)


class FastMotor(Motor):
    """Same as Motor, but the serial port stays open, so each move doesn't reset the Arduino (saves ~2 s/move).
    Waits for the Arduino's reply after each move, like SerialArduino does (timeout = max wait in s)."""
    def __init__(self, com_port, step_size=1, speed=1, timeout=30):
        super().__init__(com_port=com_port, baudrate=9600, step_size=step_size, speed=speed)
        self._ser = serial.Serial(com_port, 9600, timeout=timeout); time.sleep(2.5)

    def send_command(self, command):
        self._ser.reset_input_buffer(); self._ser.write(command)
        return self._ser.readline().decode(errors='ignore').strip()

    def close(self):
        self._ser.close()


def fire_and_read(n):
    """Fire n bursts and read CH1 after each. Returns [(v, t), ...]. Retries USB / scope hiccups."""
    out = []
    for _ in range(n):
        for attempt in range(5):
            try:
                ser.write(b'1'); time.sleep(0.2)
                out.append(take_mesurment(ip=SCOPE_IP)); break
            except Exception as e:
                print(f'  {type(e).__name__} - retrying ({attempt + 1}/5)'); time.sleep(3)
                if isinstance(e, serial.SerialException):
                    ser.close(); time.sleep(2); ser.open(); time.sleep(2.5)
        else:
            raise RuntimeError('trigger / scope not responding')
    return out


def a480_of(v, t, t_trig):
    """480 kHz amplitude of the sound only (V): lock-in envelope, skipping 5 us of trigger crosstalk."""
    k = int(round(1 / (F0 * (t[1] - t[0]))))
    env = 2 * np.abs(np.convolve((v - np.median(v)) * np.exp(-2j * np.pi * F0 * t), np.ones(k) / k, 'same'))
    return env[t > t_trig + 5e-6].max()


def save_params(folder, **kw):
    """Write the key scan values next to the data."""
    p = dict(date=datetime.datetime.now().isoformat(timespec='seconds'), f0_Hz=F0, c_m_per_s=C_WATER,
             wavelength_mm=round(LAM_MM, 4), nyquist_step_mm=round(NYQ_MM, 4), steps_per_mm=STEPS_PER_MM, **kw)
    with open(os.path.join(folder, 'params.json'), 'w') as f:
        json.dump(p, f, indent=2, default=float)


# ------------------------------------------------ centring ------------------------------------------------
def centre_line(motor, axis, span=8, step_mm=1.0, n=2, edge_frac=0.3):
    """Scan one lateral axis +/-span mm around the current point and park on the beam centre.
    Two estimates:
      - centroid of the half-max region around the peak (accurate in the smooth far field)
      - midpoint of the beam's outer edges (first/last point above edge_frac x max) - robust to near-field hot spots
    If they agree within 0.5 mm -> use the centroid; otherwise -> use the edge midpoint and warn.
    Returns the chosen centre offset (mm)."""
    t_trig = -float(scope.query('WFMO:XZE?'))
    s = int(round(step_mm * STEPS_PER_MM)); m = int(round(span / step_mm))
    offs = np.arange(-m, m + 1) * s                              # motor steps
    a, here = [], 0
    for off in offs:
        d = [0, 0, 0]; d[axis] = int(off - here); motor.move(*d); here = off
        a.append(np.mean([a480_of(v, t, t_trig) for v, t in fire_and_read(n)]))
    a = np.array(a); pos = offs / STEPS_PER_MM

    i = int(a.argmax()); l = r = i                               # 1) half-max centroid around the peak
    while l > 0 and a[l - 1] >= a.max() / 2: l -= 1
    while r < len(a) - 1 and a[r + 1] >= a.max() / 2: r += 1
    c_cent = np.sum(pos[l:r + 1] * a[l:r + 1]) / np.sum(a[l:r + 1])

    above = np.where(a >= edge_frac * a.max())[0]                # 2) midpoint of the outer beam edges
    c_edge = (pos[above[0]] + pos[above[-1]]) / 2

    edge_hit = above[0] == 0 or above[-1] == len(a) - 1          # beam wider than the scan -> edges unreliable
    agree = abs(c_cent - c_edge) < 0.5
    c = c_cent if (agree or edge_hit) else c_edge
    pre = int(round(1.0 * STEPS_PER_MM))                                             # anti-backlash: overshoot 1 mm,
    d = [0, 0, 0]; d[axis] = int(round(c * STEPS_PER_MM) - here) - pre; motor.move(*d)   # then approach the centre
    d = [0, 0, 0]; d[axis] = pre; motor.move(*d)                                      # from the same side as the scan

    print(f'  axis {"xyz"[axis]}: centroid {c_cent:+.2f}, edge-midpoint {c_edge:+.2f} mm -> using {c:+.2f} '
          f'({"agree" if agree else "DISAGREE: hot spot? used edges - better to centre further from the face"}), '
          f'peak {a.max() * 1e3:.1f} mV')
    if above[0] == 0 or above[-1] == len(a) - 1:
        print('    <-- beam reaches the scan edge: increase span or re-place by eye')
    return c





def find_center_fast(motor, span=8, n=2):
    """y, z, then y again (z changed). ~51 points, ~2-3 min with FastMotor. Returns (dy, dz) total offset."""
    dy = centre_line(motor, 1, span, n=n); dz = centre_line(motor, 2, span, n=n); dy += centre_line(motor, 1, span, n=n)
    return dy, dz


def check_alignment(motor, current_mm, near_mm=12, span=8):
    """Centre at the current (far) depth, move toward the face to near_mm, centre again.
    Shift > 0.5 mm over ~20 mm => transducer tilted: fix the mount. Leaves the stage centred at near_mm."""
    if near_mm < MIN_MM: raise ValueError('near_mm too close to the face')
    print(f'centring at {current_mm:.1f} mm'); find_center_fast(motor, span)
    motor.move(DEPTH_SIGN * int(round((near_mm - current_mm) * STEPS_PER_MM)), 0, 0)
    print(f'centring at {near_mm:.1f} mm'); dy, dz = find_center_fast(motor, span)
    L = current_mm - near_mm
    print(f'shift over {L:.1f} mm: y {dy:+.2f} mm ({np.degrees(np.arctan(dy / L)):+.1f} deg), '
          f'z {dz:+.2f} mm ({np.degrees(np.arctan(dz / L)):+.1f} deg)  ->  '
          + ('ALIGNED' if max(abs(dy), abs(dz)) < 0.5 else 'TILTED - fix the mount'))
    return dy, dz


def find_focus(motor, current_mm, stop_mm=30, step_mm=0.5, n=2):
    """Step AWAY from the face along the axis from current_mm to stop_mm, measure A480 at each point,
    then move back to the maximum (the natural focus). Start centred, at ~10-12 mm. Returns focus depth (mm)."""
    t_trig = -float(scope.query('WFMO:XZE?'))
    s = int(round(step_mm * STEPS_PER_MM))
    depths = current_mm + np.arange(int(round((stop_mm - current_mm) / step_mm)) + 1) * s / STEPS_PER_MM
    a = []
    for i, d in enumerate(depths):
        if i: motor.move(DEPTH_SIGN * s, 0, 0)                                   # one step away from the face
        a.append(np.mean([a480_of(v, t, t_trig) for v, t in fire_and_read(n)]))
        print(f'  {d:5.1f} mm: {a[-1] * 1e3:6.1f} mV')
    i = int(np.argmax(a))
    pre = int(round(1.0 * STEPS_PER_MM))                                         # anti-backlash: go 1 mm past toward the face,
    motor.move(DEPTH_SIGN * (int(round((depths[i] - depths[-1]) * STEPS_PER_MM)) - pre), 0, 0)
    motor.move(DEPTH_SIGN * pre, 0, 0)                                           # then approach the peak moving away (same as the scan)
    print(f'FOCUS at {depths[i]:.1f} mm ({a[i] * 1e3:.1f} mV, {a[i] * 1e3 / 169.1:.3f} MPa)' +
          ('   <-- at the end of the range: increase stop_mm' if i == len(a) - 1 else ''))
    return float(depths[i])


# ------------------------------------------------ 1D lines ------------------------------------------------
def _line(motor, axis, offsets, sign, n, t_trig, folder, name, pos_mm, save_raw):
    """Measure at each offset (motor steps from the starting point, increasing) along one axis.
    sign flips the motor direction (DEPTH_SIGN for depth). Stage is left at the last offset.
    Saves <name>.npz (pos_mm, amp, ptp; amp/ptp are V, one column per shot) every 25 points."""
    amp = np.zeros((len(offsets), n)); ptp = np.zeros_like(amp); here = 0; t0 = time.time()
    for i, off in enumerate(offsets):
        d = [0, 0, 0]; d[axis] = int(sign * (off - here))
        if d[axis]: motor.move(*d)
        here = off
        for k, (v, t) in enumerate(fire_and_read(n)):
            amp[i, k] = a480_of(v, t, t_trig); ptp[i, k] = np.ptp(v)
            if save_raw:
                np.save(os.path.join(folder, 'raw', f'{name}_{i:04d}_s{k}.npy'), np.vstack([t, v]).astype(np.float32))
        if i % 25 == 0 or i == len(offsets) - 1:
            np.savez(os.path.join(folder, f'{name}.npz'), pos_mm=pos_mm[:i + 1], amp=amp[:i + 1], ptp=ptp[:i + 1])
            eta = (time.time() - t0) / (i + 1) * (len(offsets) - i - 1) / 60
            print(f'  {name}: {i + 1}/{len(offsets)}  pos {pos_mm[i]:+7.2f} mm  {amp[i].mean() * 1e3:6.1f} mV  ~{eta:.0f} min left')
    return amp


def record_1D_lines(motor, vpp, current_mm, tx='T6', n=2, lat_depth_mm=17.5, lat_span=15,
                    ax_start_mm=3, ax_stop_mm=60, save_raw=True, water=''):
    """Adam's 1D lines at 8x Nyquist (19 steps = 0.098 mm). Start: hydrophone CENTRED (find_center_fast),
    at current_mm from the face (read from the scope burst start: (us - 0.45) x 1.487).
      1) move to lat_depth_mm; y line +/-lat_span, back to centre; z line +/-lat_span, back to centre
      2) move to ax_start_mm; axial line straight back to ax_stop_mm (stage is left there)
    Files in <tx>/<vpp>Vpp_1Dlines: y_line.npz, z_line.npz, axial_line.npz, params.json (+ raw/)."""
    for d in (lat_depth_mm, ax_start_mm):
        if d < MIN_MM: raise ValueError(f'{d} mm is closer than MIN_MM = {MIN_MM} mm')
    folder = os.path.join(tx, f'{vpp:g}Vpp_1Dlines'); os.makedirs(folder, exist_ok=True)
    if save_raw: os.makedirs(os.path.join(folder, 'raw'), exist_ok=True)
    S = STEP_1D; dx = S / STEPS_PER_MM
    m_lat = int(round(lat_span / dx)); m_ax = int(round((ax_stop_mm - ax_start_mm) / dx))
    npts = 2 * (2 * m_lat + 1) + m_ax + 1
    save_params(folder, scan='1D lines', tx=tx, vpp=vpp, shots_per_point=n, step_steps=S, step_mm=dx,
                step_over_lambda=dx / LAM_MM, x_nyquist=NYQ_MM / dx, start_mm=current_mm,
                lateral_depth_mm=lat_depth_mm, lateral_span_mm=lat_span, axial_start_mm=ax_start_mm,
                axial_stop_mm=ax_stop_mm, points=npts, water=water)
    print(f'1D lines: step {dx:.3f} mm (lambda/{LAM_MM / dx:.0f}, {NYQ_MM / dx:.1f}x Nyquist), {npts} points')
    t_trig = -float(scope.query('WFMO:XZE?'))
    cur = current_mm

    # 1) lateral lines at lat_depth_mm
    motor.move(DEPTH_SIGN * int(round((lat_depth_mm - cur) * STEPS_PER_MM)), 0, 0); cur = lat_depth_mm
    offs = np.arange(-m_lat, m_lat + 1) * S
    for axis, name in ((1, 'y_line'), (2, 'z_line')):
        _line(motor, axis, offs, 1, n, t_trig, folder, name, offs / STEPS_PER_MM, save_raw)
        d = [0, 0, 0]; d[axis] = int(-offs[-1]); motor.move(*d)          # back to centre

    # 2) axial line from ax_start_mm straight back
    motor.move(DEPTH_SIGN * int(round((ax_start_mm - cur) * STEPS_PER_MM)), 0, 0); cur = ax_start_mm
    offs = np.arange(0, m_ax + 1) * S
    _line(motor, 0, offs, DEPTH_SIGN, n, t_trig, folder, 'axial_line', ax_start_mm + offs / STEPS_PER_MM, save_raw)
    print(f'1D lines saved in {folder}  (stage now at ~{ax_start_mm + offs[-1] / STEPS_PER_MM:.1f} mm, on axis)')

def record_lateral_lines(motor, vpp, current_mm, tx='T6', n=2, lat_span=15, save_raw=True, water=''):
    """y and z 1D lines through the current (centred) point at 8x Nyquist (19 steps = 0.098 mm).
    NO depth (x) moves - usable while the x motor is broken. Stage returns to the centre after each line.
    Files in <tx>/<vpp>Vpp_lateral_<depth>mm: y_line.npz, z_line.npz, params.json (+ raw/)."""
    folder = os.path.join(tx, f'{vpp:g}Vpp_lateral_{current_mm:g}mm'); os.makedirs(folder, exist_ok=True)
    if save_raw: os.makedirs(os.path.join(folder, 'raw'), exist_ok=True)
    S = STEP_1D; dx = S / STEPS_PER_MM; m_lat = int(round(lat_span / dx))
    offs = np.arange(-m_lat, m_lat + 1) * S
    save_params(folder, scan='lateral 1D lines (y, z)', tx=tx, vpp=vpp, shots_per_point=n, step_steps=S, step_mm=dx,
                step_over_lambda=dx / LAM_MM, x_nyquist=NYQ_MM / dx, depth_mm=current_mm,
                lateral_span_mm=lat_span, points=2 * len(offs), water=water)
    print(f'lateral lines at {current_mm} mm: step {dx:.3f} mm ({NYQ_MM / dx:.1f}x Nyquist), {2 * len(offs)} points')
    t_trig = -float(scope.query('WFMO:XZE?'))
    for axis, name in ((1, 'y_line'), (2, 'z_line')):
        _line(motor, axis, offs, 1, n, t_trig, folder, name, offs / STEPS_PER_MM, save_raw)
        d = [0, 0, 0]; d[axis] = int(-offs[-1]); motor.move(*d)          # back to centre
    print('lateral lines saved in', folder)


# ------------------------------------------------ fine 2D map ------------------------------------------------
def record_2D_map_fine(motor, vpp, current_mm, tx='T6', n=2, start_mm=5, stop_mm=50, lat_span=10,
                       save_raw=False, water=''):
    """Depth x lateral (y) map at 2x Nyquist (75 steps = 0.387 mm), ~117 x 53 = 6,200 points (~3.5 h FastMotor).
    Start: hydrophone CENTRED at current_mm from the face. It moves to start_mm, then:
      once: y -> -lat_span;  each row: sweep y to +lat_span, back to -lat_span, save, step one STEP away from face.
    amp_map is A480 (V) [depth, lateral, shot]; depths are TRUE distance from the face (mm).
    save_raw=True keeps every waveform (~1 GB) - off by default."""
    if start_mm < MIN_MM: raise ValueError(f'start_mm closer than MIN_MM = {MIN_MM} mm')
    folder = os.path.join(tx, f'{vpp:g}Vpp_2Dmap_fine'); os.makedirs(folder, exist_ok=True)
    if save_raw: os.makedirs(os.path.join(folder, 'raw'), exist_ok=True)
    S = STEP_2D; dx = S / STEPS_PER_MM
    n_lat = int(round(lat_span / dx)); n_rows = int(round((stop_mm - start_mm) / dx)) + 1
    depths = start_mm + np.arange(n_rows) * dx
    laterals = np.arange(-n_lat, n_lat + 1) * dx
    amp_map = np.zeros((n_rows, len(laterals), n)); ptp_map = np.zeros_like(amp_map)
    np.save(os.path.join(folder, f'{tx}_depths.npy'), depths)              # saved up front this time
    np.save(os.path.join(folder, f'{tx}_laterals.npy'), laterals)
    save_params(folder, scan='2D map depth x y', tx=tx, vpp=vpp, shots_per_point=n, step_steps=S, step_mm=dx,
                step_over_lambda=dx / LAM_MM, x_nyquist=NYQ_MM / dx, start_mm=start_mm, stop_mm=float(depths[-1]),
                lateral_span_mm=float(laterals[-1]), rows=n_rows, cols=len(laterals), points=amp_map[..., 0].size,
                water=water)
    print(f'2D map: {n_rows} x {len(laterals)} = {n_rows * len(laterals)} points, step {dx:.3f} mm '
          f'(lambda/{LAM_MM / dx:.0f}, {NYQ_MM / dx:.1f}x Nyquist)')
    t_trig = -float(scope.query('WFMO:XZE?'))

    motor.move(DEPTH_SIGN * int(round((start_mm - current_mm) * STEPS_PER_MM)), 0, 0)   # to the first row
    motor.move(0, -n_lat * S, 0)                                                         # centre -> left edge
    t0 = time.time()
    for i in range(n_rows):
        if i: motor.move(DEPTH_SIGN * S, 0, 0)                                           # one step away from face
        for j in range(len(laterals)):
            if j: motor.move(0, S, 0)                                                    # one step right
            for k, (v, t) in enumerate(fire_and_read(n)):
                amp_map[i, j, k] = a480_of(v, t, t_trig); ptp_map[i, j, k] = np.ptp(v)
                if save_raw:
                    np.save(os.path.join(folder, 'raw', f'{tx}_d{i:03d}_l{j:02d}_s{k}.npy'),
                            np.vstack([t, v]).astype(np.float32))
        motor.move(0, -2 * n_lat * S, 0)                                                 # right edge -> left edge
        np.save(os.path.join(folder, f'{tx}_amp_map.npy'), amp_map)
        np.save(os.path.join(folder, f'{tx}_ptp_map.npy'), ptp_map)
        eta = (time.time() - t0) / (i + 1) * (n_rows - i - 1) / 60
        print(f'row {i + 1}/{n_rows}: {depths[i]:.2f} mm, peak {amp_map[i].mean(axis=1).max() * 1e3:.1f} mV, ~{eta:.0f} min left')
    motor.move(0, n_lat * S, 0)                                                          # back to the axis
    print('2D map saved in', folder)




def record_axial_line(motor, vpp, current_mm, tx='T6', n=2, start_mm=1, stop_mm=60, save_raw=True,
                      water='', recentre_from=None, min_mm=0.5):
    """Axial line only, at 8x Nyquist (19 steps = 0.098 mm), start_mm -> stop_mm (stage left at stop_mm).
    recentre_from: folder holding y_line.npz / z_line.npz measured from the SAME centre ->
    first moves y and z to the (smoothed) PEAKS of those profiles, so the line runs through the beam maximum.
    Files in <tx>/<vpp>Vpp_axial_<start>-<stop>mm: axial_line.npz, params.json (+ raw/)."""
    if start_mm < min_mm: raise ValueError(f'start_mm closer than {min_mm} mm')
    folder = os.path.join(tx, f'{vpp:g}Vpp_axial_{start_mm:g}-{stop_mm:g}mm'); os.makedirs(folder, exist_ok=True)
    if save_raw: os.makedirs(os.path.join(folder, 'raw'), exist_ok=True)

    shift = {}
    if recentre_from:                                                    # move to the lateral-profile peaks
        for axis, name in ((1, 'y_line'), (2, 'z_line')):
            d = np.load(os.path.join(recentre_from, f'{name}.npz'))
            p = np.convolve(d['amp'].mean(axis=1), np.ones(11) / 11, 'same')   # ~1 mm smoothing
            shift[name[0]] = float(d['pos_mm'][int(np.argmax(p[5:-5])) + 5])
            pre = int(round(1.0 * STEPS_PER_MM)); st = int(round(shift[name[0]] * STEPS_PER_MM))
            mv = [0, 0, 0]; mv[axis] = st - pre; motor.move(*mv)            # anti-backlash: overshoot, then
            mv = [0, 0, 0]; mv[axis] = pre; motor.move(*mv)                 # approach from the scan direction
        print(f'moved to lateral peaks: y {shift["y"]:+.2f} mm, z {shift["z"]:+.2f} mm')

    S = STEP_1D; dx = S / STEPS_PER_MM; m_ax = int(round((stop_mm - start_mm) / dx))
    save_params(folder, scan='axial line', tx=tx, vpp=vpp, shots_per_point=n, step_steps=S, step_mm=dx,
                step_over_lambda=dx / LAM_MM, x_nyquist=NYQ_MM / dx, axial_start_mm=start_mm, axial_stop_mm=stop_mm,
                lateral_offset_mm=shift, points=m_ax + 1, water=water)
    print(f'axial line {start_mm} -> {stop_mm} mm: step {dx:.3f} mm, {m_ax + 1} points')
    t_trig = -float(scope.query('WFMO:XZE?'))
    motor.move(DEPTH_SIGN * int(round((start_mm - current_mm) * STEPS_PER_MM)), 0, 0)   # to the start, near the face
    offs = np.arange(0, m_ax + 1) * S
    _line(motor, 0, offs, DEPTH_SIGN, n, t_trig, folder, 'axial_line', start_mm + offs / STEPS_PER_MM, save_raw)
    print(f'axial line saved in {folder}  (stage now at ~{stop_mm} mm)')



# ---------------------------- Dec 1 --------------------------------------
def record_2D_map_fine_z(motor, vpp, current_mm, tx='T6', n=2, start_mm=5, stop_mm=50, lat_span=10,
                         save_raw=False, water=''):
    """Same as record_2D_map_fine, but the lateral axis is z (vertical) instead of y.
    Start: hydrophone CENTRED at current_mm. Folder <tx>/<vpp>Vpp_2Dmap_fine_z, amp_map is A480 (V) [depth, z, shot].
    Returns the depth of the last row (the stage is left there, back on axis)."""
    if start_mm < MIN_MM: raise ValueError(f'start_mm closer than MIN_MM = {MIN_MM} mm')
    folder = os.path.join(tx, f'{vpp:g}Vpp_2Dmap_fine_z'); os.makedirs(folder, exist_ok=True)
    if save_raw: os.makedirs(os.path.join(folder, 'raw'), exist_ok=True)
    S = STEP_2D; dx = S / STEPS_PER_MM
    n_lat = int(round(lat_span / dx)); n_rows = int(round((stop_mm - start_mm) / dx)) + 1
    depths = start_mm + np.arange(n_rows) * dx
    laterals = np.arange(-n_lat, n_lat + 1) * dx
    amp_map = np.zeros((n_rows, len(laterals), n)); ptp_map = np.zeros_like(amp_map)
    np.save(os.path.join(folder, f'{tx}_depths.npy'), depths)
    np.save(os.path.join(folder, f'{tx}_laterals.npy'), laterals)
    save_params(folder, scan='2D map depth x z (vertical)', tx=tx, vpp=vpp, shots_per_point=n, step_steps=S,
                step_mm=dx, step_over_lambda=dx / LAM_MM, x_nyquist=NYQ_MM / dx, start_mm=start_mm,
                stop_mm=float(depths[-1]), lateral_span_mm=float(laterals[-1]), rows=n_rows, cols=len(laterals),
                points=amp_map[..., 0].size, water=water)
    print(f'2D map (depth x z): {n_rows} x {len(laterals)} = {n_rows * len(laterals)} points, step {dx:.3f} mm')
    t_trig = -float(scope.query('WFMO:XZE?'))

    motor.move(DEPTH_SIGN * int(round((start_mm - current_mm) * STEPS_PER_MM)), 0, 0)   # to the first row
    motor.move(0, 0, -n_lat * S)                                                         # centre -> bottom edge
    t0 = time.time()
    for i in range(n_rows):
        if i: motor.move(DEPTH_SIGN * S, 0, 0)                                           # one step away from face
        for j in range(len(laterals)):
            if j: motor.move(0, 0, S)                                                    # one step up in z
            for k, (v, t) in enumerate(fire_and_read(n)):
                amp_map[i, j, k] = a480_of(v, t, t_trig); ptp_map[i, j, k] = np.ptp(v)
                if save_raw:
                    np.save(os.path.join(folder, 'raw', f'{tx}_d{i:03d}_z{j:02d}_s{k}.npy'),
                            np.vstack([t, v]).astype(np.float32))
        motor.move(0, 0, -2 * n_lat * S)                                                 # top edge -> bottom edge
        np.save(os.path.join(folder, f'{tx}_amp_map.npy'), amp_map)
        np.save(os.path.join(folder, f'{tx}_ptp_map.npy'), ptp_map)
        eta = (time.time() - t0) / (i + 1) * (n_rows - i - 1) / 60
        print(f'row {i + 1}/{n_rows}: {depths[i]:.2f} mm, peak {amp_map[i].mean(axis=1).max() * 1e3:.1f} mV, ~{eta:.0f} min left')
    motor.move(0, 0, n_lat * S)                                                          # back to the axis
    print('2D map (z) saved in', folder)
    return float(depths[-1])


# ------------------------------------------------ YZ cross-section (add-on, Dec 1) ------------------------------------------------
def record_yz_fine(motor, vpp, depth_mm, tx='T6', n=2, lat_span=10, save_raw=False, water=''):
    """y x z cross-section at one depth, 2x Nyquist (75 steps = 0.387 mm), 53 x 53 = 2,809 points (~80 min).
    Start: hydrophone CENTRED at depth_mm. x never moves - depth_mm is only the label.
    Raster: centre -> (-span, -span) corner; each z row sweeps y to +span and back, then steps z. Ends on centre.
    amp_map is A480 (V) [z, y, shot]."""
    folder = os.path.join(tx, f'{vpp:g}Vpp_YZ_{depth_mm:g}mm'); os.makedirs(folder, exist_ok=True)
    if save_raw: os.makedirs(os.path.join(folder, 'raw'), exist_ok=True)
    S = STEP_2D; dx = S / STEPS_PER_MM
    n_lat = int(round(lat_span / dx)); lat = np.arange(-n_lat, n_lat + 1) * dx
    amp_map = np.zeros((len(lat), len(lat), n)); ptp_map = np.zeros_like(amp_map)
    np.save(os.path.join(folder, f'{tx}_laterals.npy'), lat)
    save_params(folder, scan='YZ cross-section', tx=tx, vpp=vpp, depth_mm=depth_mm, shots_per_point=n, step_steps=S,
                step_mm=dx, step_over_lambda=dx / LAM_MM, x_nyquist=NYQ_MM / dx, lateral_span_mm=float(lat[-1]),
                rows=len(lat), cols=len(lat), points=len(lat) ** 2, water=water)
    print(f'YZ map at {depth_mm:g} mm: {len(lat)} x {len(lat)} = {len(lat) ** 2} points, step {dx:.3f} mm')
    t_trig = -float(scope.query('WFMO:XZE?'))

    motor.move(0, -n_lat * S, -n_lat * S)                                                # centre -> corner
    t0 = time.time()
    for i in range(len(lat)):                                                            # z rows
        if i: motor.move(0, 0, S)
        for j in range(len(lat)):                                                        # y across
            if j: motor.move(0, S, 0)
            for k, (v, t) in enumerate(fire_and_read(n)):
                amp_map[i, j, k] = a480_of(v, t, t_trig); ptp_map[i, j, k] = np.ptp(v)
                if save_raw:
                    np.save(os.path.join(folder, 'raw', f'{tx}_z{i:02d}_y{j:02d}_s{k}.npy'),
                            np.vstack([t, v]).astype(np.float32))
        motor.move(0, -2 * n_lat * S, 0)                                                 # y back to the left edge
        np.save(os.path.join(folder, f'{tx}_amp_map.npy'), amp_map)
        np.save(os.path.join(folder, f'{tx}_ptp_map.npy'), ptp_map)
        eta = (time.time() - t0) / (i + 1) * (len(lat) - i - 1) / 60
        print(f'row {i + 1}/{len(lat)}: z {lat[i]:+.2f} mm, peak {amp_map[i].mean(axis=1).max() * 1e3:.1f} mV, ~{eta:.0f} min left')
    motor.move(0, n_lat * S, -n_lat * S)                                                 # back to centre
    print('YZ map saved in', folder)

def _z_small_steps(motor, steps, S=STEP_2D):
    """Move z by `steps` in chunks of S (never one big jump - the z axis loses steps on long moves)."""
    sign = 1 if steps > 0 else -1
    for _ in range(abs(int(steps)) // S): motor.move(0, 0, sign * S)
    rest = abs(int(steps)) % S
    if rest: motor.move(0, 0, sign * rest)


def record_2D_map_fine_z_serp(motor, vpp, current_mm, tx='T6', n=2, start_mm=9.5, stop_mm=50, lat_span=12,
                              water='', focus_mm=None):
    """Vertical (depth x z) map, SERPENTINE: even rows sweep z up, odd rows sweep z down, so z only moves one
    small step at a time. Start CENTRED at current_mm. Same folder/files as record_2D_map_fine_z (overwrites).
    focus_mm: at the end, go back there and re-centre z to measure leftover drift. Returns the stage depth."""
    if start_mm < MIN_MM: raise ValueError(f'start_mm closer than MIN_MM = {MIN_MM} mm')
    folder = os.path.join(tx, f'{vpp:g}Vpp_2Dmap_fine_z'); os.makedirs(folder, exist_ok=True)
    S = STEP_2D; dx = S / STEPS_PER_MM
    n_lat = int(round(lat_span / dx)); n_rows = int(round((stop_mm - start_mm) / dx)) + 1
    depths = start_mm + np.arange(n_rows) * dx; laterals = np.arange(-n_lat, n_lat + 1) * dx
    amp_map = np.zeros((n_rows, len(laterals), n)); ptp_map = np.zeros_like(amp_map)
    np.save(os.path.join(folder, f'{tx}_depths.npy'), depths); np.save(os.path.join(folder, f'{tx}_laterals.npy'), laterals)
    save_params(folder, scan='2D map depth x z (vertical), serpentine', tx=tx, vpp=vpp, shots_per_point=n, step_steps=S,
                step_mm=dx, step_over_lambda=dx / LAM_MM, x_nyquist=NYQ_MM / dx, start_mm=start_mm,
                stop_mm=float(depths[-1]), lateral_span_mm=float(laterals[-1]), rows=n_rows, cols=len(laterals),
                points=amp_map[..., 0].size, water=water)
    print(f'2D map (depth x z, serpentine): {n_rows} x {len(laterals)} points, step {dx:.3f} mm')
    t_trig = -float(scope.query('WFMO:XZE?'))
    motor.move(DEPTH_SIGN * int(round((start_mm - current_mm) * STEPS_PER_MM)), 0, 0)   # to the first row
    _z_small_steps(motor, -n_lat * S)                                                     # axis -> bottom edge
    t0 = time.time()
    for i in range(n_rows):
        if i: motor.move(DEPTH_SIGN * S, 0, 0)                                           # one row away from the face
        up = (i % 2 == 0)
        cols = range(len(laterals)) if up else range(len(laterals) - 1, -1, -1)
        for c, j in enumerate(cols):
            if c: motor.move(0, 0, S if up else -S)                                      # one small z step
            for k, (v, t) in enumerate(fire_and_read(n)):
                amp_map[i, j, k] = a480_of(v, t, t_trig); ptp_map[i, j, k] = np.ptp(v)
        np.save(os.path.join(folder, f'{tx}_amp_map.npy'), amp_map); np.save(os.path.join(folder, f'{tx}_ptp_map.npy'), ptp_map)
        eta = (time.time() - t0) / (i + 1) * (n_rows - i - 1) / 60
        print(f'row {i + 1}/{n_rows}: {depths[i]:.2f} mm, peak {amp_map[i].mean(axis=1).max() * 1e3:.1f} mV, ~{eta:.0f} min left')
    end_j = len(laterals) - 1 if (n_rows - 1) % 2 == 0 else 0                           # top or bottom edge
    _z_small_steps(motor, (n_lat - end_j) * S)                                            # back to the axis
    here = float(depths[-1]); print('2D map (z, serpentine) saved in', folder)
    if focus_mm is not None:                                                              # drift check
        motor.move(DEPTH_SIGN * int(round((focus_mm - here) * STEPS_PER_MM)), 0, 0); here = focus_mm
        dz = centre_line(motor, 2, span=8)
        print(f'DRIFT CHECK: beam centre is {dz:+.2f} mm from where z thinks the axis is '
              f'({"fine" if abs(dz) < 0.5 else "still drifting"})')
    return here


def register_depth(motor, span_mm=14.0, step_mm=0.25, n=2, ref_folder=os.path.join('T6', '3Vpp_2Dmap_fine'),
                   win=(11, 21)):
    """Re-establish the RECORDED depth scale when the stage position is unknown.
    Start: CENTRED on the beam, placed by eye ~28-30 mm from the face. Moves span_mm toward the face in one move,
    then steps back AWAY (same direction as the map rows, so backlash matches) through the near-field dip, and
    matches that dip to the dip in the saved y map. Stage ends where it started. Returns its recorded depth."""
    a = np.load(os.path.join(ref_folder, 'T6_amp_map.npy')).mean(axis=2)            # reference: y map on-axis dip
    d = np.load(os.path.join(ref_folder, 'T6_depths.npy'))
    done = a.any(axis=1); a, d = a[done], d[done]
    j0 = int(np.argmax(a[len(d) // 3:].mean(axis=0)))
    axp = np.convolve(a[:, max(j0 - 1, 0):j0 + 2].mean(axis=1), np.ones(3) / 3, 'same')
    m = (d >= win[0]) & (d <= win[1]); ref = float(d[m][np.argmin(axp[m])])
    print(f'reference dip in the y map: recorded {ref:.2f} mm')

    t_trig = -float(scope.query('WFMO:XZE?'))
    s = int(round(step_mm * STEPS_PER_MM)); k = int(round(span_mm / step_mm))
    motor.move(-DEPTH_SIGN * k * s, 0, 0)                                              # toward the face, once
    amps = []
    for i in range(k + 1):
        if i: motor.move(DEPTH_SIGN * s, 0, 0)                                          # step back away
        amps.append(np.mean([a480_of(v, t, t_trig) for v, t in fire_and_read(n)]))
        print(f'  {-span_mm + i * s / STEPS_PER_MM:+6.2f} mm: {amps[-1] * 1e3:6.1f} mV')
    sm = np.convolve(amps, np.ones(3) / 3, 'same'); i_min = int(np.argmin(sm[1:-1])) + 1
    here = ref + (k - i_min) * s / STEPS_PER_MM
    print(f'DIP at {-span_mm + i_min * s / STEPS_PER_MM:+.2f} mm from the start = recorded {ref:.2f} mm '
          f'-> stage is at recorded {here:.2f} mm'
          + ('   <-- dip at the edge of the scan: place further out and run again' if i_min in (1, k - 1) else ''))
    return here


if __name__ == '__main__':
    #motor = Motor(com_port=MOTOR_PORT, baudrate=9600, step_size=1, speed=1)
    # for the power sweep:
    # find center first 
    #find_center(motor, ser, iterations=1)
    #for vpp in np.arange(1, 5.01, 0.5):                       # added - step through the levels
    #    if input(f'\nset generator to {vpp:g} Vpp, then Enter (q = stop): ').strip().lower() == 'q':
    #        break
    #    record(vpp, n=20, tx='T4_2')
    #record_2D_map(5, 3, 'T4_map_2')
    #record_cross_section(5, 3, 'T4_crosssection')

    # ---------------------------------------- Nov 28 workflow ----------------------------------------
    fm = FastMotor(MOTOR_PORT)                              # use INSTEAD of Motor (same COM port - don't use both)
    # place hydrophone by eye ~35 mm, roughly on axis (burst ~23.5 us after trigger)
    #check_alignment(fm, current_mm=35, near_mm=12, span=12)         # must say ALIGNED; leaves you centred at 12 mm
    #focus = find_focus(fm, current_mm=12)                   # 12 -> 30 mm, parks on the axial peak
    #find_center_fast(fm, span=12)                           # re-centre at the focus
    #print('motor position (steps x, y, z):', fm.location(), '| focus depth:', focus, 'mm')
    #focus =17.5
    #record_1D_lines(fm, 3, current_mm=focus, lat_depth_mm=focus, ax_start_mm=5, tx='T6', water='20.97 C, 1.75 mg/L O2')
    #record_2D_map_fine(fm, 3, current_mm=60, start_mm=2, stop_mm=50, lat_span=12, tx='T6', water='20.97 C, 1.75 mg/L O2')
    #record_2D_map_fine(fm, 3, current_mm=60, tx='T6', water='21.5 C, 2.6 mg/L') # ~3.5 h
    #fm.close()
    #record_axial_line(fm, 3, current_mm=60, start_mm=1, tx='T6', recentre_from=os.path.join('T6', '3Vpp_1Dlines'), water='20.97 C, 1.75 mg/L O2')

    #here, focus = 50.0, 22.9
    #W = '21.91 C, 2.27 mg/L O2'
    #fm.move(DEPTH_SIGN * int(round((focus - here) * STEPS_PER_MM)), 0, 0)
    #find_center_fast(fm, span=12)
    #here = record_2D_map_fine_z(fm, 3, current_mm=focus, start_mm=9.5, stop_mm=50, lat_span=12,
    #                                tx='T6', water=W)
    #fm.move(DEPTH_SIGN * int(round((focus - here) * STEPS_PER_MM)), 0, 0)
    #find_center_fast(fm, span=12)
    #record_yz_fine(fm, 3, depth_mm=focus, tx='T6', lat_span=10, water=W)
    #try:
    #    W = '21.91 C, 2.27 mg/L O2'
    #    here = 17.62                                                          # where the z map stopped (recorded depth)
    #    fm.move(DEPTH_SIGN * int(round((22.9 - here) * STEPS_PER_MM)), 0, 0)   # +5.3 mm, AWAY from the face
    #    centre_line(fm, 2, span=15)                                           # z first - it stopped mid-sweep (up to 12 mm off)
    #    find_center_fast(fm, span=12)                                         # then y, z, y at ~the focus
    #    fm.move(DEPTH_SIGN * int(round((18 - 22.9) * STEPS_PER_MM)), 0, 0)     # back to 18 mm to start the search
    #    focus = find_focus(fm, current_mm=18, stop_mm=30)                     # 18 -> 30 mm, parks on the axial max
    #    find_center_fast(fm, span=12)                                         # re-centre exactly at the focus
    #    print('focus (recorded depth):', focus, 'mm')
    #    record_yz_fine(fm, 3, depth_mm=round(focus, 1), tx='T6', lat_span=10, water=W)
    #finally:
    #    fm.close()
    #try:
    #   W = '21.91 C, 2.87 mg/L O2'                   # <- update if you re-measured
    #    here = 25.0                                    # YZ scan ended centred here (recorded depth)
    #   find_center_fast(fm, span=12)                  # quick re-check at the focus (~3 min)
    #    here = record_2D_map_fine_z(fm, 3, current_mm=here, start_mm=9.5, stop_mm=50, lat_span=12,
    #                                tx='T6', water=W)  # ~3.3 h
    #    print('ended at', here, 'mm')
    #finally:
    #    fm.close()


    # run this first thing tomorrow
    try:
        W = '21.68 C, 2.26 mg/L O2'                                     # <- today's water
        here = 8.3                                                      # at the hard stop = recorded 8.3 (same as the y map)
        fm.move(DEPTH_SIGN * int(round((25.0 - here) * STEPS_PER_MM)), 0, 0)   # away from the face to ~the focus
        centre_line(fm, 2, span=25, step_mm=2.0)                        # z may be anywhere: wide, coarse
        find_center_fast(fm, span=12)                                   # y, z, y
        fm.move(DEPTH_SIGN * int(round((18 - 25.0) * STEPS_PER_MM)), 0, 0)     # back to 18 to start the search
        focus = find_focus(fm, current_mm=18, stop_mm=32)               # 18 -> 32, parks on the max
        find_center_fast(fm, span=12)                                   # re-centre at the focus
        print('focus (recorded):', focus, 'mm')
        here = record_2D_map_fine_z_serp(fm, 3, current_mm=focus, start_mm=10, stop_mm=50, lat_span=12,
                                         tx='T6', water=W, focus_mm=focus)
        print('ended at', here, 'mm')
    finally:
        fm.close()


#1.77 20.93

#2.27 21.91

    