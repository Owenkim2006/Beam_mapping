r"""
find_array_focus.py - fast focus finder for the six_B array (Matt's x -> y -> z iterations, shrinking each time).
Put the needle where you THINK the focus is (centred by eye), then run. It leaves the needle PARKED on the focus.

Each iteration: a line in x (depth), then y, then z, through the current best point; the best point moves to the
peak of each line before the next. The window and step halve every iteration:
      iteration     x window / step         y, z window / step      bursts per point
          1         +/-8 mm   / 1.33 mm     +/-6 mm   / 0.75 mm             1
          2         +/-4      / 0.67        +/-3      / 0.375               1
          3         +/-2      / 0.33        +/-1.5    / 0.19                2
          4         +/-1      / 0.17        +/-0.75   / 0.09                2
  peak of each line: iterations 1-2 in y/z use the centroid of everything above 30 % of the max (a line that passes
  above/below the focus cuts the ~50 % sidelobe ring symmetrically, so this still lands on the centre - picking
  the single highest point would lock onto a sidelobe); otherwise a parabola through the top 3 points.
  Stops early once a whole iteration moves the point by < 0.1 mm.  ~ 4-5 min.
SAFETY: it never goes more than MAX_BACK_MM closer to the array than where you start it.
Every point is approached from the same direction (1 mm overshoot), so backlash doesn't shift the lines.
Uses array_scan.py for the scope / motor / COM8 settings.
Run (PowerShell):  python find_array_focus.py
Saves ARRAY_sixB/focus.json and focus_search.png (bare: the last x, y, z lines).
"""
import os, json, datetime, time
import numpy as np
import matplotlib.pyplot as plt
import array_scan as A

GUESS_MM_FROM_FACE = 32.0     # where you put the needle, mm from the centre element face (label only)
MAX_BACK_MM        = 8.0      # never closer to the array than (start - this). At ~32 mm from the face, 8 is safe.
ITERATIONS         = 4
X_SPAN, YZ_SPAN    = 8.0, 6.0 # first-iteration half-windows (mm); halve every iteration
SETTLE_SEARCH      = 0.15     # s after each move (test 7: even 0 s read the same as 0.6 s)

MM = A.STEPS_PER_MM
pos = [0, 0, 0]               # where the stage is, in steps, relative to the start


def goto(fm, axis, target_steps):
    """move one axis to target, always arriving from the - side (1 mm overshoot) so backlash is the same."""
    d = target_steps - pos[axis]; pre = int(round(1.0 * MM))
    if axis == 0 and target_steps - pre < -MAX_BACK_MM * MM:           # no overshoot past the safety limit
        pre = 0
    if d - pre: A.mv(fm, axis, d - pre)
    if pre: A.mv(fm, axis, pre)
    pos[axis] = target_steps


def amp_here(n):
    time.sleep(SETTLE_SEARCH)
    t_trig = A.t_trigger()
    out = []
    for _ in range(n):
        for attempt in range(8):
            try: out.append(A.a480_of(*A.capture_one(), t_trig)); break
            except Exception as e:
                print(f'  {type(e).__name__}: {e} - retrying'); time.sleep(5)
                try: A.connect_scope()
                except Exception: pass
        else: raise RuntimeError('scope not responding')
    return float(np.mean(out))


def line(fm, axis, centre, span, step, n, coarse):
    """sweep one axis through centre (steps), return (positions steps, amplitudes V, new centre steps)."""
    s = max(int(round(step * MM)), 1); m = int(round(span / step))
    pts = centre + np.arange(-m, m + 1) * s
    if axis == 0: pts = pts[pts >= -MAX_BACK_MM * MM]                     # safety: never past start - MAX_BACK
    a = []
    goto(fm, axis, int(pts[0]))
    for p in pts:
        if p != pos[axis]: A.mv(fm, axis, int(p - pos[axis])); pos[axis] = int(p)
        a.append(amp_here(n))
    a = np.array(a); i = int(a.argmax())
    if axis != 0 and coarse:
        # wide lateral lines: centroid of EVERYTHING above 30 % of the max. If the line passes above/below the focus
        # it cuts the ~50 % sidelobe ring twice, symmetrically, so its centroid still lands on the beam centre
        # (taking the single highest point would lock onto a sidelobe).
        w = np.clip(a - 0.3 * a.max(), 0, None)
        new = np.sum(pts * w) / np.sum(w)
    elif 0 < i < len(a) - 1:                                            # parabola through the top 3 points
        y0, y1, y2 = a[i - 1:i + 2]; den = y0 - 2 * y1 + y2
        new = pts[i] + (0.5 * (y0 - y2) / den * s if den < 0 else 0)
    else: new = pts[i]
    edge = i in (0, len(a) - 1)
    return pts, a, int(round(new)), edge


if __name__ == '__main__':
    os.makedirs(A.TX, exist_ok=True)
    fm = A.FastMotor(A.MOTOR_PORT)
    last = {}
    t0 = time.time()
    try:
        best = [0, 0, 0]
        for it in range(ITERATIONS):
            k = 2 ** it; n = 1 if it < 2 else 2
            prev = list(best)
            for axis, span in ((0, X_SPAN / k), (1, YZ_SPAN / k), (2, YZ_SPAN / k)):
                step = span / (6 if axis == 0 else 8)
                pts, a, best[axis], edge = line(fm, axis, best[axis], span, step, n, it < 2)
                goto(fm, axis, best[axis])
                last['xyz'[axis]] = (pts / MM, a)
                print(f'  it {it + 1} {"xyz"[axis]} +/-{span:.2f} mm: peak {a.max() * 1e3:6.1f} mV at '
                      f'{best[axis] / MM:+6.2f} mm' + ('   <-- at the window edge' if edge else ''))
            moved = np.abs(np.array(best) - np.array(prev)).max() / MM
            print(f'iteration {it + 1}: x {best[0] / MM:+.2f}  y {best[1] / MM:+.2f}  z {best[2] / MM:+.2f} mm '
                  f'from the start (moved {moved:.2f} mm)')
            if it >= 1 and moved < 0.1:
                print('  converged'); break

        amp = amp_here(8)
        res = dict(date=datetime.datetime.now().isoformat(timespec='seconds'), hv_V=A.HV, apod=A.APOD,
                   start_guess_mm_from_centre_face=GUESS_MM_FROM_FACE,
                   focus_x_from_start_mm=round(best[0] / MM, 3), focus_y_from_start_mm=round(best[1] / MM, 3),
                   focus_z_from_start_mm=round(best[2] / MM, 3),
                   focus_mm_from_centre_face=round(GUESS_MM_FROM_FACE + best[0] / MM, 3),
                   focus_mV=round(amp * 1e3, 2), focus_MPa=round(amp * 1e3 / A.SENS, 4), water=A.WATER)
        with open(os.path.join(A.TX, 'focus.json'), 'w') as f: json.dump(res, f, indent=2)

        print(f'\nFOCUS: x {best[0] / MM:+.2f}, y {best[1] / MM:+.2f}, z {best[2] / MM:+.2f} mm from where you started '
              f'(~{GUESS_MM_FROM_FACE + best[0] / MM:.1f} mm from the centre face)')
        print(f'       {amp * 1e3:.1f} mV = {amp * 1e3 / A.SENS:.3f} MPa at HV {A.HV} V   ({(time.time() - t0) / 60:.1f} min)')
        print('needle is PARKED on the focus. saved', os.path.join(A.TX, 'focus.json'))

        fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
        for q, name in zip(ax, 'xyz'):
            p, a = last[name]
            q.plot(p, a * 1e3 / A.SENS, color='tab:blue', lw=1.2, marker='.')
            q.set_xlabel(f'{name} (mm from the start)'); q.set_ylabel('pressure amplitude (MPa)')
            q.set_title(f'last {name} line'); q.set_ylim(bottom=0); q.grid(alpha=.3)
        plt.tight_layout(); plt.savefig(os.path.join(A.TX, 'focus_search.png'), dpi=150)
    finally:
        fm.close(); A.scope_free_run()
    plt.show()


"""
from xyz_positioner import Motor

motor = Motor(com_port='COM8', baudrate=9600, step_size=1, speed=1)
motor.move(0, 1000, 0)


from SerialArduino import SerialArduino
hifu_pulse = SerialArduino(com_port='COM7', baudrate=9600, timeout=1)
hifu_pulse.send_command(b'1')





"""