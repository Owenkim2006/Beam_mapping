r"""
find_array_focus.py - Matt-style focus finder for the six_B array, with a check against the big sidelobe.
Put the needle near where you think the focus is, run it; it leaves the needle PARKED on the focus.

1. GRID: a coarse y-z grid at the start depth (+/-6 mm, 0.75 mm). Keep the 2 strongest separate spots
   (at least 2.5 mm apart) - one is the focus, the other is usually the ~98 % sidelobe ~4 mm away.
2. MATT'S SEARCH from each spot: line in x (depth), then y, then z, each time jumping to the line's MAXIMUM;
   4 passes, the window halving each pass:      x  +/-10, 5, 2.5, 1.25 mm      y, z  +/-3, 1.5, 0.75, 0.4 mm
   (21 points per line, 1 burst per point in passes 1-2, 2 in passes 3-4).
3. Whichever spot ends STRONGER is the focus - park there.
SAFETY: never more than MAX_BACK_MM closer to the array than the start. Every move arrives from the same side.
Run:  python find_array_focus.py    (~10 min)        Saves ARRAY_sixB/focus.json
"""
import os, json, datetime, time
import numpy as np
import array_scan as A

GUESS_MM_FROM_FACE = 33.0     # where you start, mm from the centre element face (label only)
MAX_BACK_MM        = 8.0      # never closer to the array than (start - this)
X_SPANS  = [10, 5, 2.5, 1.25] # mm, depth window each pass
YZ_SPANS = [3, 1.5, 0.75, 0.4]
MM = A.STEPS_PER_MM
pos = [0, 0, 0]               # stage position (steps) relative to the start


def goto(fm, axis, target):
    """one axis to target (steps), arriving moving + (1 mm overshoot, skipped if it would pass the safety limit)."""
    target = int(target); pre = int(MM)
    if axis == 0 and target - pre < -MAX_BACK_MM * MM: pre = 0
    if target - pre - pos[axis]: A.mv(fm, axis, target - pre - pos[axis])
    if pre: A.mv(fm, axis, pre)
    pos[axis] = target


def read(n):
    time.sleep(0.15); t = A.t_trigger()
    return float(np.mean([A.a480_of(*A.capture_one(), t) for _ in range(n)]))


def line(fm, axis, span, n):
    """Matt's line: 21 points across +/-span through the current point, then jump to the maximum."""
    pts = pos[axis] + np.round(np.linspace(-span, span, 21) * MM).astype(int)
    if axis == 0: pts = pts[pts >= -MAX_BACK_MM * MM]
    goto(fm, axis, pts[0]); a = []
    for p in pts:
        if p != pos[axis]: A.mv(fm, axis, p - pos[axis]); pos[axis] = p
        a.append(read(n))
    goto(fm, axis, pts[int(np.argmax(a))])
    return max(a)


def matt(fm, label):
    for k in range(4):
        n = 1 if k < 2 else 2
        for axis, span in ((0, X_SPANS[k]), (1, YZ_SPANS[k]), (2, YZ_SPANS[k])): peak = line(fm, axis, span, n)
        print(f'  {label} pass {k + 1}: x {pos[0] / MM:+.2f}  y {pos[1] / MM:+.2f}  z {pos[2] / MM:+.2f} mm, {peak * 1e3:.1f} mV')
    return read(8), list(pos)


if __name__ == '__main__':
    fm = A.FastMotor(A.MOTOR_PORT); t0 = time.time()
    try:
        # 1. grid
        offs = np.round(np.arange(-8, 9) * 0.75 * MM).astype(int); g = np.zeros((17, 17))
        for i, dz in enumerate(offs):
            goto(fm, 2, dz); goto(fm, 1, offs[0])
            for j, dy in enumerate(offs):
                if j: A.mv(fm, 1, dy - pos[1]); pos[1] = dy
                g[i, j] = read(1)
        order = np.argsort(g, axis=None)[::-1]; spots = []
        for idx in order:
            i, j = np.unravel_index(idx, g.shape)
            if all(np.hypot(offs[i] - s[0], offs[j] - s[1]) > 2.5 * MM for s in spots): spots.append((offs[i], offs[j]))
            if len(spots) == 2: break
        print('grid spots: ' + ', '.join(f'y {y / MM:+.2f} z {z / MM:+.2f} mm ({g[list(offs).index(z), list(offs).index(y)] * 1e3:.1f} mV)'
                                         for z, y in spots))
        # 2. Matt's search from each spot
        results = []
        for n_, (z, y) in enumerate(spots):
            goto(fm, 0, 0); goto(fm, 2, z); goto(fm, 1, y)
            results.append(matt(fm, f'spot {n_ + 1}'))
            print(f'spot {n_ + 1} ends at {results[-1][0] * 1e3:.1f} mV')
        # 3. park on the stronger one
        amp, best = max(results, key=lambda r: r[0])
        for axis in (2, 1, 0): goto(fm, axis, best[axis])
        amp = read(8); x, y, z = (p / MM for p in best)
        json.dump(dict(date=datetime.datetime.now().isoformat(timespec='seconds'), hv_V=A.HV,
                       focus_x_y_z_from_start_mm=[round(x, 3), round(y, 3), round(z, 3)],
                       focus_mm_from_centre_face=round(GUESS_MM_FROM_FACE + x, 2), focus_mV=round(amp * 1e3, 2),
                       other_spot_mV=round(min(r[0] for r in results) * 1e3, 2), water=A.WATER),
                  open(os.path.join(A.TX, 'focus.json'), 'w'), indent=2)
        print(f'\nFOCUS: x {x:+.2f}, y {y:+.2f}, z {z:+.2f} mm from the start (~{GUESS_MM_FROM_FACE + x:.1f} mm from the face)'
              f'\n       {amp * 1e3:.1f} mV = {amp * 1e3 / A.SENS:.3f} MPa at HV {A.HV} V   ({(time.time() - t0) / 60:.1f} min)'
              f'\nneedle is PARKED on the focus.')
    finally:
        fm.close(); A.scope_free_run()