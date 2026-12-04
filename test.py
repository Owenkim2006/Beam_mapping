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
plot_2Dmap_fine.py - plots the depth x y map saved by record_2D_map_fine()
Run:  python plot_2Dmap_fine.py T6 3            (transducer folder, Vpp)   -> depths as recorded
      python plot_2Dmap_fine.py T6 3 8.5        -> true depth = recorded depth - 8.5 mm
      python plot_2Dmap_fine.py T6 3 auto       -> offset fitted to the axial line (T6/3Vpp_axial_1-60mm)
      python plot_2Dmap_fine.py T6 3 auto 17.5  -> also force the lateral profile depth (mm, after offset)
      add  z  anywhere (e.g. python plot_2Dmap_fine.py T6 3 auto z) -> the vertical map (<vpp>Vpp_2Dmap_fine_z)
Reads <tx>/<vpp>Vpp_2Dmap_fine/{<tx>_amp_map, <tx>_depths, <tx>_laterals}.npy + params.json
Saves <tx>_2Dmap_fine.png in that folder and prints focus depth, peak pressure, -6 dB length and width.
"""
"""
import sys, os, json
import numpy as np
import matplotlib.pyplot as plt

LAT  = 'z' if 'z' in sys.argv[1:] else 'y'                   # which lateral axis the map was taken along
args = [a for a in sys.argv[1:] if a != 'z']
tx   = args[0] if len(args) > 0 else 'T6'
vpp  = args[1] if len(args) > 1 else '3'
OFF  = args[2] if len(args) > 2 else '0'
LAT_MM = float(args[3]) if len(args) > 3 else None             # lateral profile depth; None = auto (focus)
SENS = 169.1                                   # hydrophone sensitivity (mV/MPa)
P_MAX = 0.8                                    # fixed colour scale (MPa) - keep the same for every map
AX_FOLDER = os.path.join(tx, f'{vpp}Vpp_axial_1-60mm')   # reference axial line for OFF = auto
CMAP = 'viridis'
COL = 'tab:blue'

folder = os.path.join(tx, f'{vpp}Vpp_2Dmap_fine' + ('_z' if LAT == 'z' else ''))
P = json.load(open(os.path.join(folder, 'params.json')))
amp = np.load(os.path.join(folder, f'{tx}_amp_map.npy'))            # [depth, lateral, shot] in V
z = np.load(os.path.join(folder, f'{tx}_depths.npy'))
y = np.load(os.path.join(folder, f'{tx}_laterals.npy'))
done = amp.reshape(len(z), -1).any(axis=1)                          # drop rows not recorded (stopped early)
amp, z = amp[done], z[done]
p = amp.mean(axis=2) * 1e3 / SENS                                    # MPa, mean of shots  [depth, lateral]


def smooth(a, k=5):
    return np.convolve(a, np.ones(k) / k, 'same')


def minus6dB(x, q):
    q = q / q.max(); i = int(q.argmax()); l = r = i
    while l > 0 and q[l] >= 0.5: l -= 1
    while r < len(q) - 1 and q[r] >= 0.5: r += 1
    xl = np.interp(0.5, [q[l], q[l + 1]], [x[l], x[l + 1]]) if q[l] < 0.5 else np.nan
    xr = np.interp(0.5, [q[r], q[r - 1]], [x[r], x[r - 1]]) if q[r] < 0.5 else np.nan
    return xl, xr


# on-axis profile = column of the overall peak, averaged with its neighbours
j0 = int(np.argmax(p[len(z) // 3:].mean(axis=0)))                  # beam axis from the far half (robust)
axis_p = p[:, max(j0 - 1, 0):j0 + 2].mean(axis=1)

# ---- depth offset ----
ref = None
if os.path.exists(os.path.join(AX_FOLDER, 'axial_line.npz')):
    d = np.load(os.path.join(AX_FOLDER, 'axial_line.npz'))
    ref = (d['pos_mm'], d['amp'].mean(axis=1) * 1e3 / SENS)
if OFF == 'auto':
    if ref is None: raise SystemExit(f'no axial line in {AX_FOLDER} - give the offset in mm instead')
    shifts = np.arange(-15, 15.01, 0.1); err = []
    for s in shifts:
        zz = z - s; m = (zz > 10) & (zz >= ref[0].min()) & (zz <= ref[0].max())
        err.append(np.mean((axis_p[m] - np.interp(zz[m], *ref)) ** 2) if m.sum() > 20 else np.inf)
    off = float(shifts[int(np.argmin(err))])
    print(f'fitted depth offset: {off:+.1f} mm (true depth = recorded - offset)')
else:
    off = float(OFF)
z = z - off

# ---- focus and -6 dB sizes ----
N = 7.5 ** 2 / P['wavelength_mm']                                    # natural focus a^2/lambda (18.2 mm)
FOCUS_WIN = (15, 30)                                                # look for the natural focus only in this range (mm)
far = (z >= FOCUS_WIN[0]) & (z <= FOCUS_WIN[1])
if not far.any(): raise SystemExit(f'no rows between {FOCUS_WIN} mm - check the depth offset')
i0 = np.where(far)[0][np.argmax(smooth(axis_p)[far])]
if LAT_MM is not None: i0 = int(np.argmin(np.abs(z - LAT_MM)))
zl, zr = minus6dB(z[z > 0.5 * N], smooth(axis_p)[z > 0.5 * N])
yl, yr = minus6dB(y, p[i0])
pk = p.max(); ipk, jpk = np.unravel_index(np.argmax(p), p.shape)

print(f'{tx}, {vpp} Vpp, depth offset {off:+.1f} mm, {len(z)} rows x {len(y)} cols')
print(f'  natural focus (max 15-30 mm): {z[i0]:.2f} mm, {axis_p[i0]:.3f} MPa ({axis_p[i0] / float(vpp):.3f} MPa/Vpp), axis at {LAT} = {y[j0]:+.2f} mm')
print(f'  axial -6 dB: {zl:.1f} to {zr:.1f} mm' + ('  (runs past scan end)' if np.isnan(zr) else f'  -> length {zr - zl:.1f} mm'))
print(f'  lateral -6 dB at focus: {yr - yl:.2f} mm ({yl:+.2f} to {yr:+.2f})')
print(f'  map maximum: {pk:.3f} MPa at {z[ipk]:.1f} mm, {LAT} {y[jpk]:+.2f} mm')

# ---- plot (bare) ----
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={'width_ratios': [2.2, 1.4, 1]})
im = ax[0].imshow(p.T, origin='lower', extent=[z[0], z[-1], y[0], y[-1]], aspect='equal', cmap=CMAP,
                  vmin=0, vmax=P_MAX, interpolation='bilinear')
plt.colorbar(im, ax=ax[0], label='pressure amplitude (MPa)', fraction=0.025)
ax[0].set_xlabel('axial distance from face (mm)'); ax[0].set_ylabel(f'{LAT} (mm)')
ax[0].set_title(f'{tx} pressure field (depth x {LAT}), {vpp} Vpp')

ax[1].plot(z, axis_p, color=COL, lw=1.2)
ax[1].set_xlim(0, max(z[-1], 50)); ax[1].set_ylim(0, P_MAX)
ax[1].set_xlabel('axial distance from face (mm)'); ax[1].set_ylabel('pressure amplitude (MPa)')
ax[1].set_title('on-axis profile'); ax[1].grid(alpha=.3)

ax[2].plot(y, p[i0], color=COL, lw=1.2)
ax[2].set_ylim(0, P_MAX); ax[2].grid(alpha=.3)
ax[2].set_xlabel(f'{LAT} (mm)'); ax[2].set_ylabel('pressure amplitude (MPa)')
ax[2].set_title(f'lateral at {z[i0]:.1f} mm')

plt.tight_layout()
out = os.path.join(folder, f'{tx}_2Dmap_fine_{LAT}.png'); plt.savefig(out, dpi=200); print('saved', out)
plt.show()
"""

"""
plot_yz.py - bare plots of the YZ cross-section saved by record_yz_fine()
Run:  python plot_yz.py T6 3 25          (transducer folder, Vpp, depth label used when recording)
Saves <tx>_YZ.png in <tx>/<vpp>Vpp_YZ_<depth>mm and prints the peak and -6 dB widths in y and z.
"""
"""
import sys, os
import numpy as np
import matplotlib.pyplot as plt

tx    = sys.argv[1] if len(sys.argv) > 1 else 'T6'
vpp   = sys.argv[2] if len(sys.argv) > 2 else '3'
depth = sys.argv[3] if len(sys.argv) > 3 else '25'
SENS  = 169.1                                  # hydrophone sensitivity (mV/MPa)
P_MAX = 0.8                                    # fixed colour/axis scale (MPa) - same as the 2D maps
CMAP, COL = 'viridis', 'tab:blue'

folder = os.path.join(tx, f'{vpp}Vpp_YZ_{depth}mm')
amp = np.load(os.path.join(folder, f'{tx}_amp_map.npy'))            # [z, y, shot] in V
lat = np.load(os.path.join(folder, f'{tx}_laterals.npy'))
p = amp.mean(axis=2) * 1e3 / SENS                                    # MPa [z, y]
iz, jy = np.unravel_index(np.argmax(p), p.shape)


def width6dB(x, q):
    q = q / q.max(); i = int(q.argmax()); l = r = i
    while l > 0 and q[l] >= 0.5: l -= 1
    while r < len(q) - 1 and q[r] >= 0.5: r += 1
    xl = np.interp(0.5, [q[l], q[l + 1]], [x[l], x[l + 1]]) if q[l] < 0.5 else np.nan
    xr = np.interp(0.5, [q[r], q[r - 1]], [x[r], x[r - 1]]) if q[r] < 0.5 else np.nan
    return xl, xr


yl, yr = width6dB(lat, p[iz]); zl, zr = width6dB(lat, p[:, jy])
print(f'{tx}, {vpp} Vpp, YZ at {depth} mm')
print(f'  peak {p.max():.3f} MPa ({p.max() / float(vpp):.3f} MPa/Vpp) at y {lat[jy]:+.2f}, z {lat[iz]:+.2f} mm')
print(f'  -6 dB width  y: {yr - yl:.2f} mm ({yl:+.2f} to {yr:+.2f})   z: {zr - zl:.2f} mm ({zl:+.2f} to {zr:+.2f})')

fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={'width_ratios': [1.3, 1, 1]})
im = ax[0].imshow(p, origin='lower', extent=[lat[0], lat[-1], lat[0], lat[-1]], aspect='equal', cmap=CMAP,
                  vmin=0, vmax=P_MAX, interpolation='bilinear')
plt.colorbar(im, ax=ax[0], label='pressure amplitude (MPa)', fraction=0.046)
ax[0].set_xlabel('y (mm)'); ax[0].set_ylabel('z (mm)'); ax[0].set_title(f'{tx} cross-section at {depth} mm, {vpp} Vpp')
for a, x, q, lab in ((ax[1], lat, p[iz], 'y'), (ax[2], lat, p[:, jy], 'z')):
    a.plot(x, q, color=COL, lw=1.2); a.set_ylim(0, P_MAX); a.grid(alpha=.3)
    a.set_xlabel(f'{lab} (mm)'); a.set_ylabel('pressure amplitude (MPa)'); a.set_title(f'{lab} profile through peak')
plt.tight_layout()
out = os.path.join(folder, f'{tx}_YZ.png'); plt.savefig(out, dpi=200); print('saved', out)
plt.show()


"""


"""
plot_2Dmap_fine.py - plots the depth x y map saved by record_2D_map_fine()
Run:  python plot_2Dmap_fine.py T6 3            (transducer folder, Vpp)   -> depths as recorded
      python plot_2Dmap_fine.py T6 3 8.5        -> true depth = recorded depth - 8.5 mm
      python plot_2Dmap_fine.py T6 3 auto       -> offset fitted to the axial line (T6/3Vpp_axial_1-60mm)
      python plot_2Dmap_fine.py T6 3 auto 17.5  -> also force the lateral profile depth (mm, after offset)
Reads <tx>/<vpp>Vpp_2Dmap_fine/{<tx>_amp_map, <tx>_depths, <tx>_laterals}.npy + params.json
Saves <tx>_2Dmap_fine.png in that folder and prints focus depth, peak pressure, -6 dB length and width.
"""
"""
import sys, os, json
import numpy as np
import matplotlib.pyplot as plt

tx   = sys.argv[1] if len(sys.argv) > 1 else 'T6'
vpp  = sys.argv[2] if len(sys.argv) > 2 else '3'
OFF  = sys.argv[3] if len(sys.argv) > 3 else '0'
LAT_MM = float(sys.argv[4]) if len(sys.argv) > 4 else None    # lateral profile depth; None = auto (focus)
SENS = 169.1                                   # hydrophone sensitivity (mV/MPa)
P_MAX = 0.8                                    # fixed colour scale (MPa) - keep the same for every map
AX_FOLDER = os.path.join(tx, f'{vpp}Vpp_axial_1-60mm')   # reference axial line for OFF = auto
CMAP = 'viridis'
COL = 'tab:blue'

folder = os.path.join(tx, f'{vpp}Vpp_2Dmap_fine')
P = json.load(open(os.path.join(folder, 'params.json')))
amp = np.load(os.path.join(folder, f'{tx}_amp_map.npy'))            # [depth, lateral, shot] in V
z = np.load(os.path.join(folder, f'{tx}_depths.npy'))
y = np.load(os.path.join(folder, f'{tx}_laterals.npy'))
done = amp.reshape(len(z), -1).any(axis=1)                          # drop rows not recorded (stopped early)
amp, z = amp[done], z[done]
p = amp.mean(axis=2) * 1e3 / SENS                                    # MPa, mean of shots  [depth, lateral]


def smooth(a, k=5):
    return np.convolve(a, np.ones(k) / k, 'same')


def minus6dB(x, q):
    q = q / q.max(); i = int(q.argmax()); l = r = i
    while l > 0 and q[l] >= 0.5: l -= 1
    while r < len(q) - 1 and q[r] >= 0.5: r += 1
    xl = np.interp(0.5, [q[l], q[l + 1]], [x[l], x[l + 1]]) if q[l] < 0.5 else np.nan
    xr = np.interp(0.5, [q[r], q[r - 1]], [x[r], x[r - 1]]) if q[r] < 0.5 else np.nan
    return xl, xr


# on-axis profile = column of the overall peak, averaged with its neighbours
j0 = int(np.argmax(p[len(z) // 3:].mean(axis=0)))                  # beam axis from the far half (robust)
axis_p = p[:, max(j0 - 1, 0):j0 + 2].mean(axis=1)

# ---- depth offset ----
ref = None
if os.path.exists(os.path.join(AX_FOLDER, 'axial_line.npz')):
    d = np.load(os.path.join(AX_FOLDER, 'axial_line.npz'))
    ref = (d['pos_mm'], d['amp'].mean(axis=1) * 1e3 / SENS)
if OFF == 'auto':
    if ref is None: raise SystemExit(f'no axial line in {AX_FOLDER} - give the offset in mm instead')
    shifts = np.arange(-15, 15.01, 0.1); err = []
    for s in shifts:
        zz = z - s; m = (zz > 10) & (zz >= ref[0].min()) & (zz <= ref[0].max())
        err.append(np.mean((axis_p[m] - np.interp(zz[m], *ref)) ** 2) if m.sum() > 20 else np.inf)
    off = float(shifts[int(np.argmin(err))])
    print(f'fitted depth offset: {off:+.1f} mm (true depth = recorded - offset)')
else:
    off = float(OFF)
z = z - off

# ---- focus and -6 dB sizes ----
N = 7.5 ** 2 / P['wavelength_mm']                                    # natural focus a^2/lambda (18.2 mm)
FOCUS_WIN = (15, 30)                                                # look for the natural focus only in this range (mm)
far = (z >= FOCUS_WIN[0]) & (z <= FOCUS_WIN[1])
if not far.any(): raise SystemExit(f'no rows between {FOCUS_WIN} mm - check the depth offset')
i0 = np.where(far)[0][np.argmax(smooth(axis_p)[far])]
if LAT_MM is not None: i0 = int(np.argmin(np.abs(z - LAT_MM)))
zl, zr = minus6dB(z[z > 0.5 * N], smooth(axis_p)[z > 0.5 * N])
yl, yr = minus6dB(y, p[i0])
pk = p.max(); ipk, jpk = np.unravel_index(np.argmax(p), p.shape)

print(f'{tx}, {vpp} Vpp, depth offset {off:+.1f} mm, {len(z)} rows x {len(y)} cols')
print(f'  natural focus (max 15-30 mm): {z[i0]:.2f} mm, {axis_p[i0]:.3f} MPa ({axis_p[i0] / float(vpp):.3f} MPa/Vpp), axis at y = {y[j0]:+.2f} mm')
print(f'  axial -6 dB: {zl:.1f} to {zr:.1f} mm' + ('  (runs past scan end)' if np.isnan(zr) else f'  -> length {zr - zl:.1f} mm'))
print(f'  lateral -6 dB at focus: {yr - yl:.2f} mm ({yl:+.2f} to {yr:+.2f})')
print(f'  map maximum: {pk:.3f} MPa at {z[ipk]:.1f} mm, y {y[jpk]:+.2f} mm')

# ---- plot (bare) ----
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={'width_ratios': [2.2, 1.4, 1]})
im = ax[0].imshow(p.T, origin='lower', extent=[z[0], z[-1], y[0], y[-1]], aspect='equal', cmap=CMAP,
                  vmin=0, vmax=P_MAX, interpolation='bilinear')
plt.colorbar(im, ax=ax[0], label='pressure amplitude (MPa)', fraction=0.025)
ax[0].set_xlabel('axial distance from face (mm)'); ax[0].set_ylabel('y (mm)')
ax[0].set_title(f'{tx} pressure field, {vpp} Vpp')

ax[1].plot(z, axis_p, color=COL, lw=1.2)
ax[1].set_xlim(0, max(z[-1], 50)); ax[1].set_ylim(0, P_MAX)
ax[1].set_xlabel('axial distance from face (mm)'); ax[1].set_ylabel('pressure amplitude (MPa)')
ax[1].set_title('on-axis profile'); ax[1].grid(alpha=.3)

ax[2].plot(y, p[i0], color=COL, lw=1.2)
ax[2].set_ylim(0, P_MAX); ax[2].grid(alpha=.3)
ax[2].set_xlabel('y (mm)'); ax[2].set_ylabel('pressure amplitude (MPa)')
ax[2].set_title(f'lateral at {z[i0]:.1f} mm')

plt.tight_layout()
out = os.path.join(folder, f'{tx}_2Dmap_fine.png'); plt.savefig(out, dpi=200); print('saved', out)
plt.show()
"""



"""
plot_1D_lines.py - textbook-style plots of the 1D hydrophone lines saved by record_1D_lines()
Run:  python plot_1D_lines.py T6 3            (transducer folder, Vpp used)
Reads <tx>/<vpp>Vpp_1Dlines/{axial_line, y_line, z_line}.npz + params.json
Saves <tx>_1D_profiles.png in that folder and prints focus depth, peak pressure, -6 dB widths.
"""
"""
import sys, os, json
import numpy as np
import matplotlib.pyplot as plt

tx   = sys.argv[1] if len(sys.argv) > 1 else 'T6'
vpp  = sys.argv[2] if len(sys.argv) > 2 else '3'
SENS = 169.1                                   # hydrophone sensitivity (mV/MPa)
A_MM = 7.5                                     # element radius (mm)
COL  = 'tab:blue'

folder = os.path.join(tx, f'{vpp}Vpp_1Dlines')
ax_folder = os.path.join(tx, sys.argv[3]) if len(sys.argv) > 3 else folder   # axial line from a separate run (optional)
P = json.load(open(os.path.join(folder, 'params.json')))
lam = P['wavelength_mm']; N = A_MM ** 2 / lam   # natural focus (near-field length) a^2/lambda


def load(name, fld=None):
    d = np.load(os.path.join(fld or folder, f'{name}.npz'))
    p = d['amp'].mean(axis=1) * 1e3 / SENS      # A480 (V) -> pressure amplitude (MPa), mean of shots
    s = d['amp'].std(axis=1) * 1e3 / SENS
    return d['pos_mm'], p, s


def minus6dB(x, p):
    q = p / p.max(); i = int(q.argmax()); l = r = i
    while l > 0 and q[l] >= 0.5: l -= 1
    while r < len(q) - 1 and q[r] >= 0.5: r += 1
    xl = np.interp(0.5, [q[l], q[l + 1]], [x[l], x[l + 1]]) if q[l] < 0.5 else np.nan
    xr = np.interp(0.5, [q[r], q[r - 1]], [x[r], x[r - 1]]) if q[r] < 0.5 else np.nan
    return xl, xr


fig, ax = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={'width_ratios': [2, 1, 1]})

# ---- axial ----
if os.path.exists(os.path.join(ax_folder, 'axial_line.npz')):
    z, p, s = load('axial_line', ax_folder)
    far = z > 0.5 * N                                       # ignore near-field fringes for the focus
    i = int(np.argmax(p))                                   # true maximum (may be in the near field)
    zz = np.linspace(z.min(), z.max(), 2000)                # ideal piston on axis, scaled to the measured peak
    th = np.abs(np.sin(np.pi / lam * (np.sqrt(zz ** 2 + A_MM ** 2) - zz)))
    th *= p[i] / th[zz > 0.5 * N].max()
    ax[0].plot(zz, th, color='0.6', lw=1, ls='--', label='ideal piston (scaled)')
    ax[0].fill_between(z, p - s, p + s, color=COL, alpha=0.2, lw=0)
    ax[0].plot(z, p, color=COL, lw=1.2, label='measured')
    ax[0].set_ylim(0, p.max() * 1.15)
    ax[0].axvline(N, color='k', lw=0.7, ls=':'); ax[0].text(N + 0.5, p.max() * 0.08, f'N = a²/λ = {N:.1f} mm', fontsize=8)
    ax[0].plot(z[i], p[i], 'v', color='k')
    ax[0].annotate(f'max {z[i]:.1f} mm, {p[i]:.3f} MPa', (z[i], p[i]), xytext=(15, 12), textcoords='offset points',
                   fontsize=8, arrowprops=dict(arrowstyle='-', lw=0.6))
    zl, zr = minus6dB(z[far], p[far])
    ax[0].set_xlabel('axial distance from face (mm)'); ax[0].set_ylabel('pressure amplitude (MPa)')
    ax[0].set_title(f'{tx} on-axis pressure, {vpp} Vpp'); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    ax[0].set_xlim(0, z.max())
    print(f'{tx}, {vpp} Vpp')
    print(f'  last axial maximum: {z[i]:.2f} mm (theory N = {N:.1f} mm), {p[i]:.3f} MPa ({p[i] / float(vpp):.3f} MPa/Vpp)')
    print(f'  axial -6 dB beyond N/2: {zl:.1f} to {zr:.1f} mm' + ('  (extends past scan end)' if np.isnan(zr) else ''))

# ---- lateral ----
for k, name in ((1, 'y_line'), (2, 'z_line')):
    if not os.path.exists(os.path.join(folder, f'{name}.npz')): continue
    x, p, s = load(name)
    xl, xr = minus6dB(x, p)
    ax[k].fill_between(x, p - s, p + s, color=COL, alpha=0.2, lw=0)
    ax[k].plot(x, p, color=COL, lw=1.2)
    ax[k].axhline(p.max() / 2, color='r', ls='--', lw=0.8, label='-6 dB')
    ax[k].axvspan(xl, xr, color=COL, alpha=0.08)
    ax[k].set_xlabel(f'{name[0]} (mm)'); ax[k].set_ylabel('pressure amplitude (MPa)'); ax[k].grid(alpha=.3)
    ax[k].set_title(f'{name[0]} profile at {P["lateral_depth_mm"]:.1f} mm\n-6 dB width {xr - xl:.2f} mm')
    ax[k].set_ylim(0, None); ax[k].legend(fontsize=8)
    print(f'  {name[0]}: -6 dB width {xr - xl:.2f} mm ({xl:+.2f} to {xr:+.2f}), centre {(xl + xr) / 2:+.2f} mm, peak {p.max():.3f} MPa')

plt.tight_layout()
out = os.path.join(folder, f'{tx}_1D_profiles.png'); plt.savefig(out, dpi=200); print('saved', out)
plt.show()

"""






## before
"""
plot_slice.py - plot a YZ cross-section saved by record_cross_section() in calibrated pressure (MPa)
Run:  python plot_slice.py T4_crosssection 5 18
      (transducer folder, Vpp used, depth of the slice in mm - only for the title)
Saves <tx>_YZslice.png in the slice folder and prints peak, -6 dB widths in y and z, and -6 dB area.
"""

"""
import sys, os
import numpy as np
import matplotlib.pyplot as plt

tx    = sys.argv[1] if len(sys.argv) > 1 else 'T4_crosssection'
vpp   = sys.argv[2] if len(sys.argv) > 2 else '5'
depth = sys.argv[3] if len(sys.argv) > 3 else '18'
SENS  = 169.1                                                 # hydrophone sensitivity (mV/MPa)

folder = os.path.join(tx, f'{vpp}Vpp_YZslice')
A = np.load(os.path.join(folder, f'{tx}_amp_map.npy'))       # A480 (V), rows = z, cols = y
if A.ndim == 3: A = A.mean(axis=2)                           # average the shots
P = A * 1e3 / SENS                                            # pressure amplitude (MPa)
ys = np.arange(-13, 14) * 150 / 194                           # same grid as the scan
zs = np.arange(-13, 14) * 150 / 194


def minus6dB(pos, prof):
    p = prof / prof.max(); i = int(p.argmax()); l = r = i
    while l > 0 and p[l] >= 0.5: l -= 1
    while r < len(p) - 1 and p[r] >= 0.5: r += 1
    left = np.interp(0.5, [p[l], p[l + 1]], [pos[l], pos[l + 1]]) if p[l] < 0.5 else pos[0]
    right = np.interp(0.5, [p[r], p[r - 1]], [pos[r], pos[r - 1]]) if p[r] < 0.5 else pos[-1]
    return left, right


iz, iy = np.unravel_index(P.argmax(), P.shape)                # peak
yl, yr = minus6dB(ys, P[iz])                                  # -6 dB along y through the peak
zl, zr = minus6dB(zs, P[:, iy])                               # -6 dB along z through the peak
dx = ys[1] - ys[0]
area = (P >= P.max() / 2).sum() * dx**2                       # -6 dB area (mm^2)

print(f'{tx}, {vpp} Vpp, depth ~{depth} mm')
print(f'  peak {P[iz, iy]:.3f} MPa  ({P[iz, iy]/float(vpp):.3f} MPa/Vpp) at y {ys[iy]:+.2f}, z {zs[iz]:+.2f} mm')
print(f'  -6 dB width  y: {yr - yl:.2f} mm   z: {zr - zl:.2f} mm')
print(f'  -6 dB area: {area:.1f} mm^2  (equivalent diameter {2*np.sqrt(area/np.pi):.2f} mm)')

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), gridspec_kw={'width_ratios': [1.3, 1, 1]})
im = ax[0].imshow(P, extent=[ys[0], ys[-1], zs[0], zs[-1]], origin='lower', cmap='jet', vmin=0)
fig.colorbar(im, ax=ax[0], label='pressure amplitude (MPa)')
ax[0].plot(ys[iy], zs[iz], 'w+', ms=12)
ax[0].set_xlabel('y (mm)'); ax[0].set_ylabel('z (mm)'); ax[0].set_aspect('equal')
ax[0].set_title(f'{tx} cross-section, ~{depth} mm, {vpp} Vpp')

ax[1].plot(ys, P[iz], 'o-', ms=3); ax[1].axhline(P.max() / 2, color='r', ls='--', label='-6 dB')
ax[1].set_xlabel('y (mm)'); ax[1].set_ylabel('MPa'); ax[1].set_title(f'y profile')
ax[1].legend(); ax[1].grid(alpha=.3)

ax[2].plot(zs, P[:, iy], 'o-', ms=3); ax[2].axhline(P.max() / 2, color='r', ls='--', label='-6 dB')
ax[2].set_xlabel('z (mm)'); ax[2].set_ylabel('MPa'); ax[2].set_title(f'z profile')
ax[2].legend(); ax[2].grid(alpha=.3)

plt.tight_layout()
out = os.path.join(folder, f'{tx}_YZslice.png'); plt.savefig(out, dpi=150); print('saved', out)
plt.show()

"""