r"""
plot_array_map.py - bare plots of the array 2D map saved by array_scan.py, same layout as the T6 plots:
  pressure map | on-axis profile (1D axial) | lateral profile at the focus (1D lateral)
Run:  python plot_array_map.py                                       (default folder below)
      python plot_array_map.py ARRAY_sixB\HV1.6_111111_2Dmap_y
      python plot_array_map.py ARRAY_sixB\HV1.6_111111_2Dmap_y 14.2  (force the lateral-profile depth, mm)
Prints focus depth, peak pressure, -6 dB axial length and lateral width; saves <TX>_2Dmap.png in the folder.
"""
import sys, os, json, glob
import numpy as np
import matplotlib.pyplot as plt

folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join('ARRAY_sixB', 'HV1.6_111111_2Dmap_y')
LAT_MM = float(sys.argv[2]) if len(sys.argv) > 2 else None
SENS   = 169.1                                 # hydrophone sensitivity (mV/MPa)
P_MAX  = None                                  # colour / y-axis limit (MPa). None = rounded up to the next 0.5 MPa.
                                               # Set a number to keep several maps on the same scale.
CMAP, COL = 'viridis', 'tab:blue'

P = json.load(open(os.path.join(folder, 'params.json')))
amp = np.load(glob.glob(os.path.join(folder, '*_amp_map.npy'))[0])          # [depth, lateral, shot] in V
z = np.load(glob.glob(os.path.join(folder, '*_depths.npy'))[0])
y = np.load(glob.glob(os.path.join(folder, '*_laterals.npy'))[0])
done = amp.reshape(len(z), -1).any(axis=1)                                  # drop rows not recorded
amp, z = amp[done], z[done]
raw = amp * 1e3 / SENS                                                       # MPa [depth, lateral, shot]
# glitch rejection: where the shots at a point disagree by > 30 %, one of them is a bad capture -> keep the smaller
lo, hi = raw.min(axis=2), raw.max(axis=2)
bad = hi > 1.3 * lo + 0.02
p = np.where(bad, lo, raw.mean(axis=2))
# any single point still far above all 8 neighbours (> 2x their median) is a glitch too -> replace with that median
pp = np.pad(p, 1, mode='edge')
med = np.median(np.stack([pp[i:i + p.shape[0], j:j + p.shape[1]] for i in range(3) for j in range(3)]), axis=0)
spike = p > 2 * med + 0.05
p = np.where(spike, med, p)
print(f'  glitches removed: {bad.sum()} shot disagreements, {spike.sum()} isolated spikes (of {p.size} points)')
lat = P['scan'][-1]                                                          # 'y' or 'z'
start = float(P.get('start_mm_from_centre_face', 0) or 0)
z = z + start                                                                # absolute if START_MM was given
xlab = 'axial distance from face (mm)' if start else 'axial distance from start (mm)'
pmax = P_MAX or np.ceil(p.max() / 0.5) * 0.5


def smooth(a, k=5):
    return np.convolve(a, np.ones(k) / k, 'same')


def minus6dB(x, q):
    """left/right half-max crossings around the peak (linear interpolation); nan if it runs off the scan."""
    q = q / q.max(); i = int(q.argmax()); l = r = i
    while l > 0 and q[l] >= 0.5: l -= 1
    while r < len(q) - 1 and q[r] >= 0.5: r += 1
    xl = np.interp(0.5, [q[l], q[l + 1]], [x[l], x[l + 1]]) if q[l] < 0.5 else np.nan
    xr = np.interp(0.5, [q[r], q[r - 1]], [x[r], x[r - 1]]) if q[r] < 0.5 else np.nan
    return xl, xr


# beam axis = column through the overall maximum (averaged with its neighbours); focus = max along it
def main_lobe(x, q, i):
    """-6 dB edges of the lobe containing index i only: walk out from the peak until q drops below half OR reaches a
    local minimum (the start of the next lobe). Returns (left, right), interpolated where it is a real -6 dB crossing."""
    q = q / q[i]; l = r = i
    while l > 0 and q[l - 1] >= 0.5 and q[l - 1] <= q[l]: l -= 1
    while r < len(q) - 1 and q[r + 1] >= 0.5 and q[r + 1] <= q[r]: r += 1
    xl = np.interp(0.5, [q[l - 1], q[l]], [x[l - 1], x[l]]) if l > 0 and q[l - 1] < 0.5 else x[l]
    xr = np.interp(0.5, [q[r + 1], q[r]], [x[r + 1], x[r]]) if r < len(q) - 1 and q[r + 1] < 0.5 else x[r]
    return xl, xr


# beam axis = the single column through the map maximum (no averaging with neighbours: on a beam only ~2.5 mm wide,
# averaging in the columns +/-1 step away pulls the focus value down - by ~14 % on a 0.77 mm grid)
i0, j0 = np.unravel_index(np.argmax(p), p.shape); i0, j0 = int(i0), int(j0)
axis_p = p[:, j0]
if LAT_MM is not None: i0 = int(np.argmin(np.abs(z - LAT_MM)))
zl, zr = minus6dB(z, axis_p)                                                 # full -6 dB extent (may span 2 lobes)
ml, mr = main_lobe(z, axis_p, i0)                                            # focal lobe only (stops at the first dip)
yl, yr = minus6dB(y, p[i0])

print(f'{folder}  (HV {P.get("hv_V")} V, apod {P.get("apod")}, {len(z)} rows x {len(y)} cols)')
print(f'  focus: {z[i0]:.2f} mm, {axis_p[i0]:.3f} MPa ({axis_p[i0] / float(P.get("hv_V", 1)):.3f} MPa per HV volt), '
      f'axis at {lat} = {y[j0]:+.2f} mm')
print(f'  axial -6 dB: {zl:.1f} to {zr:.1f} mm' + ('  (runs off the scan)' if np.isnan(zl) or np.isnan(zr) else f'  -> length {zr - zl:.1f} mm'))
print(f'  focal lobe only: {ml:.1f} to {mr:.1f} mm -> length {mr - ml:.1f} mm'
      + ('   (an edge is a dip into the next lobe, not a -6 dB point)' if (ml, mr) != (zl, zr) else ''))
print(f'  lateral -6 dB at focus: {yr - yl:.2f} mm ({yl:+.2f} to {yr:+.2f})')

# ---- plot (bare, same format as the T6 plots) ----
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={'width_ratios': [2.2, 1.4, 1]})
im = ax[0].imshow(p.T, origin='lower', extent=[z[0], z[-1], y[0], y[-1]], aspect='equal', cmap=CMAP,
                  vmin=0, vmax=pmax, interpolation='bilinear')
plt.colorbar(im, ax=ax[0], label='pressure amplitude (MPa)', fraction=0.025)
ax[0].set_xlabel(xlab); ax[0].set_ylabel(f'{lat} (mm)')
ax[0].set_title(f'six_B array pressure field, HV {P.get("hv_V")} V')

ax[1].plot(z, axis_p, color=COL, lw=1.2)
ax[1].set_xlim(min(0, z[0]), z[-1]); ax[1].set_ylim(0, pmax)
ax[1].set_xlabel(xlab); ax[1].set_ylabel('pressure amplitude (MPa)')
ax[1].set_title('on-axis profile'); ax[1].grid(alpha=.3)

ax[2].plot(y, p[i0], color=COL, lw=1.2)
ax[2].set_ylim(0, pmax); ax[2].grid(alpha=.3)
ax[2].set_xlabel(f'{lat} (mm)'); ax[2].set_ylabel('pressure amplitude (MPa)')
ax[2].set_title(f'lateral at {z[i0]:.1f} mm')

plt.tight_layout()
out = os.path.join(folder, "array_2Dmap.png")
plt.savefig(out, dpi=200); print('saved', out)
plt.show()