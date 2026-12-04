r"""
plot_array_yz.py - bare plots of the y-z cross-section at the focus saved by array_yz.py:
  y-z pressure map | y profile through the peak | z profile through the peak
Run:  python plot_array_yz.py                                   (default folder below)
      python plot_array_yz.py ARRAY_sixB\HV11.4_111111_YZ_focus
Prints the peak, the -6 dB widths in y and z, and the strongest sidelobe (largest value outside the main lobe).
Saves array_YZ.png in the folder.
"""
import sys, os, json
import numpy as np
import matplotlib.pyplot as plt

folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join('ARRAY_sixB', 'HV11.4_111111_YZ_focus')
SENS  = 169.1                                   # hydrophone sensitivity (mV/MPa)
P_MAX = None                                    # colour / y-axis limit (MPa); None = rounded up to the next 0.1 MPa
CMAP, COL = 'viridis', 'tab:blue'

P = json.load(open(os.path.join(folder, 'params.json')))
amp = np.load(os.path.join(folder, 'yz_amp_map.npy'))                       # [z, y, shot] V
y = np.load(os.path.join(folder, 'yz_y.npy')); z = np.load(os.path.join(folder, 'yz_z.npy'))
done = amp.reshape(len(z), -1).any(axis=1); amp, z = amp[done], z[done]      # partial map: recorded rows only

raw = amp * 1e3 / SENS                                                       # MPa
lo, hi = raw.min(axis=2), raw.max(axis=2)
bad = hi > 1.3 * lo + 0.02                                                   # the 2 shots disagree -> keep the smaller
p = np.where(bad, lo, raw.mean(axis=2))
pp = np.pad(p, 1, mode='edge')
med = np.median(np.stack([pp[i:i + p.shape[0], j:j + p.shape[1]] for i in range(3) for j in range(3)]), axis=0)
spike = p > 2 * med + 0.05; p = np.where(spike, med, p)                      # isolated single-point glitches


def width(x, q):
    q = q / q.max(); i = int(q.argmax()); l = r = i
    while l > 0 and q[l] >= 0.5: l -= 1
    while r < len(q) - 1 and q[r] >= 0.5: r += 1
    xl = np.interp(0.5, [q[l], q[l + 1]], [x[l], x[l + 1]]) if q[l] < 0.5 else np.nan
    xr = np.interp(0.5, [q[r], q[r - 1]], [x[r], x[r - 1]]) if q[r] < 0.5 else np.nan
    return xl, xr


iz, iy = np.unravel_index(np.argmax(p), p.shape)
yl, yr = width(y, p[iz]); zl, zr = width(z, p[:, iy])
W = np.nanmean([yr - yl, zr - zl])
Y, Z = np.meshgrid(y, z); r = np.hypot(Y - y[iy], Z - z[iz])
outside = r > 0.9 * W                                                        # main lobe is < ~11 % beyond 0.9 x FWHM
k = np.unravel_index(np.argmax(np.where(outside, p, 0)), p.shape)
pmax = P_MAX or np.ceil(p.max() / 0.1) * 0.1

print(f'{folder}  (HV {P.get("hv_V")} V, {len(z)} x {len(y)} points'
      + (f', {len(done) - done.sum()} rows not recorded' if not done.all() else '') + ')')
print(f'  glitches removed: {bad.sum()} shot disagreements, {spike.sum()} isolated spikes')
print(f'  peak {p.max():.3f} MPa at y {y[iy]:+.2f}, z {z[iz]:+.2f} mm')
print(f'  -6 dB width: y {yr - yl:.2f} mm, z {zr - zl:.2f} mm')
print(f'  strongest sidelobe: {p[k] / p.max() * 100:.0f} % of the peak ({p[k]:.3f} MPa) at '
      f'y {y[k[1]]:+.2f}, z {z[k[0]]:+.2f} mm ({r[k]:.1f} mm from the peak)')

fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={'width_ratios': [1.3, 1, 1]})
im = ax[0].imshow(p, origin='lower', extent=[y[0], y[-1], z[0], z[-1]], aspect='equal', cmap=CMAP,
                  vmin=0, vmax=pmax, interpolation='bilinear')
plt.colorbar(im, ax=ax[0], label='pressure amplitude (MPa)', fraction=0.046)
ax[0].set_xlabel('y (mm)'); ax[0].set_ylabel('z (mm)')
ax[0].set_title(f'six_B cross-section at the focus, HV {P.get("hv_V")} V')
ax[1].plot(y, p[iz], color=COL, lw=1.2); ax[1].set_xlabel('y (mm)'); ax[1].set_title(f'y profile (z {z[iz]:+.1f} mm)')
ax[2].plot(z, p[:, iy], color=COL, lw=1.2); ax[2].set_xlabel('z (mm)'); ax[2].set_title(f'z profile (y {y[iy]:+.1f} mm)')
for q in ax[1:]: q.set_ylim(0, pmax); q.set_ylabel('pressure amplitude (MPa)'); q.grid(alpha=.3)
plt.tight_layout()
out = os.path.join(folder, 'array_YZ.png'); plt.savefig(out, dpi=200); print('saved', out)
plt.show()