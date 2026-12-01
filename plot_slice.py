"""
plot_slice.py - plot a YZ cross-section saved by record_cross_section() in calibrated pressure (MPa)
Run:  python plot_slice.py T4_crosssection 5 18
      (transducer folder, Vpp used, depth of the slice in mm - only for the title)
Saves <tx>_YZslice.png in the slice folder and prints peak, -6 dB widths in y and z, and -6 dB area.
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
    """left and right positions where the profile falls to half (-6 dB) of its max (linear interpolation)."""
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