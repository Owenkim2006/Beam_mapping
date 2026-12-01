"""
plot_2Dmap.py - plot a 2D beam map saved by record_2D_map() in calibrated pressure (MPa)
Run:  python plot_2Dmap.py T4 5 8.0
      (transducer folder, Vpp used, real distance of the first row from the face in mm - from the scope burst start)
Saves <tx>_2Dmap.png in the map folder and prints the peak, -6 dB widths, width-vs-depth table and beam tilt.
All axes are fixed (see FIXED AXES below) so different maps can be compared directly.
"""
import sys, os
import numpy as np
import matplotlib.pyplot as plt

tx       = sys.argv[1] if len(sys.argv) > 1 else 'T4_map_1'
vpp      = sys.argv[2] if len(sys.argv) > 2 else '5'
start_mm = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
SENS     = 169.1                                              # hydrophone sensitivity (mV/MPa)
ZMIN     = 8                                                  # ignore near-field fringes closer than this (mm)

# ---- FIXED AXES (same for every map) ----
P_MAX    = 1.6                                                # pressure axis / colour scale max (MPa)
Z_RANGE  = (0, 50)                                            # distance from face (mm)
X_RANGE  = (-10.5, 10.5)                                      # lateral (mm)
PTP_MAPS = ('T4_map_1',)                                      # maps recorded as peak-to-peak -> halve to ~amplitude

folder = os.path.join(tx, f'{vpp}Vpp_2Dmap')
A = np.load(os.path.join(folder, f'{tx}_amp_map.npy'))       # A480 (V), rows = depth, cols = lateral
if A.ndim == 3: A = A.mean(axis=2)                           # per-shot version -> average the shots
z = np.load(os.path.join(folder, f'{tx}_depths.npy')) + start_mm
x = np.load(os.path.join(folder, f'{tx}_laterals.npy'))
done = ~np.all(A == 0, axis=1)                               # keep only rows that were measured
A, z = A[done], z[done]
P = A * 1e3 / SENS / (2 if tx in PTP_MAPS else 1)            # pressure amplitude (MPa)


def minus6dB(pos, prof):
    """left and right positions where the profile falls to half (-6 dB) of its max (linear interpolation)."""
    p = prof / prof.max(); i = int(p.argmax()); l = r = i
    while l > 0 and p[l] >= 0.5: l -= 1
    while r < len(p) - 1 and p[r] >= 0.5: r += 1
    left = np.interp(0.5, [p[l], p[l + 1]], [pos[l], pos[l + 1]]) if p[l] < 0.5 else pos[0]
    right = np.interp(0.5, [p[r], p[r - 1]], [pos[r], pos[r - 1]]) if p[r] < 0.5 else pos[-1]
    return left, right


axial = P.max(axis=1)                                         # beam ridge: strongest point at each depth
far = np.where(z >= ZMIN)[0]
iz = far[np.argmax(axial[far])]                               # peak depth beyond ZMIN
ix = int(P[iz].argmax())                                      # beam centre at that depth
lateral = P[iz]                                               # lateral profile through the peak
zl, zr = minus6dB(z[far], axial[far])                         # axial -6 dB (beyond ZMIN)
xl, xr = minus6dB(x, lateral)

print(f'{tx}, {vpp} Vpp' + ('  (peak-to-peak map, halved)' if tx in PTP_MAPS else ''))
print(f'  peak at depth {z[iz]:.1f} mm, lateral {x[ix]:+.1f} mm')
print(f'  peak {P[iz, ix]:.3f} MPa  ({P[iz, ix]/float(vpp):.3f} MPa/Vpp)')
print(f'  lateral -6 dB width at peak depth: {xr - xl:.2f} mm  ({xl:+.2f} to {xr:+.2f})')
print(f'  axial -6 dB length (beyond {ZMIN} mm): {zr - zl:.1f} mm  ({zl:.1f} to {zr:.1f} mm)')

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), gridspec_kw={'width_ratios': [2, 1, 1]})
dz, dx = z[1] - z[0], x[1] - x[0]
im = ax[0].imshow(P.T, extent=[z[0] - dz/2, z[-1] + dz/2, x[0] - dx/2, x[-1] + dx/2], origin='lower',
                  aspect='auto', cmap='jet', vmin=0, vmax=P_MAX)
fig.colorbar(im, ax=ax[0], label='pressure amplitude (MPa)')
ax[0].plot(z[iz], x[ix], 'w+', ms=12)
ax[0].set_xlim(Z_RANGE); ax[0].set_ylim(X_RANGE)
ax[0].set_xlabel('distance from face (mm)'); ax[0].set_ylabel('lateral (mm)'); ax[0].set_title(f'{tx} field map, {vpp} Vpp')

ax[1].plot(z, axial, 'o-', ms=3); ax[1].axhline(P[iz, ix] / 2, color='r', ls='--', label='-6 dB of peak')
ax[1].set_xlim(Z_RANGE); ax[1].set_ylim(0, P_MAX)
ax[1].set_xlabel('distance from face (mm)'); ax[1].set_ylabel('MPa'); ax[1].set_title('axial profile (beam ridge)')
ax[1].legend(); ax[1].grid(alpha=.3)

ax[2].plot(x, lateral, 'o-', ms=3); ax[2].axhline(P[iz, ix] / 2, color='r', ls='--', label='-6 dB')
ax[2].set_xlim(X_RANGE); ax[2].set_ylim(0, P_MAX)
ax[2].set_xlabel('lateral (mm)'); ax[2].set_ylabel('MPa')
ax[2].set_title(f'lateral profile at {z[iz]:.1f} mm\n-6 dB width {xr - xl:.2f} mm')
ax[2].legend(); ax[2].grid(alpha=.3)

plt.tight_layout()
out = os.path.join(folder, f'{tx}_2Dmap.png'); plt.savefig(out, dpi=150); print('saved', out)

print('\n depth   centre   peak MPa   -6dB width')
for d in (10, 12, 14, 16, 18, 20, 25, 30):
    if d < z[0] or d > z[-1]: continue
    r = int(np.argmin(abs(z - d)))
    a, b = minus6dB(x, P[r])
    print(f'{z[r]:6.1f}  {x[P[r].argmax()]:+6.2f}   {P[r].max():7.3f}   {b - a:8.2f} mm')
dd = z[(z >= 10) & (z <= 30)]
cent = np.array([x[P[np.argmin(abs(z - d))].argmax()] for d in dd])
slope = np.polyfit(dd, cent, 1)[0]
print(f'\nbeam tilt ~ {np.degrees(np.arctan(slope)):.1f} deg  (centre moves {slope*10:.2f} mm per 10 mm depth)')

plt.show()