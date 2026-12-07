r"""
compare_focus.py - focus size from the SIM and the HYDROPHONE, measured the same way, side by side + a figure.
Run:  python compare_focus.py            (folders below)
      python compare_focus.py <sim result folder> <hydrophone YZ folder> <hydrophone 2D map folder>
"""
import sys, os, glob, json
import numpy as np
import matplotlib.pyplot as plt

SIM, YZ, MAP = (sys.argv[1:] + [os.path.join('my_sims', 'Result_1_2026-12-07'),
                                os.path.join('ARRAY_sixB', 'HV15.7_111111_YZ_focus'),
                                os.path.join('ARRAY_sixB', 'HV11.4_111111_2Dmap_y_coarse')][len(sys.argv[1:]):])[:3]
SIM_FACE_Y = 20.9775      # sim y of the centre element face (mm)
DX, SENS = 0.2797, 169.1  # sim voxel (mm), hydrophone mV/MPa


def width(x, q):
    """-6 dB width of the peak in a line q: where it drops to half on each side (interpolated)."""
    q = q / q.max(); i = q.argmax(); l, r = i, i
    while l > 0 and q[l] >= .5: l -= 1
    while r < len(q) - 1 and q[r] >= .5: r += 1
    return np.interp(.5, [q[r], q[r - 1]], [x[r], x[r - 1]]) - np.interp(.5, [q[l], q[l + 1]], [x[l], x[l + 1]])


def lobe(x, q):
    """same, but stop at the first dip (the start of the next lobe). Returns the focal lobe's (start, end)."""
    q = q / q.max(); i = q.argmax(); l, r = i, i
    while l > 0 and .5 <= q[l - 1] <= q[l]: l -= 1
    while r < len(q) - 1 and .5 <= q[r + 1] <= q[r]: r += 1
    xl = np.interp(.5, [q[l - 1], q[l]], [x[l - 1], x[l]]) if l > 0 and q[l - 1] < .5 else x[l]
    xr = np.interp(.5, [q[r + 1], q[r]], [x[r + 1], x[r]]) if r < len(q) - 1 and q[r + 1] < .5 else x[r]
    return xl, xr


def focus_blob(p):
    """mask of the connected region >= half max that contains the peak (the focus only, not the sidelobes)."""
    m = p >= p.max() / 2; out = np.zeros_like(m); todo = [np.unravel_index(p.argmax(), p.shape)]
    while todo:
        i, j = todo.pop()
        if 0 <= i < m.shape[0] and 0 <= j < m.shape[1] and m[i, j] and not out[i, j]:
            out[i, j] = True; todo += [(i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)]
    return out


def hyd(amp):
    """hydrophone [.., .., shot] (V) -> MPa; if the 2 bursts disagree by > 30 % keep the smaller (a glitch)."""
    a = amp * 1e3 / SENS; lo, hi = a.min(-1), a.max(-1)
    return np.where(hi > 1.3 * lo + .02, lo, a.mean(-1))


def sidelobe(p, u, v):
    """largest value in the plane more than 0.9 x the focus width from the peak, as % of the peak."""
    i, j = np.unravel_index(p.argmax(), p.shape); U, V = np.meshgrid(u, v, indexing='ij')
    far = np.hypot(U - u[i], V - v[j]) > .9 * np.mean([width(u, p[:, j]), width(v, p[i])])
    return p[far].max() / p.max() * 100


S, H, planes = {}, {}, {}
# ---- sim: 3D pressure [x, y(beam), z] ----
import h5py
f = SIM if SIM.endswith('.h5') else os.path.join(SIM, 'pressure.h5')
with h5py.File(f) as h5: p = h5[list(h5)[0]][()] / 1e6
ix, iy, iz = np.unravel_index(p.argmax(), p.shape); g = [np.arange(n) * DX for n in p.shape]
S = dict(peak=p.max(), depth=g[1][iy] - SIM_FACE_Y, w1=width(g[0], p[:, iy, iz]), w2=width(g[2], p[ix, iy, :]),
         full=width(g[1], p[ix, :, iz]), lobe=np.diff(lobe(g[1], p[ix, :, iz]))[0], side=sidelobe(p[:, iy, :], g[0], g[2]))
planes['sim cross-section'] = (p[:, iy, :], g[0] - g[0][ix], g[2] - g[2][iz], 'x', 'z', None)
planes['sim along the beam'] = (p[:, :, iz], g[0] - g[0][ix], g[1] - SIM_FACE_Y, 'x', 'depth from face',
                                np.array(lobe(g[1], p[ix, :, iz])) - SIM_FACE_Y)

# ---- hydrophone cross-section [z, y, shot] ----
q = hyd(np.load(os.path.join(YZ, 'yz_amp_map.npy'))).T                     # -> [y, z]
y, z = np.load(os.path.join(YZ, 'yz_y.npy')), np.load(os.path.join(YZ, 'yz_z.npy'))
i, j = np.unravel_index(q.argmax(), q.shape)
H.update(peak=q.max(), w1=width(y, q[:, j]), w2=width(z, q[i]), side=sidelobe(q, y, z))
planes['hydrophone cross-section'] = (q, y - y[i], z - z[j], 'y', 'z', None)

# ---- hydrophone 2D map [depth, y, shot] ----
q = hyd(np.load(glob.glob(os.path.join(MAP, '*_amp_map.npy'))[0]))
d = np.load(glob.glob(os.path.join(MAP, '*_depths.npy'))[0]) + json.load(open(os.path.join(MAP, 'params.json')))['start_mm_from_centre_face']
y = np.load(glob.glob(os.path.join(MAP, '*_laterals.npy'))[0])
q, d = q[q.any(1)], d[q.any(1)]                                            # drop rows not recorded
i, j = np.unravel_index(q.argmax(), q.shape)
H.update(depth=d[i], full=width(d, q[:, j]), lobe=np.diff(lobe(d, q[:, j]))[0])
planes['hydrophone along the beam'] = (q.T, y - y[j], d, 'y', 'depth from face', lobe(d, q[:, j]))

# ---- table ----
print(f'\n{"":34s}{"sim":>8s}{"hydrophone":>12s}{"hyd/sim":>9s}')
for name, k in [('peak (MPa)', 'peak'), ('focus depth from centre face (mm)', 'depth'), ('lateral -6 dB, x|y (mm)', 'w1'),
                ('lateral -6 dB, z (mm)', 'w2'), ('axial -6 dB, full (mm)', 'full'), ('axial, focal lobe only (mm)', 'lobe'),
                ('strongest sidelobe (%)', 'side')]:
    print(f'{name:34s}{S[k]:8.2f}{H[k]:12.2f}{H[k] / S[k]:9.2f}')

# ---- figure: each plane normalised to its own peak, focus (-6 dB region around the peak) circled ----
fig, ax = plt.subplots(2, 2, figsize=(11, 9))
for a, (title, (p, u, v, un, vn, ends)) in zip(ax.T.flat, planes.items()):
    along = 'beam' in title
    a.imshow((p / p.max()).T, origin='lower', extent=[u[0], u[-1], v[0], v[-1]], cmap='viridis', vmin=0, vmax=1,
             aspect='equal', interpolation='bilinear')
    b = focus_blob(p); b = np.pad(b, 1)                                       # grow the focus region by 1 pixel,
    b = (b[1:-1, 1:-1] | b[2:, 1:-1] | b[:-2, 1:-1] | b[1:-1, 2:] | b[1:-1, :-2])   # then draw the smooth half-max
    if ends is not None: b &= ((v >= ends[0]) & (v <= ends[1]))[None, :]     # along the beam: cut at the dips, so
                                                                              # only the focal lobe is circled
    a.contour(u, v, np.where(b, p / p.max(), 0).T, levels=[.5], colors='r', linewidths=1.5)   # line inside it
    c = v[np.unravel_index(p.argmax(), p.shape)[1]]
    a.set_xlim(-10, 10); a.set_ylim(*((c - 15, c + 15) if along else (-8, 8)))
    a.set_xlabel(f'{un} (mm)'); a.set_ylabel(f'{vn} (mm)'); a.set_title(f'{title}  (peak {p.max():.2f} MPa)')
plt.tight_layout(); plt.savefig('compare_focus.png', dpi=200); print('\nsaved compare_focus.png'); plt.show()