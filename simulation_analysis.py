"""Analyze a 3D pressure map from the in-house ultrasound sim.

Usage:
    python analyze_pressure.py <run_folder_or_pressure.h5> [k_data.yml] [out.png]

Outputs: printed summary (peak, location, -6 dB widths, sidelobes) + a PNG
with 3 slices through the peak and line profiles along x, y, z.
"""

# Note this: voxel spacing = 0.2797mm   Maximum supported frequency ~2.68MHz 

import sys
import numpy as np
import h5py
import yaml
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import label

# Grid spacing (mm). NOT stored in pressure.h5 — inferred from the 5-element runs,
# where the peak voxel index * DX matched f_pos exactly (45.0317 / 161).
# Confirm with whoever maintains the sim, and change here if the grid changes.
DX = 0.2797  


def load(h5_path):
    with h5py.File(h5_path, "r") as f:
        key = list(f.keys())[0]          # dataset is named "1" (Focus 1)
        return f[key][()]                # Pa, shape (Nx, Ny, Nz)


def fwhm(prof, c):
    """-6 dB (half-max) width around index c, linearly interpolated, in mm."""
    half = prof[c] / 2
    lo, hi = c, c
    while lo > 0 and prof[lo - 1] >= half:
        lo -= 1
    while hi < len(prof) - 1 and prof[hi + 1] >= half:
        hi += 1
    left = lo - 1 + (half - prof[lo - 1]) / (prof[lo] - prof[lo - 1]) if lo > 0 else lo
    right = hi + (prof[hi] - half) / (prof[hi] - prof[hi + 1]) if hi < len(prof) - 1 else hi
    return (right - left) * DX


def summarize(p, f_pos=None):
    pk = np.unravel_index(np.argmax(p), p.shape)
    pk_mm = np.array(pk) * DX
    print(f"Peak pressure : {p.max()/1e6:.3f} MPa")
    print(f"Peak location : ({pk_mm[0]:.2f}, {pk_mm[1]:.2f}, {pk_mm[2]:.2f}) mm  [idx {pk}]")
    if f_pos is not None:
        off = pk_mm - np.array(f_pos)
        print(f"Offset from target focus : ({off[0]:.2f}, {off[1]:.2f}, {off[2]:.2f}) mm")
    for ax, name in enumerate("xyz"):
        sl = list(pk); sl[ax] = slice(None)
        print(f"-6 dB width along {name} : {fwhm(p[tuple(sl)], pk[ax]):.2f} mm")
    lab, n = label(p >= p.max() / 2)
    print(f"-6 dB main-lobe volume : {(lab == lab[pk]).sum() * DX**3:.1f} mm^3")
    print(f"Separate regions above -6 dB : {n}")
    # strongest point more than 3 mm from the peak = worst sidelobe
    g = np.indices(p.shape)
    r = np.sqrt(sum((g[k] - pk[k]) ** 2 for k in range(3))) * DX
    outside = np.where(r > 3, p, 0)
    j = np.unravel_index(np.argmax(outside), p.shape)
    print(f"Max sidelobe (>3 mm from peak) : {outside.max()/p.max()*100:.0f}% of peak "
          f"at offset {np.round((np.array(j) - pk) * DX, 1)} mm")
    return pk


def plot(p, pk, title, out_png, span=20):
    pm = p / 1e6
    c = np.arange(p.shape[0]) * DX
    f = np.array(pk) * DX
    fig, ax = plt.subplots(2, 3, figsize=(15, 9.5))
    planes = [
        (pm[:, :, pk[2]], 0, 1, "x (mm)", "y (mm, beam axis)", "x–y plane through peak"),
        (pm[pk[0], :, :], 1, 2, "y (mm, beam axis)", "z (mm)", "y–z plane through peak"),
        (pm[:, pk[1], :], 0, 2, "x (mm)", "z (mm)", "x–z plane through peak"),
    ]
    for k, (s, a, b, xl, yl, t) in enumerate(planes):
        h, v = c - f[a], c - f[b]
        im = ax[0, k].imshow(s.T, origin="lower", extent=[h[0], h[-1], v[0], v[-1]],
                             cmap="inferno", vmin=0, vmax=pm.max())
        ax[0, k].set(xlabel=xl, ylabel=yl, title=t)
        plt.colorbar(im, ax=ax[0, k], label="MPa")
    profs = [(pm[:, pk[1], pk[2]], "x (lateral)"),
             (pm[pk[0], :, pk[2]], "y (axial)"),
             (pm[pk[0], pk[1], :], "z (lateral)")]
    for k, (prof, name) in enumerate(profs):
        ax[1, k].plot(c - f[k], prof, color="k")
        ax[1, k].axhline(pm.max() / 2, ls="--", color="tab:red", lw=1, label="−6 dB")
        ax[1, k].set(xlabel=f"{name} offset from peak (mm)", ylabel="Pressure (MPa)",
                     title=f"Profile along {name}", xlim=(-span, span))
        ax[1, k].legend()
    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(out_png, dpi=110)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    src = Path(sys.argv[1])
    h5 = src / "pressure.h5" if src.is_dir() else src
    yml = Path(sys.argv[2]) if len(sys.argv) > 2 else h5.parent / "k_data.yml"
    out = sys.argv[3] if len(sys.argv) > 3 else str(h5.with_suffix(".png"))

    cfg, f_pos = {}, None
    if yml.exists():
        cfg = yaml.safe_load(open(yml))
        f_pos = cfg["Focus 1"]["f_pos"]
        print(f"Run: {cfg['Type']}, {cfg['Numel']} el, ROC/D {cfg['ROC/D']}, "
              f"{cfg['Focus 1']['f']/1e3:.0f} kHz, Power {cfg['Focus 1']['Power']} (= {cfg['Focus 1']['Power']/100:.1f} Vpp), "
              f"yml Press {cfg['Focus 1']['Press']/1e6:.3f} MPa")

    p = load(h5)
    pk = summarize(p, f_pos)
    title = (f"{cfg.get('Type', h5.stem)} — {cfg.get('Numel', '?')} el — "
             f"peak {p.max()/1e6:.2f} MPa")
    plot(p, pk, title, out)