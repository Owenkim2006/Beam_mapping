r"""
analyse_sweep.py - summarise a hydrophone power sweep saved by record().
Folder layout:  T6\1Vpp\*.npy, T6\1.5Vpp\*.npy, ...   (each .npy = [t; v])

Run:  python analyse_sweep.py T6            (optional:  python analyse_sweep.py T6 169.1   <- sensitivity mV/MPa)
Prints a table, a linear fit, and saves T6_sweep.png. Paste the printed text back.
"""
import sys, os, glob, re
import numpy as np

F0 = 480e3
tx = sys.argv[1] if len(sys.argv) > 1 else 'T5'
sens = float(sys.argv[2]) if len(sys.argv) > 2 else None      # mV/MPa


def lowpass(v, dt, fc=5e6):                      # keeps 480 kHz + harmonics, removes HF noise
    V = np.fft.rfft(v); f = np.fft.rfftfreq(v.size, dt); V[f > fc] = 0
    return np.fft.irfft(V, v.size)


def demod(v, t):                                 # 480 kHz amplitude vs time (2-cycle moving average)
    dt = t[1] - t[0]; n = int(round(2 / (F0 * dt)))
    z = (v - v.mean()) * np.exp(-2j * np.pi * F0 * t)
    return 2 * np.abs(np.convolve(z, np.ones(n) / n, mode='same'))


levels = []
for d in glob.glob(os.path.join(tx, '*Vpp')):
    m = re.search(r'([\d.]+)Vpp$', d)
    if m: levels.append((float(m.group(1)), d))
levels.sort()
if not levels:
    sys.exit(f'No "<V>Vpp" folders found in {tx}')

rows = []
print(f'\n{tx}: {len(levels)} levels\n')
print(f'{"Vpp":>5} {"shots":>5} {"A480 mV":>9} {"sd":>6} {"sd%":>5} {"p+ mV":>8} {"p- mV":>8} {"|p-|/Vpp":>9} '
      f'{"burst us":>13} {"SNR dB":>7} {"clip?":>5}')
for vpp, d in levels:
    files = sorted(glob.glob(os.path.join(d, '*.npy')))
    W = [np.load(f, allow_pickle=False) for f in files]
    t = W[0][0]; dt = t[1] - t[0]
    V = np.array([w[1] for w in W if w.shape == W[0].shape])
    # burst window from the shot-averaged 480 kHz envelope
    env = demod(V.mean(axis=0), t); pk = env.max()
    on = np.where(env > 0.5 * pk)[0]; t_on, t_off = t[on[0]], t[on[-1]]
    g = (t >= t_on + 10 / F0) & (t <= t_off - 5 / F0)              # steady part
    if g.sum() < 10:
        g = (t >= t_on) & (t <= t_off)
    amps = np.array([demod(v, t)[g].mean() for v in V])            # per-shot 480 kHz amplitude
    avg = lowpass(V.mean(axis=0), dt); avg -= np.median(avg[t < t_on - 5e-6]) if np.any(t < t_on - 5e-6) else avg.mean()
    pp, pm = avg[g].max() * 1e3, avg[g].min() * 1e3
    pre = t < t_on - 5e-6
    noise = demod(V[0], t)[pre].mean() if pre.sum() > 10 else np.nan
    snr = 20 * np.log10(amps.mean() / noise) if noise and noise > 0 else np.nan
    clip = any((np.isclose(v, v.max()).sum() > 20) or (np.isclose(v, v.min()).sum() > 20) for v in V)
    rows.append((vpp, amps.mean() * 1e3, pp, pm))
    print(f'{vpp:5.2g} {len(V):5d} {amps.mean()*1e3:9.2f} {amps.std()*1e3:6.2f} {100*amps.std()/amps.mean():5.1f} '
          f'{pp:8.2f} {pm:8.2f} {abs(pm)/vpp:9.2f} {t_on*1e6:6.1f}-{t_off*1e6:5.1f} {snr:7.1f} {"YES" if clip else "":>5}')

R = np.array(rows); Vp, A, Pp, Pm = R.T
for name, y in (('A480 (480 kHz amplitude)', A), ('|p-|', -Pm), ('p+', Pp)):
    s = np.sum(Vp * y) / np.sum(Vp ** 2); r2 = 1 - np.sum((y - s * Vp) ** 2) / np.sum((y - y.mean()) ** 2)
    txt = f'{name:>26}: {s:.3f} mV/Vpp, R^2 = {r2:.4f}'
    if sens: txt += f'  ->  {s/sens:.4f} MPa/Vpp'
    print(txt)
print(f'p+/|p-| at lowest -> highest level: {Pp[0]/-Pm[0]:.2f} -> {Pp[-1]/-Pm[-1]:.2f}  (>1 growing = nonlinear steepening)')

try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(Vp, A, 'o-', label='A480'); ax[0].plot(Vp, Pp, 's-', label='p+'); ax[0].plot(Vp, -Pm, '^-', label='|p-|')
    ax[0].set_xlabel('generator Vpp'); ax[0].set_ylabel('mV'); ax[0].legend(); ax[0].grid(alpha=.3); ax[0].set_title(f'{tx} power sweep')
    ax[1].plot(Vp, -Pm / Vp, 'o-'); ax[1].set_xlabel('generator Vpp'); ax[1].set_ylabel('|p-| per Vpp (mV/V)')
    ax[1].grid(alpha=.3); ax[1].set_title('linearity (flat = linear)')
    plt.tight_layout(); plt.savefig(f'{tx}_sweep.png', dpi=120); print(f'plot saved: {tx}_sweep.png')
except Exception as e:
    print('plot skipped:', e)