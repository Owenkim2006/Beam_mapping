r"""
hydro_sweep_plots.py - lab-meeting plots for the hydrophone power sweeps (all transducers)
Folder layout (as saved by record()):  T6\1Vpp\*.npy, T6\1.5Vpp\*.npy, ...   (each .npy = [t; v])
Run from the folder that contains the transducer folders:
    python hydro_sweep_plots.py
Makes hydro_plots\ :
    pressure_vs_drive.png      - peak pressure (MPa) vs generator Vpp, all transducers
    linearity.png              - MPa per Vpp vs drive (flat = linear)
    mpa_per_vpp_bar.png        - MPa/Vpp at 1 Vpp, one bar per transducer (depth labelled)
    waveforms_3Vpp.png         - averaged hydrophone waveform at 3 Vpp for each transducer
    hydro_summary.csv          - the numbers behind the plots
"""
import os, re, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

# ---- which folders to include (folder name -> label on the plots) ----
SWEEPS = {'T1': 'T1', 'T2': 'T2', 'T4': 'T4', 'T5': 'T5', 'T6': 'T6', 'T8': 'T8', 'T9': 'T9', 'T10': 'T10'}
SENS   = 169.1          # hydrophone sensitivity (mV/MPa)
F0     = 480e3          # drive frequency (Hz)
T_TRIG = 200e-6         # trigger position on the scope time axis (s)
C      = 1487           # speed of sound (m/s)
OUT    = 'hydro_plots'
os.makedirs(OUT, exist_ok=True)


def envelope(v, t, cycles=2):                     # 480 kHz amplitude vs time (lock-in)
    k = max(int(round(cycles / (F0 * (t[1] - t[0])))), 1)
    return 2 * np.abs(np.convolve((v - np.median(v)) * np.exp(-2j * np.pi * F0 * t), np.ones(k) / k, 'same'))


def level_stats(folder):
    """A480 (mean, sd over shots) in V, averaged waveform, burst start (s) for one Vpp folder."""
    W = [np.load(f) for f in sorted(glob.glob(os.path.join(folder, '*.npy')))]
    if not W: return None
    t = W[0][0]; V = np.array([w[1] for w in W if w.shape == W[0].shape])
    env = envelope(V.mean(axis=0), t); pk = env.max()
    on = np.where(env > 0.5 * pk)[0]
    g = (t >= t[on[0]] + 10 / F0) & (t <= t[on[-1]] - 5 / F0)          # steady part of the burst
    if g.sum() < 10: g = (t >= t[on[0]]) & (t <= t[on[-1]])
    amps = np.array([envelope(v, t)[g].mean() for v in V])
    after = t > T_TRIG + 1e-6
    t0 = t[after][np.argmax(env[after] > 0.5 * env[after].max())]     # burst start (50 % of peak, same as analyse_sweep)
    return amps.mean(), amps.std(), t, V.mean(axis=0), t0


rows, waves = [], {}
for folder, label in SWEEPS.items():
    for d in glob.glob(os.path.join(folder, '*Vpp')):
        m = re.search(r'([\d.]+)Vpp$', d)
        if not m: continue
        s = level_stats(d)
        if s is None: continue
        vpp = float(m.group(1)); a, sd, t, vavg, t0 = s
        rows.append(dict(tx=label, vpp=vpp, A_mV=a * 1e3, sd_mV=sd * 1e3,
                         P_MPa=a * 1e3 / SENS, P_sd=sd * 1e3 / SENS,
                         depth_mm=(t0 - T_TRIG - 0.45e-6) * C * 1e3))
        if vpp == 3: waves[label] = (t, vavg)
D = pd.DataFrame(rows).sort_values(['tx', 'vpp'])
order = [l for l in SWEEPS.values() if l in set(D.tx)]
COLOR   = 'tab:blue'                                                # one colour for everything
MARKERS = dict(zip(order, ['o', 's', '^', 'D', 'v', 'P', 'X', '<', '>', '*']))   # transducers told apart by marker + end label

# ---- summary table ----
S = []
for tx in order:
    g = D[D.tx == tx]
    slope = (g.vpp * g.P_MPa).sum() / (g.vpp ** 2).sum()               # fit through zero
    p1 = g[g.vpp == g.vpp.min()]
    S.append(dict(Transducer=tx, depth_mm=round(g.depth_mm.median(), 1),
                  MPa_per_Vpp_at_1V=round(float(p1.P_MPa.iloc[0] / p1.vpp.iloc[0]), 3),
                  MPa_per_Vpp_fit=round(slope, 3),
                  P_at_max_MPa=round(float(g.P_MPa.iloc[-1]), 3), max_Vpp=g.vpp.max(),
                  linearity_pct=round(100 * ((g.P_MPa.iloc[-1] / g.vpp.iloc[-1]) / (g.P_MPa.iloc[0] / g.vpp.iloc[0]) - 1), 1),
                  shot_sd_pct=round(100 * (g.sd_mV / g.A_mV).max(), 1)))
S = pd.DataFrame(S)
S.to_csv(os.path.join(OUT, 'hydro_summary.csv'), index=False)
D.round(4).to_csv(os.path.join(OUT, 'hydro_all_levels.csv'), index=False)
print(S.to_string(index=False))

# ---- 1) pressure vs drive ----
fig, ax = plt.subplots(figsize=(7, 4.5))
for tx in order:
    g = D[D.tx == tx]
    ax.errorbar(g.vpp, g.P_MPa, yerr=g.P_sd, marker=MARKERS[tx], ms=4, capsize=2, color=COLOR, lw=1, label=tx)
    ax.annotate(tx, (g.vpp.iloc[-1], g.P_MPa.iloc[-1]), xytext=(4, 0), textcoords='offset points', va='center', fontsize=8, color=COLOR)
ax.set_xlabel('generator drive (Vpp)'); ax.set_ylabel('peak pressure amplitude (MPa)')
ax.set_xlim(0, 5.6); ax.set_ylim(0, None); ax.grid(alpha=.3); ax.legend(ncol=2, fontsize=9)
ax.set_title('Hydrophone power sweep (on-axis, ~16-20 mm)')
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'pressure_vs_drive.png'), dpi=150); plt.close()

# ---- 2) linearity ----
fig, ax = plt.subplots(figsize=(7, 4.5))
for tx in order:
    g = D[D.tx == tx]
    ax.plot(g.vpp, g.P_MPa / g.vpp, marker=MARKERS[tx], ms=4, lw=1, color=COLOR, label=tx)
    ax.annotate(tx, (g.vpp.iloc[-1], (g.P_MPa / g.vpp).iloc[-1]), xytext=(4, 0), textcoords='offset points', va='center', fontsize=8, color=COLOR)
ax.set_xlabel('generator drive (Vpp)'); ax.set_ylabel('pressure per volt (MPa/Vpp)')
ax.set_xlim(0.8, 5.5); ax.set_ylim(0, None); ax.grid(alpha=.3); ax.legend(ncol=2, fontsize=9)
ax.set_title('Linearity (flat line = pressure proportional to drive)')
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'linearity.png'), dpi=150); plt.close()

# ---- 3) bar chart MPa/Vpp ----
fig, ax = plt.subplots(figsize=(7, 4))
b = ax.bar(S.Transducer, S.MPa_per_Vpp_at_1V, color=COLOR)
for rect, v, dmm in zip(b, S.MPa_per_Vpp_at_1V, S.depth_mm):
    ax.text(rect.get_x() + rect.get_width() / 2, v + 0.004, f'{v:.3f}\n({dmm:.0f} mm)', ha='center', fontsize=8)
ax.set_ylabel('MPa per Vpp (at 1 Vpp)'); ax.set_ylim(0, S.MPa_per_Vpp_at_1V.max() * 1.3); ax.grid(axis='y', alpha=.3)
ax.set_title('On-axis output per transducer (depth from time of flight)')
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'mpa_per_vpp_bar.png'), dpi=150); plt.close()

# ---- 4) averaged waveforms at 3 Vpp ----
if waves:
    n = len(waves); ncol = 4; nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(14, 2.8 * nrow), sharex=True, sharey=True, squeeze=False)
    for a, tx in zip(axs.flat, [t for t in order if t in waves]):
        t, v = waves[tx]
        a.plot((t - T_TRIG) * 1e6, (v - np.median(v)) * 1e3 / SENS, lw=0.6, color=COLOR)
        a.set_title(f'{tx} @ 3 Vpp', fontsize=10); a.grid(alpha=.3)
    for a in axs.flat[n:]: a.axis('off')
    for a in axs[-1]: a.set_xlabel('time after trigger (us)')
    for a in axs[:, 0]: a.set_ylabel('pressure (MPa)')
    axs[0][0].set_xlim(0, 110)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'waveforms_3Vpp.png'), dpi=150); plt.close()

print('\nplots saved in', OUT)