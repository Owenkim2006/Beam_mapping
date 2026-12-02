r"""
test_array_setup.py - quick checks of every part array_scan.py relies on, before a real scan (~3 min).
Run from PowerShell, in the same folder as array_scan.py:   python test_array_setup.py

Before running: VSX firing (e.g. FUS_array_111111), Trig Out -> scope CH2, hydrophone in the water roughly on
axis ~30 mm in front of the centre element. Stage moves are small: +/-5 mm in y only (never toward the array).

Tests:
  1 scope link           - connects, identifies, trigger settings read back
  2 trigger / arming     - arms single captures, checks each one completes, measures the burst rate
  3 waveform read        - reads CH1, prints Vpp / A480 / arrival time, saves a plot to compare with the screen
  4 separate bursts      - consecutive captures are different records (not the same burst read twice)
  5 stability            - 10 captures at one spot: shot-to-shot spread of A480
  6 motor blocking       - does move() wait until the stage has stopped? (times a 5 mm y move)
  7 settle / motion      - captures right after a move vs after 0.1 / 0.3 / 0.6 s: is SETTLE long enough?
  8 mini line            - y line +/-3 mm through here: a peak should show up (whole pipeline, nothing saved)
"""
import time, numpy as np, matplotlib.pyplot as plt
import array_scan as A

RESULTS = []


def report(name, ok, msg):
    RESULTS.append((name, ok)); print(f'[{"PASS" if ok else "CHECK"}] {name}: {msg}')


def burst_info(v, t, t_trig):
    """Vpp, A480 and arrival time (first point above 50 % of the 480 kHz envelope, after the 5 us skip)."""
    k = int(round(1 / (A.F0 * (t[1] - t[0]))))
    env = 2 * np.abs(np.convolve((v - np.median(v)) * np.exp(-2j * np.pi * A.F0 * t), np.ones(k) / k, 'same'))
    after = t > t_trig + 5e-6
    t_arr = t[after][np.argmax(env[after] > 0.5 * env[after].max())] - t_trig
    return np.ptp(v), env[after].max(), t_arr, env


def main():
    # 1 ---------------------------------------------------------------------------------------------------
    try:
        idn = A.scope.query('*IDN?').strip()
        src = A.scope.query('TRIG:A:EDGE:SOU?').strip(); lev = A.scope.query('TRIG:A:LEV:CH2?').strip()
        report('1 scope link', True, f'{idn} | trigger source {src}, level {lev} V')
    except Exception as e:
        report('1 scope link', False, f'{type(e).__name__}: {e} - check SCOPE_IP / network'); return

    # 2 ---------------------------------------------------------------------------------------------------
    waits = []
    try:
        for _ in range(10):
            A.scope.write('ACQ:STOPA SEQ'); A.scope.write('ACQ:STATE ON'); t0 = time.time()
            while A.scope.query('ACQ:STATE?').strip() != '0':
                if time.time() - t0 > A.ARM_TIMEOUT: raise TimeoutError('no trigger')
                time.sleep(0.002)
            waits.append(time.time() - t0)
        w = np.array(waits) * 1e3
        report('2 trigger / arming', w.max() < 1e3 / A.PRF + 60,
               f'10/10 captures; wait for trigger {w.mean():.0f} ms avg, {w.max():.0f} ms max '
               f'(expect <= ~{1e3 / A.PRF:.0f} ms + query overhead at {A.PRF} Hz)')
    except Exception as e:
        report('2 trigger / arming', False, f'{e} - is VSX firing? Trig Out on CH2? level 1.5 V ok for its pulse?')
        A.scope_free_run(); return

    # 3 ---------------------------------------------------------------------------------------------------
    t_trig = A.t_trigger()
    v, t = A.capture_one(); vpp, a, t_arr, env = burst_info(v, t, t_trig)
    d_mm = t_arr * A.C_WATER * 1e3
    report('3 waveform read', a > 5 * np.std(v[t < t_trig]) if (t < t_trig).sum() > 10 else a > 0,
           f'{len(v)} points, dt {(t[1] - t[0]) * 1e9:.0f} ns | Vpp {vpp * 1e3:.1f} mV | A480 {a * 1e3:.1f} mV '
           f'({a * 1e3 / A.SENS:.3f} MPa) | arrival {t_arr * 1e6:.1f} us after trigger (~{d_mm:.1f} mm incl. '
           f'Verasonics delay) -> compare Vpp with the scope screen')
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot((t - t_trig) * 1e6, v * 1e3, lw=0.6, label='CH1'); ax.plot((t - t_trig) * 1e6, env * 1e3, lw=1, label='480 kHz envelope')
    ax.axvline(0, color='k', lw=0.8); ax.axvline(t_arr * 1e6, color='r', lw=0.8, ls='--')
    ax.set_xlabel('time after trigger (us)'); ax.set_ylabel('mV'); ax.legend(); ax.grid(alpha=.3)
    ax.set_title('test 3: one armed capture (black = trigger, red = arrival)'); plt.tight_layout()
    plt.savefig('test_array_waveform.png', dpi=150); print('    saved test_array_waveform.png')

    # 4 ---------------------------------------------------------------------------------------------------
    v1, _ = A.capture_one(); v2, _ = A.capture_one()
    report('4 separate bursts', not np.array_equal(v1, v2),
           'consecutive captures differ (noise differs) -> each read is a new burst' if not np.array_equal(v1, v2)
           else 'two captures are IDENTICAL -> the same record was read twice')

    # 5 ---------------------------------------------------------------------------------------------------
    amps = np.array([A.a480_of(*A.capture_one(), t_trig) for _ in range(10)]) * 1e3
    cv = amps.std() / amps.mean() * 100
    report('5 stability', cv < 5, f'10 bursts, same spot: A480 {amps.mean():.2f} +/- {amps.std():.2f} mV ({cv:.1f} %)')

    # 6-8 need the motor ---------------------------------------------------------------------------------
    fm = A.FastMotor(A.MOTOR_PORT)
    try:
        s5 = int(round(5 * A.STEPS_PER_MM))
        t0 = time.time(); fm.move(0, s5, 0); dt = time.time() - t0
        fm.move(0, -s5, 0)
        report('6 motor blocking', dt > 0.1, f'5 mm y move returned after {dt:.2f} s'
               + ('' if dt > 0.1 else ' -> returns BEFORE the stage stops: SETTLE must cover the whole move'))

        res = {}
        for wait in (0.0, 0.1, 0.3, 0.6):                      # 2 mm out and back, then capture after `wait`
            vals = []
            for _ in range(3):
                fm.move(0, int(round(2 * A.STEPS_PER_MM)), 0); fm.move(0, -int(round(2 * A.STEPS_PER_MM)), 0)
                time.sleep(wait); vals.append(A.a480_of(*A.capture_one(), t_trig))
            res[wait] = np.array(vals) * 1e3
        ref = res[0.6].mean()
        for wait, vals in res.items():
            print(f'    after {wait:.1f} s: A480 {vals.mean():.2f} +/- {vals.std():.2f} mV ({(vals.mean() / ref - 1) * 100:+.1f} % vs 0.6 s)')
        ok = abs(res[A.SETTLE if A.SETTLE in res else 0.3].mean() / ref - 1) < 0.03
        report('7 settle / motion', ok, f'SETTLE = {A.SETTLE} s is ' + ('long enough' if ok else 'too short - raise it'))

        print('    mini line (y +/-3 mm, 0.5 mm steps):')
        c = A.centre_line(fm, 1, span=3, step_mm=0.5)
        report('8 mini line', abs(c) < 3, f'peak/centre found at y {c:+.2f} mm (stage now parked there)')
    finally:
        fm.close(); A.scope_free_run()

    print('\nsummary:', ', '.join(f'{n.split()[0]} {"ok" if ok else "CHECK"}' for n, ok in RESULTS))


if __name__ == '__main__':
    try:
        main()
    finally:
        A.scope_free_run()
    plt.show()