r"""
array_yz.py - cross-section of the six_B beam AT THE FOCUS: a y-z map at one depth (x never moves).
Start: needle parked ON the focus (after find_array_focus.py, or the moves back to it). ~40 min.

Grid: y and z from -SPAN to +SPAN around the focus, STEP apart (default +/-8 mm, 0.387 mm -> 43 x 43 points).
  - rows run along y (serpentine: alternate rows sweep -y->+y and +y->-y, slack taken up before each row)
  - z only ever moves ONE STEP between rows, always in the same direction (+z), so it never makes the big moves
    that lost steps before; the moves to and from the z edge are done in 1 mm pieces
  - at the end it returns to the centre and runs a DRIFT CHECK: re-finds the beam in y and z (+/-3 mm) and prints
    how far it is from where the map thinks the centre is. Under ~0.5 mm = fine. It ends parked on the beam.
Uses array_scan.py for the scope / motor / COM8 / HV settings.
Run (PowerShell):  python array_yz.py        then   python plot_array_yz.py
Data: ARRAY_sixB/HV<hv>_<apod>_YZ_focus/  (amp map [z, y, shot], y, z, params.json)
"""
import os, json, datetime, time
import numpy as np
import array_scan as A

SPAN   = 8.0          # mm each side of the focus, in y and z (sidelobe ring is at ~4-5 mm)
STEP   = 75           # motor steps: 75 = 0.387 mm (lambda/8)
N_SHOT = 2            # bursts per point
FOCUS_FROM_FACE_MM = 34.1   # label only (from find_array_focus.py / the coarse map)


def z_in_pieces(fm, steps, piece=194):
    """move z by `steps` in <= 1 mm pieces (big single z moves lost steps before)."""
    sgn = 1 if steps > 0 else -1; left = abs(steps)
    while left > 0:
        m = min(piece, left); A.mv(fm, 2, sgn * m); left -= m


if __name__ == '__main__':
    folder = os.path.join(A.TX, f'HV{A.HV:g}_{A.APOD}_YZ_focus'); k = 2
    while os.path.exists(os.path.join(folder, 'yz_amp_map.npy')):          # never overwrite an earlier map:
        folder = os.path.join(A.TX, f'HV{A.HV:g}_{A.APOD}_YZ_focus_{k}'); k += 1   #   use _2, _3, ...
    os.makedirs(folder, exist_ok=True); print('saving to', folder)
    S = STEP; dx = S / A.STEPS_PER_MM; n = int(round(SPAN / dx)); pre = int(round(1.0 * A.STEPS_PER_MM))
    ax = np.arange(-n, n + 1) * dx
    amp = np.zeros((len(ax), len(ax), N_SHOT))                       # [z, y, shot]
    np.save(os.path.join(folder, 'yz_y.npy'), ax); np.save(os.path.join(folder, 'yz_z.npy'), ax)
    json.dump(dict(date=datetime.datetime.now().isoformat(timespec='seconds'), scan='y-z cross-section at the focus',
                   hv_V=A.HV, apod=A.APOD, focus_mm_from_centre_face=FOCUS_FROM_FACE_MM, step_mm=dx, span_mm=SPAN,
                   points=len(ax), shots_per_point=N_SHOT, settle_s=A.SETTLE, water=A.WATER),
              open(os.path.join(folder, 'params.json'), 'w'), indent=2)
    print(f'y-z map at the focus: {len(ax)} x {len(ax)} points, +/-{SPAN} mm, step {dx:.3f} mm '
          f'(~{len(ax) ** 2 * 1.35 / 60:.0f} min)')

    fm = A.FastMotor(A.MOTOR_PORT)
    try:
        t_trig = A.t_trigger()
        z_in_pieces(fm, -(n * S + pre)); z_in_pieces(fm, pre)        # z -> bottom edge, arriving moving +z
        A.mv(fm, 1, -n * S)                                          # y -> -y edge
        t0 = time.time()
        for i in range(len(ax)):                                     # i = z row
            if i: A.mv(fm, 2, S)                                     # ONE step up in z, always +z
            fwd = i % 2 == 0; d = 1 if fwd else -1
            A.mv(fm, 1, -d * pre); A.mv(fm, 1, d * pre)              # take up y slack in this row's direction
            cols = range(len(ax)) if fwd else range(len(ax) - 1, -1, -1)
            for c, j in enumerate(cols):
                if c: A.mv(fm, 1, d * S)
                for k, (v, t) in enumerate(A.read_shots(N_SHOT)): amp[i, j, k] = A.a480_of(v, t, t_trig)
            np.save(os.path.join(folder, 'yz_amp_map.npy'), amp)
            eta = (time.time() - t0) / (i + 1) * (len(ax) - i - 1) / 60
            print(f'row {i + 1}/{len(ax)}: z {ax[i]:+.2f} mm, peak {amp[i].mean(axis=1).max() * 1e3:.1f} mV, ~{eta:.0f} min left')
        # back to the centre: y from whichever edge the last row ended on, z down in 1 mm pieces
        A.mv(fm, 1, -n * S if (len(ax) - 1) % 2 == 0 else n * S)
        z_in_pieces(fm, -(n * S + pre)); z_in_pieces(fm, pre)
        print('y-z map saved in', folder)

        print('DRIFT CHECK (the beam should be at 0, 0):')
        cy = A.centre_line(fm, 1, span=3, step_mm=0.25); cz = A.centre_line(fm, 2, span=3, step_mm=0.25)
        print(f'DRIFT CHECK: y {cy:+.2f} mm, z {cz:+.2f} mm from the map centre '
              + ('(fine)' if max(abs(cy), abs(cz)) < 0.5 else '<-- moved during the map (z motor?)'))
        print('needle is parked on the beam (re-centred) - ready for array_scan.py')
    finally:
        fm.close(); A.scope_free_run()