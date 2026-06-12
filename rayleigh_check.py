"""
rayleigh_check.py — One-matvec test of Proposition 4.1 on the Joyce mini
model (L=8, 1 orbit): does the plateau 0.5530 saturate the defect-energy
bound evaluated at the true zero mode?

Usage (on the 5090 box, same env as stage4c_b2_execution_v5.py):

    python rayleigh_check.py            # finds or computes the zero mode

If 'locked_zero_mode_mini.npy' exists (see PATCH below), it is loaded and
the check takes SECONDS. Otherwise the zero mode is recomputed with one
CheFSI round (~25 min on the 5090) and saved for future runs.

PATCH (optional, to save the mode during a normal mini run): in
stage4c_b2_execution_v5.py, immediately after the deflation while-loop
(after 'break' exits, before the final 'a = total_zero == expected'):

    if mini and locked is not None:
        np.save("locked_zero_mode_mini.npy", locked[:, :1])

Outputs three numbers:
    R_corr  = <x*, Delta_eff x*> / ||x*||^2     (sanity: ~1e-7, the zero)
    R_def   = <x*, A_def x*>     / ||x*||^2     (defect energy at x*)
    plateau = 0.5530                            (from stage4c_v3_mini_run.log)

Interpretation (Remark 4.2 of the note):
    R_def ~ plateau  -> the bound of Prop. 4.1 is (nearly) saturated;
    R_def > plateau  -> the defective minimizer mixes continuum directions,
                        quantifying the strict inequality of Remark 4.2.
"""
import os
import numpy as np
import stage4c_b2_execution_v5 as s4   # the production module (importable)

L, N_ORB, W = 8, 1, 4
DTYPE = np.float32
PLATEAU = 0.5530                       # outer 16, stage4c_v3_mini_run.log
MODE_FILE = "locked_zero_mode_mini.npy"

print("building HybridAssembly (mini: L=8, 1 orbit)...")
asm = s4.HybridAssembly(L, N_ORB, W, DTYPE)
shape2 = (len(s4.COMBOS[2]),) + (L,) * s4.NDIM
nb = int(np.prod(shape2))
n = nb + asm.n_patch(2)


def matvec_defective(v: np.ndarray) -> np.ndarray:
    """matvec2 of the v5 module with the two intermediate purifications
    REMOVED — byte-for-byte the operator that plateaued at 0.553."""
    om = asm.purify(v[:nb].reshape(shape2), 2)
    pi = v[nb:].copy()
    b1, p1 = asm.bdh(2, om, pi)        # descent — NO purify(b1, 1)
    rb, rp = asm.bdh_T(2, b1, p1)
    b3, p3 = asm.bdh_T(3, om, pi)      # ascent  — NO purify(b3, 3)
    ub, up = asm.bdh(3, b3, p3)
    rb += ub
    rp += up
    rb = asm.purify(rb, 2)
    return np.concatenate([rb.reshape(-1), rp]).astype(DTYPE, copy=False)


# ---- obtain the zero mode x* of the CORRECTED operator ----------------
if os.path.exists(MODE_FILE):
    xs = np.load(MODE_FILE)[:, 0].astype(DTYPE)
    print(f"loaded zero mode from {MODE_FILE}")
else:
    print("zero mode not on disk: computing with one CheFSI round "
          "(~25 min on the 5090)...")
    rng = np.random.default_rng(20260611)
    v = rng.standard_normal(n).astype(DTYPE)
    lam = 0.0
    for _ in range(6):
        w = asm.matvec2(v)
        lam = float(np.vdot(v, w) / np.vdot(v, v))
        v = w / np.linalg.norm(w)
    lam_max = 1.25 * lam + 1.0

    def purify_block(Xb):
        out = np.empty_like(Xb)
        for j in range(Xb.shape[1]):
            out[:nb, j] = asm.purify(Xb[:nb, j].reshape(shape2), 2).reshape(-1)
            out[nb:, j] = Xb[nb:, j]
        return out

    solver = s4.HostCheFSI(asm.matvec2, n, 3, lam_max, deg=8,
                           purify=purify_block, locked=None, dtype=DTYPE)
    nk, w_r, X, _ = solver.run(rng, outers=16, tol_zero=3e-5)
    assert nk >= 1, "no zero mode found — check environment/seed"
    xs = X[:, 0].astype(DTYPE)
    np.save(MODE_FILE, X[:, :1])
    print(f"zero mode computed (ritz = {w_r[0]:.2e}) and saved.")

# ---- the three numbers (f64 accumulation for the quotients) ------------
xs64 = xs.astype(np.float64)
nrm2 = float(xs64 @ xs64)

y_corr = asm.matvec2(xs).astype(np.float64)
R_corr = float(xs64 @ y_corr) / nrm2

y_def = matvec_defective(xs).astype(np.float64)
R_def = float(xs64 @ y_def) / nrm2

print("\n================ Rayleigh saturation test (Prop. 4.1) ============")
print(f"R_corr  = <x*, D_eff x*>/||x*||^2 = {R_corr:.3e}   (sanity ~1e-7)")
print(f"R_def   = <x*, A_def x*>/||x*||^2 = {R_def:.6f}")
print(f"plateau (measured, defective run) = {PLATEAU:.4f}")
print(f"ratio plateau / R_def             = {PLATEAU / R_def:.4f}")
if abs(R_def - PLATEAU) / PLATEAU < 0.05:
    print("=> bound (nearly) SATURATED: the plateau IS the defect energy "
          "of the EH class, to within 5%.")
else:
    print("=> strict inequality (Remark 4.2): the defective minimizer "
          "mixes continuum directions; the gap quantifies the mixing.")
