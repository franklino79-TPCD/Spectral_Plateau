# Diagnosing a Reproducible Spectral Plateau

**Why Equivariant Projection at Input and Output Is Insufficient in
Matrix-Free Hodge Laplacians on Quotient Complexes**

Franklin Octavio Saucedo Moreno — Ciudad Juárez, México
ORCID: [0009-0000-7434-7961](https://orcid.org/0009-0000-7434-7961) | Franklino79@gmail.com
DOI: [10.5281/zenodo.20671085](https://doi.org/10.5281/zenodo.20671085)

---

## What this is

A methodological note documenting a silent failure mode in equivariant
spectral computation: applying the group-averaging projector **only at the
input and output** of each matrix-vector product computes a quadratic form
on the covering complex — not the Hodge Laplacian of the quotient. When any
constituent operator (here, a representative-cell gather/scatter coupling)
is not exactly equivariant, the solver converges cleanly to a strictly
positive minimal eigenvalue — a *spurious spectral gap* — on a complex whose
quotient homology is provably non-trivial. The remedy is structural: insert
the projector at **every intermediate degree** of the operator chain.

Observed in a matrix-free resolution of the Joyce orbifold T⁷/Z₂³
(plateau λ ≈ 0.553, cross-platform, cross-precision); diagnosed via a
variational characterization (Proposition 4.1 of the note); corrected
(0.553 → 7.35×10⁻⁸, recovering dim ker = 1 = b₂); and reproduced in two
self-contained minimal examples small enough to verify by hand.

## Contents

| File | What it is |
|---|---|
| `plateau_note.pdf` | The note (12 pp.) |
| `plateau_note.tex` | LaTeX source |
| `toy_example.py` | **Z₂ minimal instance** (§6): 11-cell complex, quotient S². Defective gap λ_min = 4 − 2√2 (closed form); purified spectrum {0, 6}, kernel = b₂ = 1. Includes unit tests T1–T4 that **fail if the intermediate projector is removed**, plus an automated non-equivariance detector. |
| `toy_example_z3.py` | **Z₃ minimal instance** (§6.4): same mechanism, cyclic group of order 3. Defective gap λ_min = 4 − 4√3/3; purified spectrum {0, 16/3}. Shows the phenomenon is independent of the group. |
| `rayleigh_check.py` | **Bound-saturation test** (Limitation 6, **executed**): one application of the defective matvec to the zero mode of the corrected Joyce run. Result: R_def = 0.5528 vs. plateau 0.5530 — **the bound saturates to four parts in 10⁴**; the plateau *is* the defect energy of the EH class. Requires the (not yet public) Joyce codebase to rerun. |
| `rayleigh_check_run.log` | Execution log of the saturation test (RTX 5090, f32): R_corr = 1.2×10⁻⁷ (sanity: x⋆ is the true zero mode), R_def = 0.5528, ratio plateau/R_def = 1.0004. |
| `stage4c_v3_mini_run.log` | Execution log, **defective** GPU run (RTX 5090, f32, W=4, nev=3): gates [X1]=[X2]=0.00e+00 pass, then 16 outers stalling at 0.5530 with decreasing residuals — `dim ker = 0 [FAIL]`. Source of Table 1 / Figure 1 (red). |
| `stage4c_v4_mini_run.log` | Execution log, **corrected** GPU run (same lattice, seed, and hyperparameters): 16 outers to 7.35×10⁻⁸, `dim ker = 1 [PASS]`, continuum edge 0.5609, 2783.1 s. Source of Table 1 / Figure 1 (green). |

## Verify in under five minutes

Requirements: Python 3 + NumPy (any recent version; verified on NumPy 2.x, f64).

```bash
python toy_example.py
python toy_example_z3.py
```

Expected output (Z₂):

```
DEFECTIVE  Pi d^T d Pi   eigenvalues  : [1.171573 6.828427]
PURIFIED  (Pi d^T Pi)(Pi d Pi) eigvals: [0. 6.]
unit tests T1-T4: PASS
```

Expected output (Z₃):

```
DEFECTIVE eigvals: [1.690599 6.309401]
PURIFIED  eigvals: [0.       5.333333]
closed forms verified: lambda_min = 4 - 4*sqrt(3)/3 ... purified = {0, 16/3}
```

Both scripts terminate with `AssertionError` if any claimed number fails —
in particular, if you edit out the intermediate projector `P_E`, test T1
fails immediately. Every number is also derivable by hand from an 8×3
(resp. 12×4) integer matrix; the derivations are in §6 of the note.

To see the failure mode live, delete the inner `P_E` from `A_pur` in either
script and rerun: the "purified" operator then reports b₂ = 0 for the
2-sphere, with a clean, convincing, and entirely false spectral gap.

## The large-scale instance (Joyce T⁷/Z₂³)

The two deposited logs document a controlled experiment on the minimal
Joyce model (L=8, 1 orbit, 44M bulk dof): identical hardware, precision,
slab width, tile size, and spectral bounds — the only change between the
runs is the placement of the projector inside the matvec. The defective
run passed the exact integrity gates ([X1] integer cocycle, [X2]
adjunction, both 0.00e+00) and still missed the kernel: the gates protect
the quotient complex property, not the spectral computation.

The full Joyce codebase (matrix-free architecture, slab pipeline, CheFSI
with host deflation) will be released with a companion paper; until then,
the large-scale numbers are documented by the logs but independently
verifiable only through the minimal examples — see §8 (Limitations) of the
note, which states exactly what is and is not established.

`rayleigh_check.py` closes the causal loop quantitatively: the Rayleigh
quotient of the defective operator at the true zero mode equals the
measured plateau to 0.04% (0.5528 vs. 0.5530, `rayleigh_check_run.log`).
Unlike the two minimal examples — where continuum mixing gives strict
inequality against the bound of Proposition 4.1 — in the Joyce model the
bound saturates: the spurious eigenvalue is, numerically, exactly the
defect energy of the Eguchi–Hanson harmonic class. The analytic closed
form of 0.5528 from the coupling data remains the one open question
(Limitation 6 of the note).

## The one-line takeaway for practitioners

If any operator in your equivariant pipeline is not exactly equivariant on
the cover (couplings, constraints, transfer operators), projecting at input
and output is **not enough**: purify every intermediate degree, derive
∂²_eff = 0 from an exact gate on the *projected* composite, and run the
detector — on a random invariant cochain x, a positive gap
‖∂Πx‖² − ‖Π∂Πx‖² > 0 means your spectrum is contaminated by defect energy.

## Citing

> F. O. Saucedo Moreno, *Diagnosing a Reproducible Spectral Plateau: Why
> Equivariant Projection at Input and Output Is Insufficient in Matrix-Free
> Hodge Laplacians on Quotient Complexes*, Zenodo (2026).
> doi:10.5281/zenodo.20671085

## License

Code (`*.py`): MIT. Text and figures (`plateau_note.*`): CC BY 4.0.
