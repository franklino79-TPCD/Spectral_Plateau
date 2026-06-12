"""
Minimal reproducible example of the spectral-plateau phenomenon.

Construction
------------
Cover: two disjoint 4-cycles, copies A and B, each filled with one square
face (f_A, f_B). Gamma = Z_2 swaps the copies. One extra "patch" 2-cell p
is coupled to the cover by a REPRESENTATIVE-CELL scatter: its boundary is
written entirely into copy A (the representative), i.e. d2(p) = z_A, where
z_A is the oriented edge cycle of copy A.

Quotient topology: a 4-cycle with TWO 2-cells attached along it -> S^2,
hence b_2(quotient) = 1.

The invariant harmonic candidate is x* = f_A + f_B - 2p:
    d2(x*) = z_A + z_B - 2 z_A = z_B - z_A   (nonzero on the cover)
    P d2(x*) = 0                              (zero in the quotient)
So x* satisfies the quotient cocycle condition but NOT the cover condition.

Defective Laplacian (projector only at input/output):
    A_def = Pi d2^T d2 Pi          -> kernel demands d2 Pi x = 0 on cover
Purified Laplacian (projector at the intermediate degree as well):
    A_pur = (Pi d2^T Pi)(Pi d2 Pi) -> kernel demands Pi d2 Pi x = 0

Expected output:
    lambda_min(A_def)  > 0   (the defect energy: a clean spurious gap)
    lambda_min(A_pur)  = 0   with multiplicity exactly 1 = b_2
"""
import numpy as np

# ----- cover: edges of two 4-cycles (8 edges), faces f_A, f_B, patch p -----
nE = 8                                   # degree-1 dofs (edge cochains)
zA = np.zeros(nE); zA[0:4] = 1.0         # oriented cycle of copy A
zB = np.zeros(nE); zB[4:8] = 1.0         # oriented cycle of copy B

# degree-2 dofs: [f_A, f_B, p]
d2 = np.column_stack([zA, zB, zA])       # note: column of p is the
                                         # REPRESENTATIVE-CELL scatter -> z_A

# ----- Z2 action: swap copies; patch p is fixed --------------------------
S_E = np.zeros((nE, nE))                 # swap on edges
S_E[0:4, 4:8] = np.eye(4); S_E[4:8, 0:4] = np.eye(4)
P_E = 0.5 * (np.eye(nE) + S_E)           # equivariant projector, degree 1

S_F = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], float)  # swap f_A <-> f_B
P_F = 0.5 * (np.eye(3) + S_F)            # equivariant projector, degree 2

# ----- the two operators ---------------------------------------------------
A_def = P_F @ d2.T @ d2 @ P_F                     # defective: no middle Pi
A_pur = (P_F @ d2.T @ P_E) @ (P_E @ d2 @ P_F)     # purified: middle Pi

def spectrum_on_invariant(A, P):
    """eigenvalues of A restricted to im(P) (orthonormal eigenbasis of P)."""
    w, V = np.linalg.eigh(P)             # P symmetric: eigvals in {0, 1}
    Q = V[:, w > 0.5]                    # orthonormal basis of im(P)
    return np.linalg.eigvalsh(Q.T @ A @ Q)

ev_def = spectrum_on_invariant(A_def, P_F)
ev_pur = spectrum_on_invariant(A_pur, P_F)

# ----- the predicted plateau value (defect energy on the candidate) -------
xstar = np.array([1.0, 1.0, -2.0]); xstar /= np.linalg.norm(xstar)
defect = (np.eye(nE) - P_E) @ d2 @ xstar
ray_q  = float(defect @ defect + (P_E @ d2 @ xstar) @ (P_E @ d2 @ xstar))

print("invariant degree-2 subspace dimension :", np.linalg.matrix_rank(P_F))
print("quotient cocycle check  ||P d2 x*||   : %.3e" %
      np.linalg.norm(P_E @ d2 @ xstar))
print("cover defect            ||(1-P)d2 x*||: %.6f" % np.linalg.norm(defect))
print()
print("DEFECTIVE  Pi d^T d Pi   eigenvalues  :", np.round(ev_def, 6))
print("PURIFIED  (Pi d^T Pi)(Pi d Pi) eigvals:", np.round(ev_pur, 6))
print()
print("lambda_min defective = %.6f  (spurious gap; Rayleigh of x* = %.6f)"
      % (ev_def[0], ray_q))
print("lambda_min purified  = %.2e  -> dim ker = %d = b_2(S^2) "
      % (ev_pur[0], int(np.sum(ev_pur < 1e-12))))

# =====================================================================
# UNIT TESTS — these FAIL if the intermediate projector is removed.
# Run:  python toy_example.py   (silent success; AssertionError on fail)
# =====================================================================

# T1: the purified operator must have kernel of dimension exactly b_2 = 1
assert np.sum(ev_pur < 1e-12) == 1, \
    "T1 FAIL: purified kernel dim != 1 (was the middle projector removed?)"

# T2: the defective operator must show the spurious gap, in closed form
assert abs(ev_def[0] - (4 - 2*np.sqrt(2))) < 1e-9, \
    "T2 FAIL: defective lambda_min != 4 - 2*sqrt(2)"

# T3: Rayleigh bound of Proposition 4.1: lambda_min <= defect energy of x*
assert ev_def[0] <= ray_q + 1e-12, \
    "T3 FAIL: variational upper bound violated"

# T4: automated non-equivariance detector for ANY operator chain.
#     On a random invariant cochain x, compare ||d Pi x|| vs ||Pi_1 d Pi x||:
#     a strictly positive gap reveals a non-equivariant constituent whose
#     defect will contaminate the spectrum unless purified mid-chain.
rng = np.random.default_rng(0)
x = P_F @ rng.standard_normal(3)         # random invariant degree-2 cochain
gap = np.linalg.norm(d2 @ x)**2 - np.linalg.norm(P_E @ d2 @ x)**2
assert gap > 1e-12, \
    "T4: chain is exactly equivariant; mid-chain purification unnecessary"
print("\nunit tests T1-T4: PASS  (defect-energy gap on random invariant "
      "cochain = %.6f > 0: non-equivariant constituent detected)" % gap)
