"""
Second minimal instance of the spectral-plateau phenomenon: Gamma = Z_3.

Same mechanism as toy_example.py (Z_2), different group: three disjoint
oriented 4-cycles A, B, C, each filled by one square face f_A, f_B, f_C;
Z_3 permutes the copies cyclically; one patch 2-cell p (fixed by Gamma)
is coupled by a REPRESENTATIVE-CELL scatter, d2(p) = z_A.

Quotient: one 4-cycle with two 2-cells attached -> S^2, so b_2 = 1.
Invariant degree-2 subspace: span{f_A+f_B+f_C, p}  (dim 2).
Harmonic candidate: x* = f_A+f_B+f_C - 3p:
    d2 x* = z_B + z_C - 2 z_A  (nonzero on cover),  P d2 x* = 0.

Closed forms (derived by hand, verified below):
    defective lambda_min = 4 - 4*sqrt(3)/3 ~ 1.690599   (spurious gap)
    purified  spectrum   = {0, 16/3}                    (dim ker = 1 = b_2)

Together with the Z_2 instance, this shows the mechanism is independent
of the group: only the non-equivariance of the coupling matters.
"""
import numpy as np

nE = 12                                   # 3 copies x 4 edges
z = [np.zeros(nE) for _ in range(3)]
for c in range(3):
    z[c][4*c:4*c+4] = 1.0                 # oriented cycle of copy c

# degree-2 dofs: [f_A, f_B, f_C, p];  p's column = rep-cell scatter -> z_A
d2 = np.column_stack([z[0], z[1], z[2], z[0]])

# Z3 cyclic shift on edges (A->B->C->A) and on faces
S_E = np.zeros((nE, nE))
for c in range(3):
    S_E[4*((c+1) % 3):4*((c+1) % 3)+4, 4*c:4*c+4] = np.eye(4)
P_E = (np.eye(nE) + S_E + S_E @ S_E) / 3.0          # projector, degree 1

S_F = np.zeros((4, 4))
S_F[1, 0] = S_F[2, 1] = S_F[0, 2] = 1.0; S_F[3, 3] = 1.0
P_F = (np.eye(4) + S_F + S_F @ S_F) / 3.0           # projector, degree 2

A_def = P_F @ d2.T @ d2 @ P_F                       # no middle projector
A_pur = (P_F @ d2.T @ P_E) @ (P_E @ d2 @ P_F)       # middle projector

def spec(A, P):
    w, V = np.linalg.eigh(P)
    Q = V[:, w > 0.5]
    return np.linalg.eigvalsh(Q.T @ A @ Q)

ev_def, ev_pur = spec(A_def, P_F), spec(A_pur, P_F)
xs = np.array([1.0, 1.0, 1.0, -3.0]); xs /= np.linalg.norm(xs)

print("Z3 instance — invariant degree-2 dim:", np.linalg.matrix_rank(P_F))
print("quotient cocycle ||P d2 x*||  : %.3e" % np.linalg.norm(P_E @ d2 @ xs))
print("cover defect    ||(1-P)d2 x*||: %.6f" %
      np.linalg.norm((np.eye(nE) - P_E) @ d2 @ xs))
print("DEFECTIVE eigvals:", np.round(ev_def, 6))
print("PURIFIED  eigvals:", np.round(ev_pur, 6))

# closed-form checks
assert abs(ev_def[0] - (4 - 4*np.sqrt(3)/3)) < 1e-9, "lambda_min != 4-4*sqrt(3)/3"
assert np.sum(ev_pur < 1e-12) == 1, "purified kernel dim != 1 = b2(S^2)"
assert abs(ev_pur[-1] - 16/3) < 1e-9, "purified top eigenvalue != 16/3"
ray = float((d2 @ xs) @ (d2 @ xs))                  # Rayleigh bound, Prop 4.1
assert ev_def[0] <= ray + 1e-12
print("closed forms verified: lambda_min = 4 - 4*sqrt(3)/3 = %.6f <= "
      "Rayleigh(x*) = %.6f;  purified = {0, 16/3}" % (ev_def[0], ray))
