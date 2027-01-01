"""The premise of the perpendicular reduction (#214).

The third unknown is the coefficient of ``B_0`` in the basis
``(e_rho, e_theta, B_0)``, so a displacement with only the third unknown is
parallel to ``B_0``. It is not ``xi . b``, which also contains the other two.
With the adiabatic index ``Gamma = 0`` (``AssemblyConfig.gamma``, not the growth
rate ``gamma``) the potential energy does not depend on it: it enters the
operator only through the compressibility term and the penalty. So, without a
penalty,

* the operator vanishes on every displacement that has only the third unknown,
  and the largest ``gamma^2`` of the full problem is that of the problem reduced
  to ``(xi^rho, upsilon)`` with the kinetic energy minimized over the third
  unknown (the Schur complement of the mass blocks);
* the compressible ``gamma^2`` and the gauge ``xi^zeta = 0`` are both below it,
  with the same sign.

Nothing here implements the reduction. The tests check the claim it rests on,
on the shipped QH case (24x12x8, no penalty, ``gamma^2 = 1.34e-4`` at
``Gamma = 5/3``), which is unstable.
"""

import numpy as np
import pytest
from conftest import fixture_basis
from scipy.sparse.linalg import eigsh

from agnimhd.assemble import assemble_dense, matfree_operator, whitened_vector
from agnimhd.backend import jnp
from agnimhd.config import AssemblyConfig

GAMMA0 = AssemblyConfig(gamma=0.0)


def _diffmat(eq, family):
    return fixture_basis(eq.resolution).nodes_and_diffmat(eq.NFP, family=family)[1]


def _parallel_images(op):
    """The whitened images of the displacements with only the third unknown.

    One column per node, ``(n_keep, n_total)``: the image of ``e_zeta`` at node
    ``l`` is supported on node ``l`` alone, since the whitening is node-local.
    """
    n = op["n_total"]
    Linv_DT = np.asarray(op["Linv_DT"])
    scale = np.asarray(op["diagBsqinv"])
    x = np.linalg.inv(Linv_DT)[:, :, 2] / scale[:, 2:3]  # (n_total, 3)
    Z = np.zeros((3 * n, n), dtype=x.dtype)
    nodes = np.arange(n)
    for c in range(3):
        Z[c * n + nodes, nodes] = x[:, c]
    Z = Z[np.asarray(op["keep"])]
    # the same map as the public helper, on one node
    u = jnp.zeros((n, 3)).at[n // 2, 2].set(1.0)
    np.testing.assert_allclose(Z[:, n // 2], np.asarray(whitened_vector(op, u)))
    return Z


def _gamma2(A):
    """The largest ``gamma^2``, minus the smallest eigenvalue of ``A``."""
    H = 0.5 * (A + A.conj().T)
    w, _ = eigsh(H, k=1, sigma=-1e-1, which="LM", tol=1e-10)
    return -float(w[0])


@pytest.mark.slow
@pytest.mark.parametrize("family", [0, 1])
def test_operator_vanishes_on_the_parallel_displacement_at_zero_adiabatic_index(
    eq_data, family
):
    """``A Z = 0`` and ``Z^H A = 0`` at ``Gamma = 0``, for a real and a complex
    family. At ``Gamma = 5/3`` they are not, so the test can see the term."""
    diffmat = _diffmat(eq_data, family)
    op = matfree_operator(eq_data, diffmat, GAMMA0)
    Z = _parallel_images(op)
    Z = Z / np.linalg.norm(Z, axis=0)

    def leak(config):
        A = np.asarray(assemble_dense(eq_data, diffmat, config)["A"])
        scale = np.max(np.abs(A))
        # the 1e-14 diagonal shift of the assembly is the only allowed part
        right = np.max(np.abs(A @ Z - 1e-14 * Z)) / scale
        left = np.max(np.abs(Z.conj().T @ A - 1e-14 * Z.conj().T)) / scale
        return right, left

    right, left = leak(GAMMA0)
    print(f"family {family}, Gamma = 0: |A Z| {right:.1e}, |Z^H A| {left:.1e}")
    assert right < 1e-10 and left < 1e-10

    right, left = leak(GAMMA0.replace(gamma=5.0 / 3.0))
    print(f"family {family}, Gamma = 5/3: |A Z| {right:.1e}, |Z^H A| {left:.1e}")
    assert right > 1e-6 and left > 1e-6


@pytest.mark.slow
def test_reduced_gamma2_bounds_the_compressible_and_the_gauge_ones(eq_data, dense):
    """``gamma^2`` of the Schur reduction equals the full one at ``Gamma = 0``
    and bounds the full one at ``Gamma = 5/3`` and the gauge ``xi^zeta = 0``
    from above. All three are positive on this unstable case."""
    diffmat = _diffmat(eq_data, 0)
    op = matfree_operator(eq_data, diffmat, GAMMA0)
    keep = np.asarray(op["keep"])
    A0 = np.asarray(assemble_dense(eq_data, diffmat, GAMMA0)["A"])

    # Schur: the complement of the parallel images, orthonormal. Its kinetic
    # energy is the one minimized over the third unknown at every node.
    Z = _parallel_images(op)
    Q, _ = np.linalg.qr(Z, mode="complete")
    N = Q[:, Z.shape[1] :]
    g_schur = _gamma2(N.conj().T @ A0 @ N)
    g_zero = _gamma2(A0)

    # Gauge: the whitening is v = L^T xi with L lower triangular, so its third
    # component is L_33 xi^zeta, and xi^zeta = 0 removes it alone.
    perp = keep // op["n_total"] < 2
    g_gauge = _gamma2(A0[np.ix_(perp, perp)])

    g_full = _gamma2(np.asarray(dense["A"]))
    print(
        f"gamma^2: full (Gamma 5/3) {g_full:.6e}, full (Gamma 0) {g_zero:.6e}, "
        f"schur {g_schur:.6e}, gauge {g_gauge:.6e}"
    )
    # eigsh at tol 1e-10 on the shift-inverted operator (sigma = -0.1) gives
    # gamma^2 to about 1e-11, 5e-8 relative here: measured 5.6e-9 apart in CI
    rel = 1e-7
    assert g_schur == pytest.approx(g_zero, rel=rel)
    assert 0.0 < g_full <= g_schur * (1 + rel)
    assert 0.0 < g_gauge <= g_schur * (1 + rel)
