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
from conftest import build_diffmat, fixture_basis, on_fewer_angles
from scipy.sparse.linalg import eigsh
from test_anisotropy import _cylinder
from test_cli import EIGSH, FIXTURE_NODES, PERIOD_FIXTURE, _run
from test_free_boundary import _phi
from test_objective import a_map

from agnimhd import eigenpair, growth_rate
from agnimhd.assemble import (
    assemble_dense,
    keep_indices,
    matfree_operator,
    whitened_vector,
)
from agnimhd.backend import jax, jnp
from agnimhd.config import AssemblyConfig, SolverConfig
from agnimhd.symmetry import parity_basis

GAMMA0 = AssemblyConfig(gamma=0.0)
PERP = {m: GAMMA0.replace(perpendicular=True, perp_mass=m) for m in ("schur", "gauge")}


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


# ---------------------------------------------------------------------------
# The reduction itself, ``AssemblyConfig(perpendicular=True)`` (#214, phase 1).
# Most tests use the shipped case on 6 x 4 angles: the claims are algebraic and
# hold at any resolution.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small(eq_data):
    """The shipped case on 6 x 4 angles."""
    eq = on_fewer_angles(eq_data, theta_step=2, zeta=slice(None, None, 2))
    return eq, build_diffmat(eq)


def _dense(eq, diffmat, config):
    return np.asarray(assemble_dense(eq, diffmat, config)["A"])


def _sym(A):
    return 0.5 * (A + A.conj().T)


def _schur_spectrum_check(A0, As, n_total):
    """The spectrum at ``Gamma = 0`` is the Schur one plus one null direction per
    node, along ``B_0``, at the assembly's ``1e-14`` diagonal shift."""
    w_full = np.linalg.eigvalsh(_sym(A0))
    w_s = np.linalg.eigvalsh(_sym(As))
    expected = np.sort(np.concatenate([w_s, np.full(n_total, 1e-14)]))
    scale = np.max(np.abs(w_full))
    np.testing.assert_allclose(w_full, expected, rtol=0, atol=1e-10 * scale)
    return w_s, scale


@pytest.mark.parametrize("free_boundary", [False, True])
def test_keep_indices_drops_the_third_unknown_on_every_shell(free_boundary):
    """``perpendicular`` keeps the first two components of the full mask."""
    n_rho, n_theta, n_zeta = 5, 4, 3
    n_total, n_shell = n_rho * n_theta * n_zeta, n_theta * n_zeta
    full = keep_indices(n_rho, n_theta, n_zeta, free_boundary)
    keep = keep_indices(n_rho, n_theta, n_zeta, free_boundary, perpendicular=True)
    assert keep.size == 2 * n_total - (1 if free_boundary else 2) * n_shell
    np.testing.assert_array_equal(keep, full[full < 2 * n_total])


@pytest.mark.parametrize("family", [0, 1])
def test_gauge_is_the_full_matrix_without_the_third_unknown(small, family):
    """The whitening is lower triangular, so removing the third whitened
    component is ``xi^zeta = 0`` and the gauge matrix is the full ``Gamma = 0``
    matrix without those rows and columns."""
    eq, _ = small
    diffmat = _diffmat(eq, family)
    A0 = _dense(eq, diffmat, GAMMA0)
    keep = keep_indices(*eq.resolution)
    perp = keep // int(np.prod(eq.resolution)) < 2
    A_gauge = _dense(eq, diffmat, PERP["gauge"])
    np.testing.assert_allclose(
        A_gauge, A0[np.ix_(perp, perp)], rtol=0, atol=1e-12 * np.max(np.abs(A0))
    )


@pytest.mark.parametrize("family", [0, 1])
def test_schur_spectrum_is_the_full_one_without_the_null_space(small, family):
    """The Schur matrix holds the full ``Gamma = 0`` spectrum without the ``N``
    null directions, and equals, up to a rotation, the premise's construction
    above (the complement of the images of ``B_0``)."""
    eq, _ = small
    diffmat = _diffmat(eq, family)
    op = matfree_operator(eq, diffmat, GAMMA0)
    A0 = _dense(eq, diffmat, GAMMA0)
    w_s, scale = _schur_spectrum_check(
        A0, _dense(eq, diffmat, PERP["schur"]), op["n_total"]
    )
    Z = _parallel_images(op)
    Q, _ = np.linalg.qr(Z, mode="complete")
    N = Q[:, Z.shape[1] :]
    w_premise = np.linalg.eigvalsh(_sym(N.conj().T @ A0 @ N))
    np.testing.assert_allclose(w_premise, w_s, rtol=0, atol=1e-10 * scale)


@pytest.mark.parametrize("perp_mass", ["schur", "gauge"])
@pytest.mark.parametrize("family", [0, 1])
def test_dense_equals_matrix_free(small, family, perp_mass):
    """The dense reduced matrix and the matrix-free one, column by column."""
    eq, _ = small
    diffmat = _diffmat(eq, family)
    config = PERP[perp_mass]
    A = _dense(eq, diffmat, config)
    op = matfree_operator(eq, diffmat, config)
    n_shell = eq.n_theta * eq.n_zeta
    assert A.shape[0] == op["n_keep"] == 2 * op["n_total"] - 2 * n_shell
    for j in np.random.default_rng(0).choice(op["n_keep"], 8, replace=False):
        e = jnp.zeros(op["n_keep"], dtype=A.dtype).at[j].set(1.0)
        err = np.max(np.abs(np.asarray(op["Ax"](e)) - A[:, j]))
        assert err < 1e-12 * np.max(np.abs(A[:, j]))


def test_parity_blocks_hold_the_perpendicular_spectrum(small):
    """The even and odd blocks of the reduced matrix hold its whole spectrum."""
    eq, diffmat = small
    A = _sym(_dense(eq, diffmat, PERP["schur"]))
    w = np.linalg.eigvalsh(A)
    blocks = [
        np.linalg.eigvalsh(
            _sym(
                np.asarray(
                    parity_basis(*eq.resolution, p, perpendicular=True).reduce_matrix(A)
                )
            )
        )
        for p in ("even", "odd")
    ]
    np.testing.assert_allclose(
        np.sort(np.concatenate(blocks)), w, rtol=0, atol=1e-10 * np.max(np.abs(w))
    )


def test_free_boundary_schur_spectrum(small):
    """With a vacuum response (synthetic, positive definite) the reduction is
    the same: the vacuum term acts on ``xi^rho`` alone."""
    eq, diffmat = small
    eq = eq.replace(phi_matrix=_phi(eq.n_theta * eq.n_zeta))
    A0 = _dense(eq, diffmat, GAMMA0)
    As = _dense(eq, diffmat, PERP["schur"])
    n_total, n_shell = int(np.prod(eq.resolution)), eq.n_theta * eq.n_zeta
    assert As.shape[0] == 2 * n_total - n_shell
    _schur_spectrum_check(A0, As, n_total)


def test_perpendicular_is_refused_where_it_does_not_apply():
    """A nonzero adiabatic index, an unknown mass and anisotropic pressure."""
    with pytest.raises(ValueError, match="gamma=0.0"):
        AssemblyConfig(perpendicular=True)
    with pytest.raises(ValueError, match="perp_mass"):
        AssemblyConfig(gamma=0.0, perp_mass="x")
    eq, diffmat, _, _ = _cylinder()
    for build in (assemble_dense, matfree_operator):
        with pytest.raises(NotImplementedError, match="anisotropic"):
            build(eq, diffmat, PERP["schur"])


def test_cli_labels_the_perpendicular_result(capsys):
    """``agnimhd solve --perpendicular`` sets the adiabatic index to zero and
    says the result is a sign test."""
    out, _ = _run(
        capsys,
        [
            "solve",
            str(PERIOD_FIXTURE),
            *FIXTURE_NODES,
            *EIGSH,
            "--family",
            "2",
            "--perpendicular",
        ],
    )
    assert "UNSTABLE" in out
    assert "a sign test" in out


@pytest.mark.slow
def test_perpendicular_gradient_matches_finite_differences(eq_data, diffmat):
    """The Hellmann-Feynman gradient of the reduced ``gamma^2`` in ``a``, against
    a central difference at the step of ``test_objective``'s test."""
    config = PERP["schur"]
    h, a0 = 1e-7, float(eq_data.a)

    def lam_at(a):
        return float(growth_rate(eq_data.replace(a=a), diffmat, config))

    fd = (lam_at(a0 * (1 + h)) - lam_at(a0 * (1 - h))) / (2 * h * a0)
    analytic = float(
        jax.grad(growth_rate)(
            {"a": a0}, diffmat, config, equilibrium_map=a_map(eq_data)
        )["a"]
    )
    assert np.sign(analytic) == np.sign(fd)
    assert abs(analytic - fd) < 0.02 * abs(fd), f"analytic {analytic}, fd {fd}"


@pytest.mark.slow
def test_jd_matches_the_dense_perpendicular_eigenpair(eq_data):
    """JD with its coarse level gives the dense reduced ``gamma^2`` and a
    residual below ``jd_tol``: the mode preconditioner, ``represented_shells``
    and the transfers take the two-component mask."""
    basis = fixture_basis(eq_data.resolution, mpol=5, ntor=1)
    diffmat = basis.nodes_and_diffmat(eq_data.NFP, 0)[1]
    coarse = basis.coarse_level(
        on_fewer_angles(eq_data, 1, zeta=slice(None, None, 2)), 0
    )
    config = PERP["schur"]
    dense = SolverConfig(sigma=1.3 * float(growth_rate(eq_data, diffmat, config)))
    gamma2, _, _ = eigenpair(eq_data, diffmat, config, dense)
    jd = dense.replace(eigensolver="jd", jd_tol=1e-4, jd_theta_tol=0.0, jd_outer=500)
    gamma2_jd, _, resid = eigenpair(eq_data, diffmat, config, jd, coarse=coarse)
    assert float(gamma2) > 0.0
    assert float(gamma2_jd) == pytest.approx(float(gamma2), rel=1e-8)
    assert float(resid) <= jd.jd_tol, f"eigen-residual {float(resid):.3e}"
