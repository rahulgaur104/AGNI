"""Tests for the opt-in ``direct_bfkk`` isotropic energy formulation.

Core tests use committed fixtures under ``tests/data/`` (no DESC required).
"""

import numpy as np
import pytest
from conftest import build_diffmat, fixture_basis, on_fewer_angles
from scipy.constants import mu_0

from agnimhd import (
    AssemblyConfig,
    Basis,
    EquilibriumData,
    SolverConfig,
    eigenpair,
)
from agnimhd.assemble import (
    assemble_dense,
    assemble_rows,
    finish_ring_block,
    keep_indices,
    matfree_operator,
    whitened_vector,
)
from agnimhd.backend import jnp
from agnimhd.basis import DiffMat, fourier_diffmat, zernike_fourier_diffmat
from agnimhd.quadrature import zernike_nodes_weights
from agnimhd.solvers import build_ring_blocks, ring_index_maps, ring_nodes


def _synthetic_phi(n_shell, seed=0):
    """Positive-definite synthetic vacuum matrix with a 10% non-self-adjoint part."""
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((n_shell, n_shell)) / np.sqrt(n_shell)
    K = rng.standard_normal((n_shell, n_shell)) / np.sqrt(n_shell)
    return G @ G.T + 0.1 * (K - K.T)


def _raw_form(op, xi):
    """Unwhitened quadratic form ``xi^H A_raw xi`` from a whitened matrix-free op."""
    n = op["n_total"]
    xi_n = jnp.asarray(xi).reshape(3, n).T / op["diagBsqinv"]
    x = jnp.linalg.solve(op["Linv_DT"], xi_n[..., None])[..., 0]
    x = x.T.reshape(-1)
    return float(jnp.real(jnp.vdot(x, op["Ax_full"](x))))


@pytest.fixture(scope="module")
def small_eq(eq_data):
    """Shipped QH equilibrium subsampled to 24 x 6 x 4 (outer node at rho = 1)."""
    eq = on_fewer_angles(eq_data, theta_step=2, zeta=slice(None, None, 2))
    return eq, build_diffmat(eq)


def test_formulation_validation():
    """AssemblyConfig accepts only 'rearranged' and 'direct_bfkk'."""
    assert AssemblyConfig().formulation == "rearranged"
    assert AssemblyConfig(formulation="direct_bfkk").formulation == "direct_bfkk"
    with pytest.raises(ValueError, match="formulation"):
        AssemblyConfig(formulation="invalid")


def test_direct_current_pair_validation_catches_nan(small_eq, tmp_path):
    """Standalone (J_sup_rho, J_sup_theta) validates finiteness and round-trips."""
    eq, _ = small_eq
    n = eq.n_nodes
    J_r = np.zeros(n)
    J_t = np.asarray(eq.iota) * np.asarray(eq.J_sup_zeta) + np.asarray(
        eq.p_r
    ) / np.asarray(eq.psi_r)

    eq_ok = eq.replace(J_sup_rho=J_r, J_sup_theta=J_t)
    assert not eq_ok.anisotropic
    eq_ok.validate()
    back = EquilibriumData.load(eq_ok.save(tmp_path / "bfkk_j.npz"))
    np.testing.assert_array_equal(np.asarray(back.J_sup_rho), J_r)
    np.testing.assert_array_equal(np.asarray(back.J_sup_theta), J_t)

    bad_r = J_r.copy()
    bad_r[0] = np.nan
    with pytest.raises(ValueError, match="J_sup_rho.*non-finite"):
        eq.replace(J_sup_rho=bad_r, J_sup_theta=J_t).validate()

    bad_t = J_t.copy()
    bad_t[-1] = np.inf
    with pytest.raises(ValueError, match="J_sup_theta.*non-finite"):
        eq.replace(J_sup_rho=J_r, J_sup_theta=bad_t).validate()

    # Supplying only one of the pair is still rejected.
    with pytest.raises(ValueError, match="supplied together"):
        eq.replace(J_sup_rho=J_r).validate()


def test_direct_bfkk_zero_gamma_preserves_perpendicular_spectrum(period_case):
    """Field-aligned motion must neither drive nor couple to a growing mode."""
    eq, _ = period_case
    # An imperfect current makes the cancellation fail on the original operator.
    eq = eq.replace(
        J_sup_rho=jnp.zeros(eq.n_nodes),
        J_sup_theta=eq.iota * eq.J_sup_zeta + 1.01 * eq.p_r / eq.psi_r,
    )
    dm = fixture_basis(eq.resolution).nodes_and_diffmat(eq.NFP, family=1)[1]
    cfg = AssemblyConfig(gamma=0.0, formulation="direct_bfkk")
    op = matfree_operator(eq, dm, cfg)

    # One independent parallel direction per node. In whitened coordinates
    # the kinetic inner product is Euclidean, including at pinned boundaries.
    z = whitened_vector(op, jnp.zeros((eq.n_nodes, 3)).at[:, 2].set(1.0))
    Z = np.eye(eq.n_nodes)[np.asarray(op["keep"]) % eq.n_nodes] * np.asarray(z)[:, None]
    Z /= np.linalg.norm(Z, axis=0)
    P = np.eye(op["n_keep"]) - Z @ Z.T

    # Positive-gamma energy is affine in gamma. Extrapolate to zero to
    # recover the unprojected operator independently of the new code path.
    def matrix(gamma):
        return np.asarray(assemble_dense(eq, dm, cfg.replace(gamma=gamma))["A"])

    raw = 2 * matrix(1.0) - matrix(2.0)
    assert np.linalg.norm(raw @ Z) > 1e-6
    expected = P @ raw @ P + 1e-14 * (Z @ Z.T)
    assert np.linalg.eigvalsh(expected)[0] < -1e-6
    actual = matrix(0.0)
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-11)

    # A parallel Rayleigh quotient alone misses off-diagonal coupling.
    v = Z @ np.exp(1j * np.arange(eq.n_nodes))
    np.testing.assert_allclose(op["Ax"](jnp.asarray(v)), 1e-14 * v, atol=1e-10)


def test_direct_bfkk_gamma_positive_uses_conservative_divergence_on_zernike():
    """On a Zernike grid, ``direct_bfkk`` compressibility matches exact conservative
    ``gamma * int p0 |div xi|^2 dV`` (no expanded-product-rule error)."""
    n_rho, n_theta, n_zeta = 6, 8, 4
    rho, w_rho, theta, w_theta = zernike_nodes_weights(n_rho, n_theta)
    D_rho, D_theta = zernike_fourier_diffmat(
        rho, theta, L=6, M=3, spectral_indexing="ansi"
    )
    D_zeta, W_zeta = fourier_diffmat(n_zeta)
    dm = DiffMat(
        D_rho=D_rho,
        W_rho=w_rho,
        D_theta=D_theta,
        W_theta=w_theta,
        D_zeta=D_zeta,
        W_zeta=jnp.diagonal(W_zeta),
    )
    ze = 2 * np.pi * np.arange(n_zeta) / n_zeta
    R, T, Z = np.meshgrid(np.asarray(rho), np.asarray(theta), ze, indexing="ij")
    n = R.size
    one, zero = np.ones(n), np.zeros(n)
    B0, iota0, p0_norm, Lz = 1.0, 0.4, 0.25, 1.0
    # Straight helical cylinder with uniform B_z = B0, B_theta = iota0 * B0 * rho / Lz
    # (uniform pressure p0 -> p_r = 0, J_zeta = 2 iota0 B0 / (mu0 Lz)).
    J_zeta = 2.0 * iota0 * B0 / (mu_0 * Lz) * one
    eq = EquilibriumData(
        n_rho=n_rho,
        n_theta=n_theta,
        n_zeta=n_zeta,
        a=1.0,
        g_rr=one,
        g_rv=zero,
        g_rp=zero,
        g_vv=(R**2).ravel(),
        g_vp=zero,
        g_pp=Lz**2 * one,
        g_sup_rr=one,
        sqrtg=(R * Lz).ravel(),
        sqrtg_r=Lz * one,
        sqrtg_v=zero,
        sqrtg_p=zero,
        J_sup_zeta=J_zeta,
        abs_J=np.abs(J_zeta) * Lz,
        iota=iota0 * one,
        psi_r=(B0 * R).ravel(),
        psi_rr=B0 * one,
        p=p0_norm * B0**2 / mu_0 * one,
        p_r=zero,
        finite_n_instability_drive=zero,
        J_sup_rho=zero,
        J_sup_theta=iota0 * J_zeta,
    )
    cfg0 = AssemblyConfig(gamma=0.0, formulation="direct_bfkk")
    cfg1 = AssemblyConfig(gamma=5.0 / 3.0, formulation="direct_bfkk")
    op0 = matfree_operator(eq, dm, cfg0)
    op1 = matfree_operator(eq, dm, cfg1)
    # Pure radial expansion X^rho = psi' * xi^rho = rho (so xi^rho = 1):
    # div xi = (1/rho) d(rho^2)/drho = 2 exactly everywhere.
    # Conservative d_r(sqrtg * Xr)/sqrtg reproduces div = 2 to roundoff on Zernike;
    # the old expanded C_rho had 0.671 max error on this exact grid.
    xi = np.stack([np.ones_like(R), np.zeros_like(R), np.zeros_like(R)])
    got_comp = _raw_form(op1, xi) - _raw_form(op0, xi)
    W_vol = np.asarray(np.kron(dm.w_rho, np.kron(dm.w_theta, dm.w_zeta))).reshape(
        R.shape
    ) * (R * Lz)
    want_comp = float(np.sum(W_vol * (5.0 / 3.0) * (p0_norm + 1e-12) * (2.0**2)))
    assert got_comp == pytest.approx(want_comp, rel=1e-11, abs=1e-12)

    # Dense and matfree agree identically at gamma = 5/3.
    A = np.asarray(assemble_dense(eq, dm, cfg1)["A"])
    np.testing.assert_allclose(A, A.T, rtol=1e-12, atol=1e-12)
    rng = np.random.default_rng(7)
    for j in rng.choice(op1["n_keep"], size=12, replace=False):
        e = jnp.zeros(op1["n_keep"]).at[j].set(1.0)
        np.testing.assert_allclose(
            np.asarray(op1["Ax"](e)),
            A[:, j],
            rtol=1e-11,
            atol=1e-11 * np.max(np.abs(A)),
        )


@pytest.mark.parametrize("free_boundary", [False, True], ids=["fixed", "free"])
@pytest.mark.parametrize("gamma", [0.0, 5.0 / 3.0], ids=["g0", "g53"])
def test_direct_bfkk_dense_matfree_rows_rings_match(small_eq, free_boundary, gamma):
    """Dense, matfree, assemble_rows, and ring blocks agree (fixed & free)."""
    eq, dm = small_eq
    if free_boundary:
        eq = eq.replace(phi_matrix=_synthetic_phi(eq.n_theta * eq.n_zeta, seed=3))
    cfg = AssemblyConfig(gamma=gamma, formulation="direct_bfkk")
    A = np.asarray(assemble_dense(eq, dm, cfg)["A"])
    scale = np.max(np.abs(A))
    assert np.all(np.isfinite(A))
    np.testing.assert_allclose(A, A.T, rtol=0, atol=1e-11 * scale)

    op = matfree_operator(eq, dm, cfg)
    rng = np.random.default_rng(11 + int(free_boundary))
    for j in rng.choice(op["n_keep"], size=12, replace=False):
        e = jnp.zeros(op["n_keep"]).at[j].set(1.0)
        assert np.max(np.abs(np.asarray(op["Ax"](e)) - A[:, j])) < 1e-11 * scale

    sample_rows = np.arange(0, A.shape[0], 17)
    rows = np.asarray(assemble_rows(eq, dm, cfg, sample_rows, batch=64))
    assert np.max(np.abs(rows - A[sample_rows])) < 1e-11 * scale

    res = eq.resolution
    if free_boundary:
        sel, pad, G = ring_index_maps(keep_indices(*res, True), res)
        blocks = build_ring_blocks(eq, dm, cfg, res, sel, pad, 0.0)
        for b in (0, len(G) // 2, len(G) - 1):
            idx = G[b]
            ok = idx >= 0
            sub = A[np.ix_(idx[ok], idx[ok])]
            assert (
                np.max(np.abs(np.asarray(blocks[b])[np.ix_(ok, ok)] - sub))
                < 1e-11 * scale
            )
    else:
        n_total = eq.n_nodes
        full_to_red = -np.ones(3 * n_total, dtype=np.int64)
        full_to_red[np.asarray(op["keep"])] = np.arange(op["n_keep"])
        nodes = ring_nodes(*res, res[0] // 2, 1)
        ring = assemble_dense(eq, dm, cfg, ring_nodes=nodes)
        blk = np.asarray(
            finish_ring_block(ring["A"], ring["Linv"], ring["au_diag"], nodes.size)
        )
        idx = full_to_red[np.concatenate([nodes, nodes + n_total, nodes + 2 * n_total])]
        sub = A[np.ix_(idx, idx)]
        assert np.max(np.abs(blk - sub)) < 1e-11 * scale


@pytest.mark.parametrize("gamma", [0.0, 5.0 / 3.0], ids=["g0", "g53"])
@pytest.mark.parametrize("family", [0, 1, None], ids=["family0", "family1", "axisym"])
def test_direct_bfkk_vector_dtypes(axisym_case, period_case, gamma, family):
    """Hermitian dtypes and real/complex actions match through both entries."""
    if family is None:
        eq, dm, _ = axisym_case
    else:
        eq, _ = period_case
        basis = fixture_basis(eq.resolution)
        dm = basis.nodes_and_diffmat(eq.NFP, family=family)[1]
    cfg = AssemblyConfig(axisym=family is None, gamma=gamma, formulation="direct_bfkk")
    A = np.asarray(assemble_dense(eq, dm, cfg)["A"])
    scale = np.max(np.abs(A))
    assert np.max(np.abs(A - A.conj().T)) < 1e-11 * scale
    assert np.iscomplexobj(A) == (family != 0)
    op = matfree_operator(eq, dm, cfg)
    rng = np.random.default_rng(37)
    x = rng.standard_normal(op["n_keep"])
    if family != 0:
        assert np.max(np.abs((A @ x).imag)) > 1e-6
    for v in (x, x + 1j * rng.standard_normal(x.size)):
        expected = A @ v
        actual = np.asarray(op["Ax"](jnp.asarray(v)))
        assert np.max(np.abs(actual - expected)) < 1e-11 * scale
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-11)
        full = jnp.zeros(3 * eq.n_nodes, dtype=v.dtype).at[op["keep"]].set(v)
        actual_full = np.asarray(op["Ax_full"](full))[np.asarray(op["keep"])]
        assert np.max(np.abs(actual_full - expected)) < 1e-11 * scale
        np.testing.assert_allclose(actual_full, expected, atol=1e-9, rtol=1e-11)


def test_direct_bfkk_parity_blocks_match_full(period_case):
    """Parity block eigenvalues agree with the full family-0 operator."""
    eq_p, _ = period_case
    dm0 = fixture_basis(eq_p.resolution).nodes_and_diffmat(eq_p.NFP, family=0)[1]
    sc = SolverConfig(eigensolver="dense", sigma=1e-2, num_matvecs=150)
    g_full, _, _ = eigenpair(
        eq_p, dm0, AssemblyConfig(gamma=0.0, formulation="direct_bfkk"), sc
    )
    g_blocks = []
    for par in ("even", "odd"):
        g_par, _, _ = eigenpair(
            eq_p,
            dm0,
            AssemblyConfig(gamma=0.0, parity=par, formulation="direct_bfkk"),
            sc,
        )
        g_blocks.append(float(g_par))
    assert max(g_blocks) == pytest.approx(float(g_full), rel=1e-4, abs=1e-6)


def test_direct_bfkk_matches_rearranged_rayleigh_quotient_free_boundary(
    eq_data, eq_meta, diffmat
):
    """Algebraic equivalence of ``direct_bfkk`` and ``rearranged`` on a free-boundary
    smooth displacement with nonzero boundary ``xi^rho(1)`` (zero surface discrepancy).
    """
    n_shell = eq_data.n_theta * eq_data.n_zeta
    eqf = eq_data.replace(phi_matrix=_synthetic_phi(n_shell, seed=5))
    cfg_r = AssemblyConfig(gamma=0.0, formulation="rearranged")
    cfg_d = AssemblyConfig(gamma=0.0, formulation="direct_bfkk")
    op_r = matfree_operator(eqf, diffmat, cfg_r)
    op_d = matfree_operator(eqf, diffmat, cfg_d)

    rho = np.asarray(eq_meta["rho_nodes"])
    n_rho, n_theta, n_zeta = eqf.resolution
    th = 2 * np.pi * np.arange(n_theta) / n_theta
    ze = 2 * np.pi * np.arange(n_zeta) / (n_zeta * eqf.NFP)
    R, T, Z = np.meshgrid(rho, th, ze, indexing="ij")
    for m, n in ((1, 0), (2, 1)):
        # Nonzero on the outer boundary rho = 1, vanishing on axis rho = 0.
        xr = R**2 * np.cos(m * T - n * eqf.NFP * Z)
        xr[0] = 0.0
        xu = R * (1.0 - 0.3 * R) * np.sin(m * T - n * eqf.NFP * Z)
        xz = R**2 * np.cos(m * T - n * eqf.NFP * Z + 0.2)
        xi = np.stack([xr, xu, xz])
        wr = _raw_form(op_r, xi)
        wd = _raw_form(op_d, xi)
        assert abs(wd - wr) < 1e-4 * max(abs(wr), 1.0)


@pytest.mark.slow
def test_direct_bfkk_jd_matches_dense_agreement(eq_data):
    """JD agrees tightly with dense under ``direct_bfkk`` on the shipped QH fixture."""
    cfg_d = AssemblyConfig(gamma=5.0 / 3.0, formulation="direct_bfkk")
    basis_r = fixture_basis(eq_data.resolution, mpol=5, ntor=1)
    dm_r = basis_r.nodes_and_diffmat(eq_data.NFP)[1]
    sc_dense = SolverConfig(eigensolver="dense", sigma=1e-3, num_matvecs=120)
    g_d, _, res_d = eigenpair(eq_data, dm_r, cfg_d, sc_dense)
    assert float(g_d) > 0.0 and float(res_d) < 1e-3

    # JD eigensolver agrees tightly with dense on direct_bfkk.
    eq_c = on_fewer_angles(eq_data, theta_step=1, zeta=slice(None, None, 2))
    coarse = basis_r.coarse_level(eq_c)
    sc_jd = SolverConfig(
        eigensolver="jd",
        sigma=1.3 * float(g_d),
        jd_tol=1e-4,
        jd_theta_tol=0.0,
        jd_outer=300,
    )
    g_jd, _, res_jd = eigenpair(eq_data, dm_r, cfg_d, sc_jd, coarse=coarse)
    assert float(res_jd) <= sc_jd.jd_tol
    assert float(g_jd) == pytest.approx(float(g_d), rel=1e-6)


@pytest.mark.slow
def test_direct_bfkk_stable_dshape_agreement(dshape):
    """Converged axisymmetric DSHAPE at gamma = 5/3: direct_bfkk stays stable
    and agrees with rearranged within 1e-6."""
    dm_ds = Basis(16, 48, 1, radial="zernike", mpol=4, penalty=1.0).nodes_and_diffmat(
        dshape.NFP
    )[1]
    sc_eigsh = SolverConfig(eigensolver="eigsh", sigma=1e-5)
    g_ds_r, _, res_ds_r = eigenpair(
        dshape,
        dm_ds,
        AssemblyConfig(
            gamma=5.0 / 3.0, axisym=True, n_mode_axisym=1, formulation="rearranged"
        ),
        sc_eigsh,
    )
    g_ds_d, _, res_ds_d = eigenpair(
        dshape,
        dm_ds,
        AssemblyConfig(
            gamma=5.0 / 3.0, axisym=True, n_mode_axisym=1, formulation="direct_bfkk"
        ),
        sc_eigsh,
    )
    assert res_ds_r < 1e-5 and res_ds_d < 1e-5
    assert float(g_ds_r) < 0.0 and float(g_ds_d) < 0.0
    assert abs(float(g_ds_d) - float(g_ds_r)) < 1e-6
