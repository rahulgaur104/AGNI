"""Toroidal mode families: every toroidal mode number, solved on one field period.

The modes of an ``NFP``-period equilibrium split into ``NFP`` families,
``n = x + k NFP``, and each family is solved on one field period::

    basis = Basis(24, 12, 8)
    eq, diffmat = from_desc("eq.h5", basis)                     # family 0
    for x in basis.families(eq.NFP):                            # 0 ... NFP // 2
        _, diffmat = basis.nodes_and_diffmat(eq.NFP, family=x)
        print(x, growth_rate(eq, diffmat))

The reference here is the full torus: one field period of the QH case at 8x8x3
(``NFP = 4``) repeated four times, so its data is exactly periodic, and solved
on ``NFP * n_zeta`` toroidal nodes.
"""

import numpy as np
import pytest
from conftest import fixture_basis

from agnimhd import (
    AssemblyConfig,
    Basis,
    EquilibriumData,
    SolverConfig,
    eigenpair,
    growth_rate,
)
from agnimhd.assemble import (
    assemble_dense,
    assemble_rows,
    matfree_operator,
    represented_basis,
    represented_shells,
)
from agnimhd.backend import jax, jnp
from agnimhd.basis import (
    DEFAULT_PENALTY_ALPHA,
    fourier_diffmat,
    fourier_diffmat_truncated,
)
from agnimhd.equilibrium import OPTIONAL_ARRAYS, REQUIRED_ARRAYS

NFP = 4


def full_torus(eq):
    """``eq`` repeated on all ``NFP`` field periods: the full torus, one period long.

    An equilibrium on the full torus is one on a single period of an ``NFP = 1``
    device, so its ``DiffMat`` is ``basis.nodes_and_diffmat(1)``.
    """
    n_rho, n_theta, n_zeta = eq.resolution

    def tile(values):
        values = np.asarray(values)
        grid = values.reshape(n_rho, n_theta, n_zeta, *values.shape[1:])
        reps = (1, 1, eq.NFP) + (1,) * (grid.ndim - 3)
        return np.tile(grid, reps).reshape(-1, *values.shape[1:])

    fields = {
        key: tile(getattr(eq, key))
        for key in REQUIRED_ARRAYS + OPTIONAL_ARRAYS
        if getattr(eq, key) is not None
    }
    resolution = dict(n_rho=n_rho, n_theta=n_theta, n_zeta=eq.NFP * n_zeta)
    return EquilibriumData(**resolution, NFP=1, a=eq.a, **fields)


def spectrum(eq, diffmat):
    """Every eigenvalue ``lambda = -gamma^2`` of the dense operator, ascending."""
    return np.linalg.eigvalsh(np.asarray(assemble_dense(eq, diffmat)["A"]))


@pytest.mark.parametrize("ntor", [None, 1], ids=["every_mode", "ntor_1"])
def test_full_torus_spectrum_is_the_union_of_the_family_spectra(period_case, ntor):
    """The full torus has exactly the eigenvalues of the ``NFP`` families together.

    ``ntor`` counts field-period harmonics: it keeps ``|n| <= ntor NFP`` in every
    family, and the same on the full torus.
    """
    eq, _ = period_case
    basis = fixture_basis(eq.resolution, ntor=ntor)
    families = [
        spectrum(eq, basis.nodes_and_diffmat(NFP, family=x)[1]) for x in range(NFP)
    ]

    torus = full_torus(eq)
    torus_ntor = None if ntor is None else ntor * NFP
    torus_basis = fixture_basis(torus.resolution, ntor=torus_ntor)
    lam = spectrum(torus, torus_basis.nodes_and_diffmat(1)[1])

    union = np.sort(np.concatenate(families))
    np.testing.assert_allclose(union, lam, rtol=0, atol=1e-13 * np.abs(lam).max())


def test_families_x_and_nfp_minus_x_have_the_same_spectrum(period_case):
    """Family ``NFP - x`` is the complex conjugate of family ``x``, so only
    ``x = 0 ... NFP // 2`` are solved: ``Basis.families``."""
    eq, _ = period_case
    basis = fixture_basis(eq.resolution)
    lam_1, lam_3 = (
        spectrum(eq, basis.nodes_and_diffmat(NFP, family=x)[1]) for x in (1, NFP - 1)
    )
    np.testing.assert_allclose(lam_3, lam_1, rtol=0, atol=1e-13 * np.abs(lam_1).max())
    assert basis.families(NFP) == (0, 1, 2)


@pytest.mark.parametrize("ntor", [None, 1], ids=["every_mode", "ntor_1"])
@pytest.mark.parametrize("n_zeta", [3, 4])
def test_family_zero_is_the_field_period_matrix(n_zeta, ntor):
    """Family 0 (``n = 0, +-NFP, ...``) is what a field-period run solved before
    families, bit for bit: ``NFP`` times the one-period Fourier matrix. It is the
    family-0 block of the full-torus matrix to round-off."""
    D_zeta = Basis(8, 8, n_zeta, ntor=ntor).nodes_and_diffmat(NFP)[1].D_zeta
    one_period = (
        fourier_diffmat(n_zeta)
        if ntor is None
        else fourier_diffmat_truncated(n_zeta, ntor)
    )[0]
    np.testing.assert_array_equal(D_zeta, NFP * one_period)

    torus_ntor = None if ntor is None else ntor * NFP
    D_torus = Basis(8, 8, NFP * n_zeta, ntor=torus_ntor).nodes_and_diffmat(1)[1].D_zeta
    block = sum(D_torus[:n_zeta, p * n_zeta : (p + 1) * n_zeta] for p in range(NFP))
    np.testing.assert_allclose(D_zeta, block, rtol=0, atol=1e-14 * np.abs(block).max())


def test_family_zero_reproduces_the_exported_reference(period_case):
    """Family 0 gives the eigenvalue DESC computed at export, on every nodal
    value: no restriction and no penalty."""
    eq, meta = period_case
    basis = fixture_basis(eq.resolution, restrict=False, penalty=0.0)
    diffmat = basis.nodes_and_diffmat(NFP)[1]
    eigsh = SolverConfig(eigensolver="eigsh", sigma=1e-1)  # gamma^2 above 1e-3
    gamma2 = float(growth_rate(eq, diffmat, solver=eigsh))
    assert gamma2 == pytest.approx(-meta["dense_lambda3"], rel=2.8e-5)


def test_a_complex_family_assembles_a_complex_hermitian_operator(period_case):
    """Families ``x != 0, NFP/2`` have a complex ``D_zeta``, and the operator
    follows it: the dense matrix, its rows and the matrix-free operator are
    complex and agree, imaginary part included."""
    eq, _ = period_case
    basis = fixture_basis(eq.resolution)
    diffmats = [basis.nodes_and_diffmat(NFP, family=x)[1] for x in range(NFP)]
    assert [jnp.iscomplexobj(d.D_zeta) for d in diffmats] == [False, True, False, True]

    A = np.asarray(assemble_dense(eq, diffmats[1])["A"])
    assert A.dtype == np.complex128
    v = np.random.default_rng(0).standard_normal((A.shape[0], 2)) @ np.array([1, 1j])
    Av = matfree_operator(eq, diffmats[1])["Ax"](jnp.asarray(v))
    rows = assemble_rows(eq, diffmats[1], rows=np.arange(8))
    for value, expected in ((A.conj().T, A), (rows, A[:8]), (Av, A @ v)):
        atol = 1e-12 * np.abs(expected).max()
        np.testing.assert_allclose(np.asarray(value), expected, rtol=0, atol=atol)


def test_a_complex_family_gradient_matches_finite_differences(period_case):
    """The Hellmann-Feynman gradient of family 1's ``gamma^2`` (complex eigenvector
    from ARPACK) against central differences of the dense lowest eigenvalue
    (measured 3e-6 apart at this step; 2e-5 at ``h = 1e-6 a``)."""
    eq, _ = period_case
    basis = fixture_basis(eq.resolution, restrict=False)  # the dense spectrum's
    diffmat = basis.nodes_and_diffmat(NFP, family=1)[1]

    def emap(params):
        return eq.replace(a=params["a"])

    eigsh = SolverConfig(eigensolver="eigsh", sigma=1e-1)  # gamma^2 above 1e-3
    grad = jax.grad(growth_rate)(
        {"a": eq.a}, diffmat, solver=eigsh, equilibrium_map=emap
    )["a"]
    h = 1e-5 * eq.a
    plus, minus = (-spectrum(eq.replace(a=eq.a + s), diffmat)[0] for s in (h, -h))
    assert float(grad) == pytest.approx(float((plus - minus) / (2 * h)), rel=1e-5)


def test_dense_mg_solves_a_complex_family(period_case, monkeypatch):
    """``dense_mg`` on family 1's complex Hermitian operator, with a Cholesky
    solve standing in for JAXMg (GPUs): the most unstable ``gamma^2`` of the dense
    family-1 spectrum, and a complex eigenvector."""
    from agnimhd import multigpu

    def stand_in(M, B, mesh, tile):
        return jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(M), B)

    monkeypatch.setattr(multigpu, "solve_shifted", stand_in)
    eq, _ = period_case
    diffmat = fixture_basis(eq.resolution).nodes_and_diffmat(NFP, family=1)[1]
    gamma2_ref = -spectrum(eq, diffmat)[0]
    sigma = gamma2_ref + 0.05 * abs(gamma2_ref)  # just above gamma^2: few iterations
    solver = SolverConfig(
        eigensolver="dense_mg", sigma=sigma, mg_tile=1000, mg_iters=20
    )
    v, gamma2 = multigpu.dense_mg(eq, diffmat, AssemblyConfig(), solver)
    assert jnp.iscomplexobj(v)
    assert float(gamma2) == pytest.approx(gamma2_ref, rel=1e-6)


def test_dense_mg_moves_the_shift_from_far_above(period_case, monkeypatch):
    """Started ten times ``|gamma^2|`` above the largest ``gamma^2``, the shift
    moves towards it and ``dense_mg`` converges within a few iterations; shifts
    that land below it fail to factor (NaN from the stand-in, as from JAXMg's
    status) and are pulled back up."""
    from agnimhd import multigpu

    shifts = []

    def stand_in(M, B, mesh, tile):
        shifts.append(float((M[0, 0] - M_unshifted[0, 0]).real))  # M = A + s I
        return jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(M), B)

    monkeypatch.setattr(multigpu, "solve_shifted", stand_in)
    eq, _ = period_case
    diffmat = fixture_basis(eq.resolution).nodes_and_diffmat(NFP, family=1)[1]
    gamma2_ref = -spectrum(eq, diffmat)[0]
    sigma = gamma2_ref + 10 * abs(gamma2_ref)
    solver = SolverConfig(
        eigensolver="dense_mg", sigma=sigma, mg_tile=1000, mg_iters=12
    )
    mesh = multigpu.Mesh(np.array(jax.devices()), (multigpu.AXIS,))
    M_unshifted = multigpu.shifted_rows(
        eq, diffmat, AssemblyConfig(), 0.0, mesh, solver.mg_tile
    )[0]
    gamma2 = multigpu.dense_mg(eq, diffmat, AssemblyConfig(), solver)[1]
    assert float(gamma2) == pytest.approx(gamma2_ref, rel=1e-8)
    assert shifts[0] == pytest.approx(sigma)
    assert min(shifts) < gamma2_ref + abs(gamma2_ref)  # it moved


def test_dense_mg_is_nan_below_the_softest_eigenvalue(period_case, monkeypatch):
    """A shift below ``-gamma^2`` leaves the shifted matrix indefinite: NaN, as in
    the one-GPU dense solve, not a finite value from a failed factor."""
    from agnimhd import multigpu

    def stand_in(M, B, mesh, tile):
        return jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(M), B)

    monkeypatch.setattr(multigpu, "solve_shifted", stand_in)
    eq, _ = period_case
    diffmat = fixture_basis(eq.resolution).nodes_and_diffmat(NFP, family=1)[1]
    gamma2_ref = -spectrum(eq, diffmat)[0]
    sigma = gamma2_ref - 0.5 * abs(gamma2_ref)  # below gamma^2
    solver = SolverConfig(eigensolver="dense_mg", sigma=sigma, mg_tile=1000)
    assert jnp.isnan(multigpu.dense_mg(eq, diffmat, AssemblyConfig(), solver)[1])


def test_jaxmg_status_marks_a_failed_solve():
    """``jaxmg`` 0.0.9 reports one int; 1.x a vector per rank, status code first
    (a failed 1.x solve returns a finite solution, so only the status tells)."""
    from agnimhd.multigpu import _failed

    assert not _failed(jnp.int32(0)) and _failed(jnp.int32(7))
    mp = pytest.importorskip("jaxmg._cusolvermp_status")
    ok = np.zeros((2, mp._CUSOLVERMP_POTRS_STATUS_SIZE), dtype=np.int32)
    ok[:, 1] = [0, 1]  # the CUDA device: diagnostics, not a failure
    bad = ok.copy()
    bad[1, 0] = 26
    assert not _failed(jnp.asarray(ok.ravel())) and _failed(jnp.asarray(bad.ravel()))


def test_the_penalty_holds_what_d_theta_and_d_zeta_do_not_see(period_case):
    """On a separable basis the penalty projectors span exactly the null modes of
    ``D_theta`` (the Nyquist mode, on every shell) and of ``D_zeta`` (one in the
    antiperiodic family ``NFP / 2`` at ``n_zeta = 3``), the constant excepted."""
    eq, _ = period_case
    n_rho = eq.resolution[0]
    basis = fixture_basis(eq.resolution, penalty=DEFAULT_PENALTY_ALPHA)
    dm = basis.nodes_and_diffmat(NFP, family=2)[1]
    for D, Q, rank in (
        (np.kron(np.eye(n_rho), dm.D_theta), dm.penalty_projector, n_rho),
        (dm.D_zeta, dm.penalty_projector_zeta, 1),
    ):
        Q = np.asarray(Q)
        np.testing.assert_allclose(D @ Q, 0, atol=1e-10 * np.abs(D).max())
        assert np.trace(Q) == pytest.approx(rank)


@pytest.mark.parametrize("family", [1, 2])
def test_restricted_solve_matches_the_restricted_operator(period_case, family):
    """Family 2 holds the toroidal Nyquist mode, family 1 is complex: the solve
    equals ``eigvalsh(U^H A U)`` and cannot exceed the nodal ``gamma^2``."""
    eq, _ = period_case
    dm = fixture_basis(eq.resolution).nodes_and_diffmat(NFP, family)[1]
    dm_r = fixture_basis(eq.resolution, restrict=True).nodes_and_diffmat(NFP, family)[1]
    A = np.asarray(assemble_dense(eq, dm)["A"])
    U = np.asarray(represented_basis(matfree_operator(eq, dm_r), dm_r))
    np.testing.assert_allclose(U.conj().T @ U, np.eye(U.shape[1]), atol=1e-12)
    oracle = -np.linalg.eigvalsh(U.conj().T @ A @ U)[0]
    assert oracle <= -np.linalg.eigvalsh(A)[0] + 1e-12
    for solver in (
        SolverConfig(eigensolver="eigsh", sigma=1e-1, eigsh_tol=1e-12),
        SolverConfig(eigensolver="dense", sigma=1e-2, num_matvecs=200),
    ):
        gamma2, _, resid = eigenpair(eq, dm_r, solver=solver)
        assert float(gamma2) == pytest.approx(oracle, rel=1e-8, abs=1e-12)
        assert float(resid) < 1e-6


@pytest.mark.parametrize("family", [1, 2])
def test_restricted_matrix_is_block_diagonal_over_the_shells(period_case, family):
    """The last ``n_T`` vectors of two different shells are not coupled, and
    Cholesky on the blocks returns the ``gamma^2`` of LU on all of ``U^H A U``."""
    eq, _ = period_case
    dm = fixture_basis(eq.resolution, restrict=True).nodes_and_diffmat(NFP, family)[1]
    op = matfree_operator(eq, dm)
    shells = represented_shells(op, dm)
    U = jnp.asarray(represented_basis(op, dm))
    H = np.asarray(jnp.conj(U).T @ jax.vmap(op["Ax"], 1, 1)(U))
    n_rho, n_K, n_T = shells.n_rho, shells.n_K, shells.n_T
    T = np.moveaxis(H[n_K:, n_K:].reshape(n_rho, n_T, n_rho, n_T), 1, 2)
    assert np.abs(T[~np.eye(n_rho, dtype=bool)]).max() < 1e-9 * np.abs(H).max()
    gamma2 = [
        float(eigenpair(eq, dm, solver=SolverConfig("dense", 1e-2, factor=factor))[0])
        for factor in ("cholesky", "lu")
    ]
    assert gamma2[0] == pytest.approx(gamma2[1], rel=1e-8, abs=1e-12)


@pytest.mark.parametrize(
    "solver",
    [
        SolverConfig(eigensolver="eigsh", sigma=1e-1, eigsh_tol=1e-13),
        SolverConfig(eigensolver="dense", sigma=1e-2, num_matvecs=200),
    ],
    ids=["eigsh", "dense"],
)
@pytest.mark.parametrize("family", [1, 2])
def test_restricted_gradient_matches_finite_differences(period_case, family, solver):
    """Parameters ``a`` and ``p`` move the mass metric as well as the operator;
    family 1 is complex. ``dense`` solves with the shell blocks."""
    eq, _ = period_case
    basis = fixture_basis(eq.resolution, restrict=True)
    dm = basis.nodes_and_diffmat(NFP, family)[1]

    def emap(q):
        return eq.replace(a=q["a"], p=q["p"] * eq.p)

    def value(params):
        return growth_rate(params, dm, solver=solver, equilibrium_map=emap)

    params = {"a": eq.a, "p": jnp.asarray(1.0)}
    grad = jax.grad(value)(params)
    for key, h in (("a", 1e-5 * eq.a), ("p", 1e-4)):
        up, down = ({**params, key: params[key] + d} for d in (h, -h))
        fd = (float(value(up)) - float(value(down))) / (2 * float(h))
        assert float(grad[key]) == pytest.approx(fd, rel=1e-5)


@pytest.mark.parametrize("restrict", [None, True, False])
def test_restriction_is_the_default_where_the_solver_allows_it(period_case, restrict):
    """``restrict=None`` restricts ``eigsh`` and ``dense`` and leaves ``jd``,
    ``dense_mg`` and a parity to the penalty; ``True`` refuses those, ``False``
    restricts nothing."""
    from agnimhd.config import AssemblyConfig
    from agnimhd.objective import _restricted

    eq, _ = period_case
    dm = fixture_basis(eq.resolution, restrict=restrict).nodes_and_diffmat(NFP, 2)[1]
    plain, parity = AssemblyConfig(), AssemblyConfig(parity="even")
    for assembly, eigensolver, allowed in (
        (plain, "eigsh", True),
        (plain, "dense", True),
        (plain, "jd", False),
        (plain, "dense_mg", False),
        (parity, "eigsh", False),
    ):
        solver = SolverConfig(eigensolver=eigensolver)
        if restrict and not allowed:
            with pytest.raises(NotImplementedError, match="restrict=True"):
                _restricted(dm, assembly, solver)
        else:
            assert _restricted(dm, assembly, solver) == (
                allowed and restrict is not False
            )


def test_the_default_penalty_follows_axisym(period_case):
    """``Basis(penalty=None)``: ``DEFAULT_PENALTY_ALPHA_AXISYM`` for a tokamak,
    ``DEFAULT_PENALTY_ALPHA`` in 3D; an explicit value wins in both."""
    from agnimhd.assemble import _penalty
    from agnimhd.basis import DEFAULT_PENALTY_ALPHA, DEFAULT_PENALTY_ALPHA_AXISYM
    from agnimhd.config import AssemblyConfig

    eq, _ = period_case
    for penalty, alpha_3d, alpha_axisym in (
        (None, DEFAULT_PENALTY_ALPHA, DEFAULT_PENALTY_ALPHA_AXISYM),
        (0.3, 0.3, 0.3),
    ):
        dm = fixture_basis(eq.resolution, penalty=penalty).nodes_and_diffmat(NFP)[1]
        n = dm.penalty_projector.shape[0]
        assert _penalty(dm, n, AssemblyConfig())[0] == alpha_3d
        assert _penalty(dm, n, AssemblyConfig(axisym=True))[0] == alpha_axisym
