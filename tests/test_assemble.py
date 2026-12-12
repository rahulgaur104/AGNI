"""Assembly: the dense matrix, the ring blocks, and the matrix-free operator.

The dense ARPACK path is the ground truth. Every other path must reproduce it on
the same equilibrium, grid and shift.

Every tolerance here is a **measured** number, and the eigenvalue regression
reads the value out of ``tests/data/qh_lowres_24x12x8.json`` -- the sidecar
written by the export job -- rather than a constant typed from a document.
"""

import numpy as np
import pytest

from agnimhd.assemble import (
    assemble_dense,
    assemble_rows,
    finish_ring_block,
    keep_indices,
    matfree_operator,
    represented_shells,
)
from agnimhd.backend import jnp
from agnimhd.basis import (
    DiffMat,
    fourier_diffmat,
    legendre_diffmat,
    zernike_fourier_diffmat,
)
from agnimhd.config import AssemblyConfig
from agnimhd.quadrature import zernike_nodes_weights

# The `diffmat`, `config` and `dense` fixtures live in conftest.py: the solver
# tests need exactly the same three, and building the dense operator twice is
# the most expensive thing the suite does.


# ---------------------------------------------------------------------------
# Node set and grid bookkeeping
# ---------------------------------------------------------------------------


def test_keep_indices_tile_every_dof_once():
    """The Dirichlet mask drops exactly the boundary xi^rho DOFs, no others."""
    n_rho, n_theta, n_zeta = 5, 4, 3
    n_total = n_rho * n_theta * n_zeta
    keep = keep_indices(n_rho, n_theta, n_zeta)
    assert keep.size == 3 * n_total - 2 * n_theta * n_zeta
    assert len(set(keep.tolist())) == keep.size
    dropped = sorted(set(range(3 * n_total)) - set(keep.tolist()))
    shell = n_theta * n_zeta
    expected = list(range(shell)) + list(range(n_total - shell, n_total))
    assert dropped == expected


@pytest.mark.parametrize("swap", [False, True])
def test_assembly_rejects_mismatched_resolution(eq_data, config, swap):
    """A DiffMat built for a different grid raises instead of assembling, also
    when the node count agrees (``swap``: n_rho and n_theta exchanged)."""
    n_rho, n_theta = eq_data.n_rho + 1, eq_data.n_theta
    if swap:
        n_rho, n_theta = n_theta, eq_data.n_rho
    D_rho, W_rho = legendre_diffmat(n_rho)
    D_theta, W_theta = fourier_diffmat(n_theta)
    D_zeta, W_zeta = fourier_diffmat(eq_data.n_zeta)
    bad = DiffMat(
        D_rho=D_rho,
        W_rho=jnp.diagonal(W_rho),
        D_theta=D_theta,
        W_theta=jnp.diagonal(W_theta),
        D_zeta=D_zeta,
        W_zeta=jnp.diagonal(W_zeta),
    )
    with pytest.raises(ValueError, match="nodes the equilibrium was evaluated on"):
        assemble_dense(eq_data, bad, config)


# ---------------------------------------------------------------------------
# Structure of the assembled matrix
# ---------------------------------------------------------------------------


def test_dense_matrix_shape_and_symmetry(dense, eq_data):
    """A is square on the kept DOFs and symmetric."""
    A = np.asarray(dense["A"])
    n_total = eq_data.n_nodes
    n_keep = 3 * n_total - 2 * eq_data.n_theta * eq_data.n_zeta
    assert A.shape == (n_keep, n_keep)
    # Symmetry is enforced by construction, but roundoff in the congruence
    # leaves a residual. Measured 2.9e-11 against ||A|| ~ 1e2.
    assert np.max(np.abs(A - A.T)) < 1e-9


def test_dense_matrix_is_finite(dense):
    """No NaN or inf survives the assembly."""
    A = np.asarray(dense["A"])
    assert np.all(np.isfinite(A))


def test_mass_matrix_cholesky_reproduces_it(eq_data, diffmat, config):
    """B's per-node 3x3 blocks are SPD and Linv is their inverse Cholesky.

    B is the kinetic matrix; positive definiteness is what makes the reduction
    to a standard symmetric eigenproblem legal in the first place.
    """
    op = matfree_operator(eq_data, diffmat, config)
    Linv_DT = np.asarray(op["Linv_DT"])
    # Linv_DT is the transpose of L^-1 per node; L L^T = B_scaled, so
    # (L^-1)(L^-1)^T = B_scaled^-1 and B_scaled must be SPD.
    Linv = np.swapaxes(Linv_DT, -1, -2)
    B_inv = Linv @ np.swapaxes(Linv, -1, -2)
    eigs = np.linalg.eigvalsh(B_inv)
    assert np.all(eigs > 0), "the whitened mass blocks are not positive definite"
    assert np.all(np.isfinite(Linv))


# ---------------------------------------------------------------------------
# The three assembly routes agree
# ---------------------------------------------------------------------------


def test_matfree_operator_matches_dense_matrix(eq_data, diffmat, config, dense):
    """The matrix-free operator equals the dense matrix, column for column.

    This is the check that keeps the two definitions of the operator from
    drifting apart: the matrix-free path is what runs at production resolution,
    where no dense matrix exists to compare against.

    The bound is **relative**, and that choice matters. The recorded historical
    agreement, 2e-11, is an absolute number measured on one particular case, and
    an absolute bound on this quantity is really a bound on ``eps * ||A||``. On
    the shipped case ``||A||_max = 8.2e5``, so a single ulp of the matrix is
    1.8e-10 -- the absolute agreement cannot be better than that, and it is not:
    measured max absolute column error is 2.9e-11, i.e. 0.16 ulp. Relative to
    the column being reproduced it is **4.8e-16**, which is the number that
    actually says the two operators are the same operator.

    Independent confirmation that the residual is the *dense* path's roundoff
    and not the matrix-free path's: the dense matrix's own asymmetry,
    ``max|A - A.T|``, is 2.9104e-11 on this case -- the same value, to every
    digit, as the largest column disagreement. The matrix-free operator is
    symmetric by construction; the dense congruence is only symmetric up to
    roundoff, so it is the noisier of the two.
    """
    A = np.asarray(dense["A"])
    op = matfree_operator(eq_data, diffmat, config)
    Ax = op["Ax"]
    n_keep = op["n_keep"]
    assert n_keep == A.shape[0]

    # Materializing all n_keep columns costs 6720 operator applications; a
    # random subset of columns is the same check at a fraction of the cost, and
    # a systematic disagreement cannot hide in the unsampled columns.
    rng = np.random.default_rng(0)
    cols = rng.choice(n_keep, size=24, replace=False)
    scale = np.max(np.abs(A))
    for j in cols:
        e = jnp.zeros(n_keep).at[j].set(1.0)
        got = np.asarray(Ax(e))
        err = np.max(np.abs(got - A[:, j]))
        assert err < 1e-14 * np.max(np.abs(A[:, j])), f"column {j} disagrees"
        # And it stays inside one ulp of the matrix scale, absolutely.
        assert err < np.finfo(float).eps * scale, f"column {j} exceeds one ulp"


def test_matfree_operator_is_symmetric(eq_data, diffmat, config):
    """<x, A y> == <A x, y> for random vectors, without forming A."""
    op = matfree_operator(eq_data, diffmat, config)
    Ax, n_keep = op["Ax"], op["n_keep"]
    rng = np.random.default_rng(1)
    for _ in range(3):
        x = jnp.asarray(rng.standard_normal(n_keep))
        y = jnp.asarray(rng.standard_normal(n_keep))
        lhs = float(jnp.vdot(x, Ax(y)))
        rhs = float(jnp.vdot(Ax(x), y))
        assert abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300) < 1e-10


def test_complex_scatter_and_gather_match_the_complex_formula(eq_data, diffmat, config):
    """Splitting a complex scatter/gather into real and imaginary parts is exact.

    ``Ax``, ``expand_vector`` and ``reduce_vector`` on a complex vector equal
    the plain complex formulas they replace (``pad(z)``, ``x[idx]``), which are
    ~100x slower on GPU. Scatters with ``.set`` and gathers move values without
    arithmetic, so the match is to roundoff of the surrounding products.
    """
    op = matfree_operator(eq_data, diffmat, config)
    shells = represented_shells(op, diffmat)
    keep, n_keep, n_total = op["keep"], op["n_keep"], op["n_total"]
    rng = np.random.default_rng(2)

    def rand(n):
        return jnp.asarray(rng.standard_normal(n) + 1j * rng.standard_normal(n))

    def close(a, b):
        a, b = np.asarray(a), np.asarray(b)
        assert np.max(np.abs(a - b)) <= 1e-15 * np.max(np.abs(b))

    # Ax: the old formula padded the complex vector at once and gathered [keep]
    z = rand(n_keep)
    full = jnp.zeros(3 * n_total, z.dtype).at[keep].set(z, unique_indices=True)
    close(op["Ax"](z), op["Ax_full"](full)[keep])

    # expand_vector / reduce_vector: the real path is the unchanged one and the
    # maps are real-linear (Q is real), so a complex input is two real ones
    y = rand(shells.r)
    close(
        shells.expand_vector(y),
        shells.expand_vector(y.real) + 1j * shells.expand_vector(y.imag),
    )
    x = rand(shells.n_keep)
    close(
        shells.reduce_vector(x),
        shells.reduce_vector(x.real) + 1j * shells.reduce_vector(x.imag),
    )


def _axisym_zernike(axisym_case, penalty=0.02):
    """The axisymmetric case on the coupled Zernike-Fourier basis, ``n = 3``."""
    eq, _, config = axisym_case
    n_rho, n_theta, _ = eq.resolution
    rho, w_rho, theta, w_theta = zernike_nodes_weights(n_rho, n_theta)
    D_rho, D_theta = zernike_fourier_diffmat(
        rho, theta, L=10, M=4, spectral_indexing="ansi"
    )
    diffmat_zernike = DiffMat(
        D_rho=D_rho,
        W_rho=w_rho,
        D_theta=D_theta,
        W_theta=w_theta,
        D_zeta=jnp.zeros((1, 1)),
        W_zeta=jnp.asarray([2.0 * jnp.pi / eq.NFP]),
        penalty_alpha=penalty,
    )
    return eq, diffmat_zernike, config.replace(n_mode_axisym=3)


def test_axisymmetric_coupled_zernike_matfree_operator_matches_dense(axisym_case):
    """Matrix-free transpose terms must respect the non-separable theta basis.

    In the mixed ``J x Q`` term, the factor ``iota`` commutes with a separable
    pure-theta derivative, but not with the coupled Zernike-Fourier ``D_theta``.
    The transposed term must therefore apply ``D_theta^H`` to ``iota * (...)``.
    Leaving ``iota`` outside made the matrix-free axisymmetric Zernike operator
    disagree with the dense Hermitian matrix while passing the separable tests.
    """
    eq, diffmat_zernike, config_zernike = _axisym_zernike(axisym_case)

    A = np.asarray(assemble_dense(eq, diffmat_zernike, config_zernike)["A"])
    op = matfree_operator(eq, diffmat_zernike, config_zernike)
    rng = np.random.default_rng(2)
    x = rng.standard_normal(op["n_keep"]) + 1j * rng.standard_normal(op["n_keep"])
    received = np.asarray(op["Ax"](jnp.asarray(x)))
    expected = A @ x

    err = np.linalg.norm(received - expected) / np.linalg.norm(expected)
    assert err < 1e-12


def test_assembly_accepts_2d_quadrature_weights(axisym_case):
    """Diagonal-matrix weights assemble the same operator as weight vectors;
    the assembly used to kron them as 1-D (DESC f0ad1ed3e). The fixture only
    has the 1-D form."""
    eq, dm, cfg = axisym_case
    kw = {f"W_{c}": jnp.diag(getattr(dm, f"W_{c}")) for c in ("rho", "theta", "zeta")}
    kw.update({f"D_{c}": getattr(dm, f"D_{c}") for c in ("rho", "theta", "zeta")})
    A_1d = np.asarray(assemble_dense(eq, dm, cfg)["A"])
    np.testing.assert_array_equal(assemble_dense(eq, DiffMat(**kw), cfg)["A"], A_1d)
    x = np.random.default_rng(0).standard_normal(A_1d.shape[0])
    got = np.asarray(matfree_operator(eq, DiffMat(**kw), cfg)["Ax"](jnp.asarray(x)))
    assert np.max(np.abs(got - A_1d @ x)) < 1e-12 * np.max(np.abs(A_1d @ x))


# ---------------------------------------------------------------------------
# The whitening tail
# ---------------------------------------------------------------------------


def test_component_major_whitening_equals_the_old_permutation_tail(axisym_case):
    """The component-major tail equals the old permute-whiten-permute tail to
    round-off (bit-identical on jax 0.6.2; jax 0.11 sums in another order).
    ``finish_ring_block`` IS that old tail, and the ring path over every node
    is the pre-tail state. Complex case, so the new scatter sees both dtypes."""
    eq, dm, cfg = axisym_case
    new = np.asarray(assemble_dense(eq, dm, cfg)["A"])
    pre = assemble_dense(eq, dm, cfg, ring_nodes=np.arange(eq.n_nodes))
    old = finish_ring_block(pre["A"], pre["Linv"], pre["au_diag"], eq.n_nodes)
    keep = keep_indices(*eq.resolution)
    old = np.asarray(old)[np.ix_(keep, keep)]
    np.testing.assert_allclose(new, old, rtol=0, atol=1e-15 * np.abs(old).max())


# ---------------------------------------------------------------------------
# The eigenvalue
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.regression
def test_dense_eigenvalue_reproduces_reference(dense, eq_meta):
    """The dense ARPACK eigenvalue matches the value measured at export time.

    **Sign first.** A wrong sign means an unstable equilibrium was reported as
    stable, which is the failure mode that matters; magnitude is checked second.

    The tolerance is the measured eigenvalue noise floor, 2.8e-5 RELATIVE. Do
    not tighten it past that -- below the floor the comparison is measuring
    roundoff. Do not loosen it either: in this codebase a moved number has
    usually meant a wrong mode, not noise.
    """
    from scipy.sparse.linalg import eigsh

    A = np.asarray(dense["A"])
    w, _ = eigsh(A, k=1, sigma=-1e-1, which="LM", tol=1e-8)
    lam = float(w[0])
    ref = float(eq_meta["dense_lambda3"])

    assert np.sign(lam) == np.sign(ref), (
        f"SIGN FLIP: got {lam:.6e} against reference {ref:.6e}. An unstable "
        "equilibrium has been reported as stable."
    )
    rel = abs(lam - ref) / abs(ref)
    assert rel < 2.8e-5, f"lambda moved by {rel:.3e} relative: {lam:.9e} vs {ref:.9e}"


@pytest.mark.slow
def test_minor_radius_sensitivity(eq_data, diffmat, config):
    """A 3.76% change in `a` moves lambda far more than discretization error.

    This documents the trap rather than discovering it: two different formulas
    in DESC (QuadratureGrid vs LinearGrid) give values of `a` differing by
    3.76%, and `a` sets the whole normalization -- B_N = |psi_rr|/a^2, with
    the operator's terms carrying a^2, a^3 and a^4. The resulting shift in
    lambda dwarfs the 2.8e-5 noise floor, so an adapter that picks the wrong
    formula produces a confidently wrong growth rate.
    """
    from scipy.sparse.linalg import eigsh

    def solve(eq):
        A = np.asarray(assemble_dense(eq, diffmat, config)["A"])
        return float(eigsh(A, k=1, sigma=-1e-1, which="LM", tol=1e-8)[0][0])

    lam0 = solve(eq_data)
    lam1 = solve(eq_data.replace(a=eq_data.a * 1.0376))

    rel = abs(lam1 - lam0) / abs(lam0)
    assert rel > 1e-2, (
        f"a 3.76% change in the minor radius moved lambda by only {rel:.3e}. "
        "That contradicts the recorded sensitivity; check that `a` is actually "
        "reaching the normalization."
    )


@pytest.mark.parametrize("case", ["fixture", "axisym", "zernike 0.01", "zernike 1e4"])
def test_row_blocks_reproduce_the_dense_matrix(
    case, eq_data, diffmat, config, dense, axisym_case
):
    """Row blocks from the matrix-free operator, stacked, equal ``assemble_dense``:
    the dense solvers build ``A`` this way. The coupled Zernike basis at the ends
    of the penalty range included."""
    if case.startswith("zernike"):
        eq, dm, cfg = _axisym_zernike(axisym_case, float(case.split()[1]))
        A = np.asarray(assemble_dense(eq, dm, cfg)["A"])
    elif case == "axisym":
        eq, dm, cfg = axisym_case
        A = np.asarray(assemble_dense(eq, dm, cfg)["A"])
    else:
        eq, dm, cfg, A = eq_data, diffmat, config, np.asarray(dense["A"])
    blocks = np.array_split(np.arange(A.shape[0]), 4)  # one block per device
    rows = np.vstack(
        [np.asarray(assemble_rows(eq, dm, cfg, b, batch=64)) for b in blocks]
    )
    assert np.max(np.abs(rows - A)) <= 1e-13 * np.max(np.abs(A))


def test_incompressible_is_not_implemented():
    with pytest.raises(NotImplementedError, match="incompressible"):
        AssemblyConfig(incompressible=True)
