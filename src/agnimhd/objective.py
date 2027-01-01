"""Solve mode and optimize mode.

The two modes are one function, :func:`growth_rate`, and the separation is
enforced: without ``equilibrium_map`` it is solve mode and ``jax.grad`` raises.

**Solve mode** -- :func:`growth_rate`, :func:`eigenpair` -- returns the
stability of a stored :class:`~agnimhd.EquilibriumData` and requires no
equilibrium code. It is not differentiable: ``dlambda/d(EquilibriumData)`` is a
sensitivity to the metric, Jacobian, current and profiles as sampled on the
grid, which are not free parameters and are not independent, since they satisfy
force balance because an equilibrium solve made them do so. A step along that
derivative gives arrays that are not in force balance.

**Optimize mode** -- :func:`growth_rate` with ``equilibrium_map`` -- takes the
equilibrium's parameters and a differentiable map from them to an
``EquilibriumData``, and returns ``d(gamma^2)/dp = d(gamma^2)/d(eq) x d(eq)/dp``.
The map evaluates geometry and profiles and contains no equilibrium solve, so
this is a partial derivative at a fixed force balance residual. Force balance
is a constraint on the optimization and is enforced by the optimizer, which in
DESC is ``ProximalProjection``: the equilibrium is perturbed and re-solved onto the
constraint after each step, and the reduced derivative
``dg/dc = @g/@c - (@g/@x)(@F/@x)^-1 (@F/@c)``, ``g = gamma^2``, is assembled
from the force balance residual ``F``. See ``docs/desc.md``.

How the derivative works
------------------------

The quantity returned is the squared growth rate :math:`\\gamma^2 = -\\lambda`,
minus the Rayleigh quotient :math:`\\lambda = v^T A(q) v / v^T v` at the
eigenvector ``v``: positive means unstable. By
Hellmann-Feynman, at an eigenvector the eigenvalue's derivative is the
derivative of the quotient **holding the vector fixed**, so no derivative of
the eigensolve is needed -- only one operator application per cotangent. The
eigensolve is therefore wrapped in a ``jax.custom_vjp`` with a **zero**
backward rule: ``v`` reaches the quotient as a constant, and ordinary autodiff
of ``v^T A(q) v`` is exactly the contraction. Two consequences, both
load-bearing: the eigensolve need not be differentiable (ARPACK behind a
``pure_callback`` is fine), and ``v`` is still recomputed at every call -- a
fixed-vector gradient, not a stale-vector one. This also removes the
eigenvector-selection ``argmax``, which has no useful derivative.

Accuracy
--------

Validated against central finite differences at **0.45% agreement**, and only
at ``h = 1e-7``: larger steps are dominated by the quotient's curvature,
smaller ones by the eigenvalue's **relative** noise floor of 2.8e-5. A step
outside that window disagrees with a correct gradient and looks like a bug in
it. In optimize mode there is a second requirement AGNI cannot enforce -- the
equilibrium must be converged at **both** points, or the difference measures a
solver residual.
"""

from functools import partial

import numpy as np

from .assemble import (
    assemble_rows,
    keep_indices,
    matfree_operator,
    operator_dtype,
    physical_vector,
    represented_shells,
    whitened_vector,
)
from .backend import errorif, jax, jit, jnp
from .config import AssemblyConfig, SolverConfig
from .solvers import (
    build_ring_blocks,
    coarse_seed_and_deflation,
    jacobi_davidson,
    lanczos_shift_invert,
    level_meta,
    make_mode_precond,
    ring_index_maps,
)
from .sources import load
from .symmetry import parity_basis, require_symmetric, symmetry_error

__all__ = [
    "growth_rate",
    "eigenpair",
    "growth_rate_and_grad",
    "coarse_space",
    "solve",
]


# ---------------------------------------------------------------------------
# Primal eigensolves
# ---------------------------------------------------------------------------


def _eigsh_host(A, sigma, tol, seed, v0=None):
    """Shift-invert ARPACK on the dense matrix. Runs on the host.

    It runs on the host CPU and cannot use a GPU. It is not
    differentiable, and does not need to be: the derivative rule discards it.

    ``v0`` is the caller's warm start, or else supplied from ``seed`` rather
    than left to ARPACK's own random start. The AGNI solve is deterministic
    and repeated runs are reproducibility checks, not statistical samples -- a
    random start would make two calls at the same equilibrium differ at the
    eigensolve tolerance and turn every exact comparison into an approximate one.
    """
    from scipy.sparse.linalg import eigsh

    A_np = np.asarray(A)
    if v0 is None:
        rng = np.random.default_rng(seed)
        v0 = rng.standard_normal(A_np.shape[0])
        if np.iscomplexobj(A_np):
            # A complex Hermitian A (axisym=True) needs a complex start. A real
            # v0 is not merely a worse guess: ARPACK dispatches on the dtype
            # pair, and the real-symmetric driver on a complex matrix is the
            # wrong algorithm. The real branch draws the same first n normals,
            # so the real case's measured eigenvalues are unchanged.
            v0 = v0 + 1j * rng.standard_normal(A_np.shape[0])
    w, v = eigsh(
        A_np,
        k=1,
        sigma=sigma,
        which="LM",
        tol=tol,
        v0=v0 / np.linalg.norm(v0),
        return_eigenvectors=True,
    )
    return (
        np.asarray(v[:, 0], dtype=A_np.dtype),
        np.asarray(w[0], dtype=A_np.dtype),
    )


def _shell_inverse(K, Bh, T, sigma):
    """``(opinv, ok)`` with ``opinv(b) = (H - sigma I)^-1 b`` for the
    ``H = [[K, B], [B^H, T]]`` of :func:`_block_matrix` with ``blocks``.

    With the shift included in ``K`` and ``T_i``, and ``b = (f, g)``, it solves::

        K u + sum_i B_i v_i = f
        B_i^H u + T_i v_i = g_i        on each shell i

    where ``u`` is ``xi^rho`` on all shells and ``v_i`` is (``upsilon``,
    ``xi^zeta``) on shell ``i``. The second equation gives ``v_i`` in terms of
    ``u``, and substituting it into the first leaves ``xi^rho`` alone::

        S u = f - sum_i B_i T_i^-1 g_i,    S = K - sum_i B_i T_i^-1 B_i^H

    ``ok`` is the same guard as in :func:`_lanczos_at`.
    """
    n_rho, n_T, n_K = Bh.shape
    # Before the iterations: factor each T_i = L_i L_i^H, then S. With
    # X_i = L_i^-1 B_i^H, B_i T_i^-1 B_i^H is X_i^H X_i.
    L_T = jnp.linalg.cholesky(T - sigma * jnp.eye(n_T, dtype=T.dtype))
    X = jax.lax.linalg.triangular_solve(L_T, Bh, left_side=True, lower=True)
    S = K - sigma * jnp.eye(n_K, dtype=K.dtype)
    L_S = jnp.linalg.cholesky(S - jnp.einsum("isc,isd->cd", jnp.conj(X), X))

    def opinv(b):
        f, g = b[:n_K], b[n_K:].reshape(n_rho, n_T, 1)
        # u from S u = f - sum_i B_i T_i^-1 g_i, with w_i = L_i^-1 g_i
        w = jax.lax.linalg.triangular_solve(L_T, g, left_side=True, lower=True)
        f = f - jnp.einsum("isc,is->c", jnp.conj(X), w[..., 0])
        u = jax.scipy.linalg.cho_solve((L_S, True), f)
        # v_i = T_i^-1 (g_i - B_i^H u) on each shell
        w = w - jnp.einsum("isc,c->is", X, u)[..., None]
        v = jax.lax.linalg.triangular_solve(
            L_T, w, left_side=True, lower=True, transpose_a=True, conjugate_a=True
        )
        return jnp.concatenate([u, v.reshape(-1)])

    return opinv, jnp.isfinite(L_T).all() & jnp.isfinite(L_S).all()


def _lanczos_at(A, sigma, config, v0=None):
    """One exact-factorization shift-invert Lanczos solve at a fixed shift.

    Returns ``(v, lam, ok)``. ``ok`` is a traced boolean: with
    ``factor="cholesky"``, ``potrf`` returns NaN rather than raising on an
    indefinite ``A - sigma I``, so the guard is mandatory rather than
    defensive. The check is applied to the outputs as well as the factor,
    because a poisoned factor poisons everything downstream of it.
    """
    if isinstance(A, tuple):  # (K, B^H, T) of a restricted solve
        opinv, ok = _shell_inverse(*A, sigma)
        n, dtype = A[0].shape[0] + A[2].shape[0] * A[2].shape[1], A[0].dtype
        v, lam = lanczos_shift_invert(
            opinv, n, dtype, sigma, config.num_matvecs, config.seed, v0
        )
        return v, lam, ok & jnp.isfinite(lam) & jnp.isfinite(v).all()

    n = A.shape[0]
    H = A.at[jnp.diag_indices(n)].add(-sigma)

    if config.factor == "cholesky":
        # `cho_factor` is `potrf`: half the flops of `getrf`, legal because
        # H is SPD whenever sigma sits below the whole spectrum. `lower=True`
        # is not cosmetic -- JAX's `lower=False` path transposes the matrix
        # twice, which at production size is another two full-size temporaries.
        fac = jax.scipy.linalg.cho_factor(H, lower=True)
        ok = jnp.isfinite(fac[0]).all()
        opinv = lambda b: jax.scipy.linalg.cho_solve(fac, b)  # noqa: E731
    else:
        fac = jax.scipy.linalg.lu_factor(H)
        ok = jnp.array(True)
        opinv = lambda b: jax.scipy.linalg.lu_solve(fac, b)  # noqa: E731

    v, lam = lanczos_shift_invert(
        opinv, n, A.dtype, sigma, config.num_matvecs, config.seed, v0
    )
    ok = ok & jnp.isfinite(lam) & jnp.isfinite(v).all()
    return v, lam, ok


def _lanczos(A, config, v0=None):
    """Shift-invert Lanczos, with the optional adaptive second pass.

    In ``sigma_mode="adapt"`` a cheap first pass supplies a better shift,
    ``sigma_factor * lambda``, and the solve is repeated. The second shift comes
    from an *estimate*, so it can land above the smallest eigenvalue and make
    ``A - sigma I`` indefinite; the result is selected back to the first pass
    with ``jnp.where``, which is a select and therefore safe with NaN on the
    discarded branch and fixed-shape under ``jit``.
    """
    v, lam, _ = _lanczos_at(A, config.shift, config, v0)
    if not config.adapt:
        return v, lam

    sigma2 = config.sigma_factor * jax.lax.stop_gradient(lam)
    sigma2 = jnp.where(jnp.isfinite(sigma2) & (sigma2 < 0), sigma2, config.shift)
    v2, lam2, ok2 = _lanczos_at(A, sigma2, config, v0)
    return jnp.where(ok2, v2, v), jnp.where(ok2, lam2, lam)


class _ShiftedSolver:
    """``solver`` with ``sigma`` replaced, e.g. by a traced scalar; everything
    else is the solver's own setting. The solvers shift ``A`` by ``-sigma``."""

    def __init__(self, solver, sigma):
        self._solver = solver
        self.sigma = sigma
        self.shift = -sigma

    def __getattr__(self, name):
        return getattr(self._solver, name)


#: A solve whose gamma^2 comes out above ``sigma / SHIFT_MARGIN`` was too close to
#: the shift (a shift below the largest gamma^2 gives a wrong mode): it is redone.
SHIFT_MARGIN = 1.3


def _ring_blocks(eq, diffmat, assembly, solver, op):
    """Ring blocks of ``A - sigma I``, ``solver.ring_batch`` rings at a time, and
    their group index map ``G``."""
    res = (op["n_rho"], op["n_theta"], op["n_zeta"])
    sel, pad, G = ring_index_maps(keep_indices(*res, op["free_boundary"]), res)
    blocks = build_ring_blocks(
        eq, diffmat, assembly, res, sel, pad, solver.shift, batch=solver.ring_batch
    )
    return blocks, G


def _surface_average(eq, op):
    """``eq`` with every node array replaced by its (theta, zeta) mean on each
    radius: its operator couples no Fourier modes (the Zernike D do not)."""
    n_r, n_a = op["n_rho"], op["n_theta"] * op["n_zeta"]

    def avg(x):
        x = jnp.asarray(x)
        if x.ndim == 0 or x.shape[0] != n_r * n_a:
            return x
        m = x.reshape(n_r, n_a, *x.shape[1:]).mean(1, keepdims=True)
        return jnp.broadcast_to(m, (n_r, n_a, *x.shape[1:])).reshape(x.shape)

    return jax.tree_util.tree_map(avg, eq)


def _jd(eq, diffmat, assembly, solver, v0, Z):
    """Matrix-free Jacobi-Davidson preconditioned at ``sigma`` by Fourier-mode
    blocks over all radii, deflated by ``Z``, started from ``v0``.

    An invalid result is NaN, as in the dense path: a mode block that is not
    positive definite at any multiple in ``SHIFT_LADDER``, or a non-finite
    eigenpair. A run that used all ``jd_outer`` corrections without meeting a
    stop test returns its last Ritz pair; :func:`eigenpair`'s residual says how
    far it got. On a stable equilibrium the lowest eigenvalue is zero to
    round-off, so the relative stop ``||A v - theta v|| / |theta| <= jd_tol`` is
    never met and every such solve ends at ``jd_outer`` with a converged vector
    (measured: theta 1e-14, ``||r||`` 4e-10 after 100 of 1000 corrections).
    """
    op = matfree_operator(eq, diffmat, assembly)
    dtype = operator_dtype(assembly, diffmat)
    # One block per Fourier mode over every radius: the Zernike penalty and the
    # stiff radial derivative of the clustered separable nodes both couple
    # radii within a mode, which ring blocks (one radius) cut.
    op_avg = matfree_operator(_surface_average(eq, op), diffmat, assembly)
    M, ok = make_mode_precond(
        op, solver.shift, dtype, op_blocks=op_avg, D_zeta=diffmat.D_zeta
    )
    v0 = jnp.asarray(v0, dtype=dtype)
    kw = ("outer", "inner", "maxdim", "keep", "tol", "theta_tol")
    kw = {k: getattr(solver, "jd_" + k) for k in kw}
    Ax = op["Ax"]
    basis = _parity(eq, assembly)

    def checked(v, theta, info):
        ok_all = ok & jnp.isfinite(theta) & jnp.isfinite(v).all()
        return jnp.where(ok_all, v, jnp.nan), jnp.where(ok_all, theta, jnp.nan)

    if basis is None:
        theta, v, info = jacobi_davidson(Ax, M, v0, Z, sigma=solver.shift, **kw)
        return checked(v, theta, info)
    # One parity block: JD on C^T A C. The preconditioner commutes with the
    # reflection on a symmetric equilibrium, so the inverse of C^T M C is
    # C^T M^-1 C; the deflation modes of the other parity project to zero.
    theta, y, info = jacobi_davidson(
        lambda u: basis.reduce_vector(Ax(basis.expand_vector(u))),
        lambda r: basis.reduce_vector(M(basis.expand_vector(r))),
        basis.reduce_vector(v0),
        basis.reduce(Z),
        sigma=solver.shift,
        **kw,
    )
    y, theta = checked(y, theta, info)
    return basis.expand_vector(y), theta


_COARSE = (
    "coarse must be basis.coarse_level(eq_c, family), eq_c on the nodes of "
    "basis.coarse(n_theta, n_zeta) (the fine radial nodes, mpol and ntor), or "
    "the (v0, Z) that coarse_space returned for this level."
)


def _coarse_space(coarse, diffmat, assembly, solver, op_f):
    """``(v0, Z)``: ``Z`` the ``k_defl`` softest modes of the coarse pencil
    ``(A_c - sigma I, M_ring,c)``, interpolated to the fine angular nodes, ``v0``
    the sum of the ``jd_keep`` softest, normalized. Both pencil matrices are
    assembled in chunks: ``assemble_rows``' row batches and
    ``solver.ring_batch`` rings at a time. A solver aid: no derivative flows
    through it."""
    eq_c, dm_c, (theta, zeta) = jax.lax.stop_gradient(tuple(coarse))
    op_c = matfree_operator(eq_c, dm_c, assembly)
    n_c, res_c = op_c["n_keep"], (op_c["n_rho"], op_c["n_theta"], op_c["n_zeta"])
    errorif(
        res_c[0] != op_f["n_rho"]
        or theta.shape != (op_f["n_theta"], res_c[1])
        or zeta.shape != (op_f["n_zeta"], res_c[2])
        or operator_dtype(assembly, dm_c) != operator_dtype(assembly, diffmat),
        ValueError,
        _COARSE,
    )
    errorif(
        op_c["free_boundary"] != op_f["free_boundary"],
        ValueError,
        "the coarse level must be free-boundary exactly when the fine level is: "
        "evaluate both with the same free_boundary (from_desc(..., coarse=...) "
        "does).",
    )
    blocks, G = _ring_blocks(eq_c, dm_c, assembly, solver, op_c)
    Hc = assemble_rows(eq_c, dm_c, assembly, shift=solver.shift)
    P = jnp.eye(res_c[0]), theta, zeta
    k = min(solver.k_defl, n_c - 1), min(solver.coarse_num_matvecs, n_c - 1)
    meta = level_meta(op_c), level_meta(op_f)
    _, Z, _ = coarse_seed_and_deflation(Hc, blocks, G, *meta, *P, *k)
    # The start: the jd_keep softest modes, normalized and summed. Under the
    # stellarator reflection every mode is even or odd, and JD keeps the parity
    # of its start; the softest coarse mode alone can be even while the softest
    # fine mode is odd, and JD then returns the softest even mode.
    modes = Z[:, : solver.jd_keep]
    v0 = jnp.sum(modes / jnp.linalg.norm(modes, axis=0), axis=1)
    return jax.lax.stop_gradient((v0, Z))


def coarse_space(eq, diffmat, coarse, assembly=None, solver=None):
    """The start vector and deflation space ``(v0, Z)`` of ``eigensolver="jd"``.

    ``coarse=(v0, Z)`` in a later solve at the same equilibrium skips the
    coarse level, which can then be built elsewhere, e.g. on a CPU node.

    Parameters
    ----------
    eq, diffmat : EquilibriumData, DiffMat
        The fine level.
    coarse : tuple
        From :meth:`agnimhd.Basis.coarse_level`.
    assembly, solver : AssemblyConfig, SolverConfig, optional

    Returns
    -------
    v0 : jax.Array, shape (n_keep,)
    Z : jax.Array, shape (n_keep, k_defl)
    """
    assembly = AssemblyConfig() if assembly is None else assembly
    solver = SolverConfig() if solver is None else solver
    op = matfree_operator(eq, diffmat, assembly)
    return _coarse_space(coarse, diffmat, assembly, solver, op)


def _start(op, diffmat, assembly, solver, v_guess, coarse):
    """``(v0, Z)``: the warm start (``v_guess`` beats the coarse seed) and the
    deflation space (None without a coarse level, which ``"jd"`` requires)."""
    errorif(
        coarse is None and solver.eigensolver == "jd",
        ValueError,
        'eigensolver="jd" needs its coarse level (without it JD stalled on the '
        "test case): coarse=basis.coarse_level(eq_c, family), eq_c the "
        "equilibrium on the nodes of basis.coarse(n_theta, n_zeta), e.g. "
        "eq, diffmat, coarse = from_desc(eq, basis, family, coarse=basis.coarse()).",
    )
    valid = None
    if isinstance(v_guess, tuple):  # (vector, valid): the vector counts only if valid
        v_guess, valid = v_guess
        errorif(
            coarse is None, ValueError, "v_guess=(vector, valid) needs a coarse level"
        )
    v0 = None if v_guess is None else _as_reduced(v_guess, op, "v_guess")
    if coarse is None:
        return v0, None
    errorif(len(coarse) not in (2, 3), ValueError, _COARSE)
    if len(coarse) == 3:
        seed, Z = _coarse_space(coarse, diffmat, assembly, solver, op)
    else:
        seed, Z = _as_reduced(coarse[0], op, "coarse v0"), jnp.asarray(coarse[1])
        errorif(Z.shape[0] != op["n_keep"], ValueError, _COARSE)
    if v0 is None:
        return seed, Z
    return (v0 if valid is None else jnp.where(valid, v0, seed)), Z


def _parity(eq, assembly):
    """The :class:`~agnimhd.symmetry.ParityBasis` of ``assembly.parity``, or None."""
    if assembly.parity is None:
        return None
    return parity_basis(*eq.resolution, assembly.parity, eq.free_boundary)


_RESTRICT_BATCH = 32  # columns of U per matrix-free sweep


def _restricted(diffmat, assembly, solver):
    """Whether this solve runs on the represented space.

    ``eigsh`` and ``dense`` without a parity are restricted on a basis that can
    be (``DiffMat.restrictable``); every other solve -- ``jd``, ``dense_mg``, a
    parity block, a Zernike basis -- uses the penalty. ``restrict=True`` refuses
    those."""
    if not diffmat.restrictable:
        return False
    ok = solver.eigensolver in ("eigsh", "dense") and assembly.parity is None
    errorif(
        diffmat.restrict and not ok,
        NotImplementedError,
        "restrict=True needs eigensolver 'eigsh' or 'dense' and no parity; "
        "restrict=None uses the penalty for the others.",
    )
    return ok


def _subspace(eq, diffmat, assembly, solver):
    """The block the dense solvers work on: the represented space, a parity, or
    None for every kept DOF."""
    if not _restricted(diffmat, assembly, solver):
        return _parity(eq, assembly)
    return represented_shells(matfree_operator(eq, diffmat, assembly), diffmat)


_ROW_BATCH = 64  # rows of A per matrix-free sweep in the dense solvers


def _block_matrix(eq, diffmat, assembly, basis, blocks=False):
    """The matrix the dense solvers diagonalize: ``A``, or its block in ``basis``.

    ``A`` is built row by row from the matrix-free operator
    (:func:`~agnimhd.assemble.assemble_rows`), never from the Kronecker
    derivative matrices of :func:`~agnimhd.assemble.assemble_dense`, whose
    temporaries are several times ``A`` (66.8 GB for a 12.1 GB ``A`` on the
    96x96 tokamak, ``n = 2``). A restricted block ``U^H (A U)`` applies the
    matrix-free ``A`` to the ``r`` columns of ``U``, ``_RESTRICT_BATCH`` at a
    time, and reduces each product at once: neither the ``n_keep^2`` dense ``A``
    nor the ``(n_keep, r)`` ``U`` or ``A U`` is formed, only the ``r^2`` block.

    With ``blocks``, a restricted block comes back as ``(K, B^H, T)`` of
    ``U^H A U = [[K, B], [B^H, T]]`` (:func:`~agnimhd.assemble.represented_shells`),
    shapes ``(n_K, n_K)``, ``(n_rho, n_T, n_K)``, ``(n_rho, n_T, n_T)``: a third
    of the entries. ``T`` takes ``n_T`` products, each one column of every
    shell's block at once, and ``K`` and ``B`` one per column of ``K``: a third
    of the products."""
    if basis is None:
        return assemble_rows(eq, diffmat, assembly, batch=_ROW_BATCH)
    if not hasattr(basis, "r"):  # a parity block
        A = assemble_rows(eq, diffmat, assembly, batch=_ROW_BATCH)
        return basis.reduce_matrix(A)
    Ax = matfree_operator(eq, diffmat, assembly)["Ax"]
    dtype = operator_dtype(assembly, diffmat)

    def product(y):  # U^H A U y
        return basis.reduce_vector(Ax(basis.expand_vector(y)))

    def unit(j):
        return jnp.zeros(basis.r, dtype).at[j].set(1)

    def columns(column, n):
        return jax.lax.map(column, jnp.arange(n), batch_size=_RESTRICT_BATCH)

    if not blocks:
        H = columns(lambda j: product(unit(j)), basis.r).T
        return 0.5 * (H + jnp.conj(H).T)
    n_rho, n_K, n_T = basis.n_rho, basis.n_K, basis.n_T

    def of_T(j):  # column j of every T_i from one product: T couples no shells
        e = jnp.zeros((n_rho, n_T), dtype).at[:, j].set(1)
        y = product(jnp.concatenate([jnp.zeros(n_K, dtype), e.reshape(-1)]))
        return y[n_K:].reshape(n_rho, n_T)

    def of_K(j):  # column j of K and of every B_i^H
        y = product(unit(j))
        return y[:n_K], y[n_K:].reshape(n_rho, n_T)

    T = jnp.moveaxis(columns(of_T, n_T), 0, 2)
    K, Bh = columns(of_K, n_K)
    K, Bh = K.T, jnp.moveaxis(Bh, 0, 2)
    T = 0.5 * (T + jnp.conj(jnp.swapaxes(T, 1, 2)))
    return 0.5 * (K + jnp.conj(K).T), Bh, T


def _reduced(basis, v0):
    """A warm start on the kept DOFs, taken into the parity space."""
    return None if v0 is None else basis.reduce_vector(jnp.asarray(v0))


def _primal(eq, diffmat, assembly, solver, n_keep, v0=None, Z=None):
    """``(v, value)`` at the current point; callers keep only ``v``. Not differentiated.

    ``eigsh`` goes through ``jax.pure_callback``, which is what lets a host
    ARPACK call sit inside an otherwise jitted, traceable function.
    """
    _restricted(diffmat, assembly, solver)  # restrict=True with jd raises
    if solver.eigensolver == "jd":
        return _jd(eq, diffmat, assembly, solver, v0, Z)

    if solver.eigensolver == "dense_mg":
        from .multigpu import dense_mg

        return dense_mg(eq, diffmat, assembly, solver, v0)

    # With a parity, the dense solvers work on the block C^T A C and the
    # eigenvector comes back as C y, a vector on the kept DOFs like any other.
    if solver.eigensolver == "dense":
        basis = _subspace(eq, diffmat, assembly, solver)
        A = _block_matrix(eq, diffmat, assembly, basis, solver.factor == "cholesky")
        if basis is None:
            return _lanczos(A, solver, v0)
        y, lam = _lanczos(A, solver, _reduced(basis, v0))
        return basis.expand_vector(y), lam

    if solver.eigensolver == "eigsh":
        # BOTH pytrees and the warm start are passed through the callback as
        # arguments. Closing over `diffmat` instead would work eagerly and then
        # fail under `jit` with an UnexpectedTracerError: under trace `diffmat`
        # is a pytree of tracers, and a tracer captured by a host callback has
        # escaped its transformation. `jit` from outside the package is a
        # requirement, so a closure that only works eagerly is not an option.
        eq_leaves, eq_def = jax.tree_util.tree_flatten(eq)
        dm_leaves, dm_def = jax.tree_util.tree_flatten(diffmat)
        n_eq, n_dm = len(eq_leaves), len(dm_leaves)

        def _host(leaves):
            from jax.tree_util import tree_unflatten

            eq_h = tree_unflatten(eq_def, list(leaves[:n_eq]))
            dm_h = tree_unflatten(dm_def, list(leaves[n_eq : n_eq + n_dm]))
            basis = _subspace(eq_h, dm_h, assembly, solver)
            A = _block_matrix(eq_h, dm_h, assembly, basis)
            v0_h = leaves[n_eq + n_dm] if len(leaves) > n_eq + n_dm else None
            if basis is None:
                return _eigsh_host(A, solver.shift, solver.eigsh_tol, solver.seed, v0_h)
            y, lam = _eigsh_host(
                A,
                solver.shift,
                solver.eigsh_tol,
                solver.seed,
                _reduced(basis, v0_h),
            )
            return np.asarray(basis.expand_vector(y)), lam

        # NOT the default float dtype: `axisym=True` and complex toroidal
        # families assemble a complex Hermitian operator, and `pure_callback`
        # casts the host result to whatever is declared here without checking.
        dtype = operator_dtype(assembly, diffmat)
        return jax.pure_callback(
            _host,
            (
                jax.ShapeDtypeStruct((n_keep,), dtype),
                jax.ShapeDtypeStruct((), dtype),
            ),
            tuple(eq_leaves) + tuple(dm_leaves) + (() if v0 is None else (v0,)),
        )


# ---------------------------------------------------------------------------
# The Hellmann-Feynman quotient: the inner factor of the chain rule
# ---------------------------------------------------------------------------


def _as_reduced(v, op, name):
    """``v`` on the kept DOFs; a full ``3 * n_total`` vector is restricted."""
    v = jnp.asarray(v)
    if v.shape == (3 * op["n_total"],):
        v = v[op["keep"]]
    msg = f"{name}: shape {v.shape}, expected ({op['n_keep']},) or (3 * n_total,)."
    errorif(v.shape != (op["n_keep"],), ValueError, msg)
    return v


def _squared_growth_rate(v, Av):
    """``gamma^2 = -v^H A v / v^H v``: the one place a returned value is negated."""
    return -jnp.real(jnp.vdot(v, Av) / jnp.vdot(v, v))


def _lambda_hf(
    eq,
    diffmat,
    assembly,
    solver,
    v_fixed=None,
    v_guess=None,
    coarse=None,
    on_vector=None,
    sigma=None,
):
    """``gamma^2 = -lambda`` at ``eq``, differentiable in ``eq`` by Hellmann-Feynman.

    The inner factor of the chain rule, kept private because it is not a
    derivative with respect to any design variable. The public route is
    :func:`growth_rate` with ``equilibrium_map``, the outer factor. The
    arguments are documented on :func:`growth_rate`.
    """
    op = matfree_operator(eq, diffmat, assembly)
    n_keep = op["n_keep"]
    shifted = sigma is not None

    # Every array goes in as an argument. A closed-over `diffmat` is a tracer
    # when a caller differentiates a jitted value (DESC's Jacobian does), and
    # `custom_vjp` keeps it as a jaxpr constant that cannot be lowered.
    @jax.custom_vjp
    def _v_of(eq_d, diffmat_d, v0, Z, sig):
        """The eigenvector at the current point, with a zero derivative rule."""
        if not shifted:
            return _primal(eq_d, diffmat_d, assembly, solver, n_keep, v0, Z)[0]
        v, theta = _primal(
            eq_d, diffmat_d, assembly, _ShiftedSolver(solver, sig), n_keep, v0, Z
        )
        too_close = ~jnp.isfinite(theta) | (-theta > sig / SHIFT_MARGIN)
        # Too close to the shift: solve again at the configured shift, which
        # sits far above (``SolverConfig.sigma``).
        return jax.lax.cond(
            too_close,
            lambda: _primal(eq_d, diffmat_d, assembly, solver, n_keep, v0, Z)[0],
            lambda: v,
        )

    def _v_fwd(eq_d, diffmat_d, v0, Z, sig):
        """Forward rule: the eigenvector, and the inputs for zero cotangents."""
        return _v_of(eq_d, diffmat_d, v0, Z, sig), (eq_d, diffmat_d, v0, Z, sig)

    def _v_bwd(res, _g):
        """Zero cotangent: at an eigenvector the eigensolve's own derivative is
        exactly the term that must not be included. Not an approximation."""
        return jax.tree_util.tree_map(jnp.zeros_like, res)

    _v_of.defvjp(_v_fwd, _v_bwd)

    if v_fixed is None:
        start = _start(
            op,
            diffmat,
            assembly,
            _ShiftedSolver(solver, sigma) if shifted else solver,
            v_guess,
            coarse,
        )
        v = _v_of(eq, diffmat, *start, jnp.zeros(()) if sigma is None else sigma)
    else:
        v = jax.lax.stop_gradient(_as_reduced(v_fixed, op, "v_fixed"))
    if _restricted(diffmat, assembly, solver):
        # The represented space is fixed in the unwhitened unknowns, so hold u
        # fixed and whiten it with the live mass: that differentiates the metric.
        v = whitened_vector(op, jax.lax.stop_gradient(physical_vector(op, v)))
    # `Ax` is differentiable in `eq`; `v` is not. Autodiff of this expression is
    # therefore exactly -v^T (dA/dq) v / v^T v.
    gamma2 = _squared_growth_rate(v, op["Ax"](v))
    if on_vector is not None:  # e.g. to keep them for the next call
        on_vector(jax.lax.stop_gradient(v), jax.lax.stop_gradient(gamma2))
    return gamma2


# ---------------------------------------------------------------------------
# Solve mode
# ---------------------------------------------------------------------------


def _check_configs(assembly, solver):
    errorif(
        not isinstance(assembly, AssemblyConfig),
        TypeError,
        "assembly must be an AssemblyConfig. It is static, hashable "
        "configuration -- passing a dict would retrace on every call.",
    )
    errorif(
        not isinstance(solver, SolverConfig),
        TypeError,
        "solver must be a SolverConfig.",
    )


def _check_parity(eq, diffmat, assembly, solver, optimize=False):
    """``assembly.parity``: a real family, a dense solver, a symmetric equilibrium.

    In optimize mode the equilibrium is traced and its symmetry cannot be
    measured, so parity is refused there."""
    if assembly.parity is None:
        return
    errorif(
        operator_dtype(assembly, diffmat) != jnp.float64,
        ValueError,
        "parity needs a real operator: toroidal mode family 0 or NFP / 2.",
    )
    errorif(
        solver.eigensolver not in ("eigsh", "dense", "jd"),
        NotImplementedError,
        f"parity with eigensolver={solver.eigensolver!r} is not implemented; "
        "use 'eigsh', 'dense' or 'jd'.",
    )
    errorif(
        optimize,
        NotImplementedError,
        "parity is not available in optimize mode: the equilibrium is traced, "
        "so its symmetry cannot be checked. Use parity=None.",
    )
    op = matfree_operator(eq, diffmat, assembly)
    require_symmetric(symmetry_error(op, _parity(eq, assembly)))


_NO_GRAD = """\
{name} is solve mode and is not differentiable.

d(lambda)/d(EquilibriumData) is a sensitivity to grid samples. They are not
free parameters and are not independent: they satisfy force balance because an
equilibrium solve produced them, and a step along this derivative gives arrays
that are not in force balance. Supply the map from the equilibrium's parameters
instead:

    def f(params):  # geometry and profiles, no solve
        return to_equilibrium_data(evaluate_on_pest_grid(params))

    g = jax.grad(agnimhd.growth_rate)(params, diffmat, equilibrium_map=f)

That derivative is a partial one at fixed force balance residual. Enforcing
force balance is the optimizer's task; see docs/desc.md. agnimhd.{name}
remains correct for the stability of one stored equilibrium."""


@partial(jit, static_argnames=("assembly", "solver"))
def _eigenpair_jit(eq, diffmat, assembly, solver, v_guess, coarse):
    """The whole solve of :func:`eigenpair` as one compiled program: the coarse
    level's temporaries are freed as soon as they are dead, and a second call
    with the same shapes and settings reuses the compiled code."""
    op = matfree_operator(eq, diffmat, assembly)
    v0, Z = _start(op, diffmat, assembly, solver, v_guess, coarse)
    v, _ = _primal(eq, diffmat, assembly, solver, op["n_keep"], v0, Z)
    Av = op["Ax"](v)
    gamma2 = _squared_growth_rate(v, Av)
    r = Av + gamma2 * v
    if _restricted(diffmat, assembly, solver):  # the restricted residual
        r = represented_shells(op, diffmat).reduce_vector(r)
    resid = jnp.linalg.norm(r) / (jnp.abs(gamma2) * jnp.linalg.norm(v) + 1e-300)
    return gamma2, v, resid


@partial(jit, static_argnames=("assembly", "solver"))
def _growth_rate_jit(eq, diffmat, assembly, solver, v_fixed, v_guess, coarse):
    """:func:`growth_rate`'s solve as one compiled program (see
    :func:`_eigenpair_jit`)."""
    return _lambda_hf(eq, diffmat, assembly, solver, v_fixed, v_guess, coarse)


def _forbid_gradient(name, fn, *args):
    """Run ``fn(*args)``; raise if anything tries to differentiate it.

    A raising ``custom_vjp`` rather than a ``stop_gradient``: a zero gradient
    is indistinguishable from an optimization that has converged. The error is
    raised when ``jax.grad`` builds the backward pass.
    """

    @jax.custom_vjp
    def _guarded(*a):
        return fn(*a)

    def _fwd(*a):
        return _guarded(*a), None

    def _bwd(_res, _g):
        raise TypeError(_NO_GRAD.format(name=name))

    _guarded.defvjp(_fwd, _bwd)
    return _guarded(*args)


def eigenpair(eq, diffmat, assembly=None, solver=None, v_guess=None, coarse=None):
    """Solve mode: ``(gamma2, v, residual)`` for one stored equilibrium.

    Not differentiable; see the module docstring and :func:`growth_rate`.

    Parameters
    ----------
    eq : EquilibriumData
    diffmat : DiffMat
    assembly : AssemblyConfig, optional
    solver : SolverConfig, optional
    v_guess : ndarray, optional
        Warm start (``eigsh``'s ``v0`` / the Lanczos start), e.g. ``v`` from a
        previous call; reduced length or full ``3 * n_total``.
    coarse : tuple, optional
        The coarse level; see :func:`growth_rate`.

    Returns
    -------
    gamma2 : jax.Array
        ``gamma^2 = -lambda``, minus the Rayleigh quotient at the computed
        eigenvector. **Its sign is the physics answer**: positive is unstable.
    v : jax.Array, shape (n_keep,)
    residual : jax.Array
        ``||A v + gamma2 v|| / (|gamma2| ||v||)``. A genuine quality measure,
        unlike the inner CG's relative residual.

    Notes
    -----
    ``gamma2`` comes from the Rayleigh quotient, not the eigensolver's reported
    eigenvalue -- they agree to the eigensolve tolerance, and the quotient is
    the quantity the gradient differentiates. Reporting a different number than
    the one being differentiated is how a gradient check ends up chasing a
    discrepancy that is not there.
    """
    assembly = AssemblyConfig() if assembly is None else assembly
    solver = SolverConfig() if solver is None else solver
    _check_parity(eq, diffmat, assembly, solver)

    return _forbid_gradient(
        "eigenpair",
        lambda e, d, vg, c: _eigenpair_jit(e, d, assembly, solver, vg, c),
        eq,
        diffmat,
        v_guess,
        coarse,
    )


def growth_rate(
    eq,
    diffmat,
    assembly=None,
    solver=None,
    v_fixed=None,
    v_guess=None,
    coarse=None,
    *,
    equilibrium_map=None,
    on_vector=None,
    sigma=None,
):
    """Squared growth rate of the most unstable finite-n mode.

    Solve mode, ``growth_rate(eq, diffmat)``: one stored equilibrium in, one
    stability answer out; ``jax.grad`` raises. Optimize mode,
    ``growth_rate(params, diffmat, equilibrium_map=f)``: ``jax.grad`` returns
    ``d(gamma^2)/d(params)``, a pytree shaped like ``params``, a partial
    derivative at a fixed force balance residual. Keeping the iterate in force
    balance is the optimizer's task, not this function's. ``jax.jit`` may be
    applied from outside the package, with the configs and ``equilibrium_map``
    static.

    Parameters
    ----------
    eq : EquilibriumData or pytree
        The equilibrium, already solved by somebody else and loaded from disk;
        with ``equilibrium_map``, the parameters it takes (spectral and profile
        coefficients, and the free parameters derived from them).
    diffmat : DiffMat
        Differentiation and quadrature operators on the same nodes the
        equilibrium was evaluated on. Fixed across an optimization -- the grid
        is not a parameter.
    assembly : AssemblyConfig, optional
        Static. Defaults to :class:`~agnimhd.config.AssemblyConfig`.
    solver : SolverConfig, optional
        Static. Defaults to :class:`~agnimhd.config.SolverConfig`.
    v_fixed : ndarray, optional
        Skip the eigensolve: the Rayleigh quotient of this vector held constant,
        so the value (and, in optimize mode, the Hellmann-Feynman gradient)
        costs one operator application. Valid ONLY for a vector from
        :func:`eigenpair` at this exact ``eq``; after the equilibrium moves it
        is silently wrong (DESC: a 7e-5 relative mesh shift flipped the sign).
        Never hand it to an optimizer.
    v_guess : ndarray, optional
        Warm start for the eigensolve; see :func:`eigenpair`. In optimize mode
        also ``(vector, valid)`` with a traced boolean ``valid``: the vector
        starts the solve if valid, else the coarse level's seed does (needs
        ``coarse``).
    coarse : tuple, optional
        Required by ``eigensolver="jd"``: :meth:`agnimhd.Basis.coarse_level`,
        the same equilibrium on fewer angular nodes, or the ``(v0, Z)`` that
        :func:`coarse_space` returned for it. Its softest modes seed and deflate
        the JD solve; other solvers use only the seed. A solver aid: no
        gradient flows through it.
    equilibrium_map : callable, optional
        Optimize mode: ``params -> EquilibriumData``, differentiable in JAX. It
        evaluates geometry and profiles and packs the result, and contains no
        equilibrium solve. If it is not differentiable the chain rule does not
        close and only solve mode is available.
    on_vector : callable, optional
        Optimize mode: called with the converged eigenvector and its
        ``gamma^2`` (constants for the derivative), e.g. to keep them for the
        next call.
    sigma : traced scalar, optional
        Optimize mode, ``eigensolver="jd"`` only: the shift of this solve in
        place of ``solver.sigma``, e.g. a multiple of the last ``gamma^2``. Must
        lie above the largest ``gamma^2``; a solve that ends within a factor
        ``SHIFT_MARGIN`` of it is redone at ``solver.sigma``.

    Returns
    -------
    jax.Array
        Scalar, the squared growth rate ``gamma^2 = -lambda``. **Positive means
        unstable**; an optimizer seeking stability lowers it toward zero.

    See Also
    --------
    eigenpair : the same solve, plus the eigenvector and a residual.
    growth_rate_and_grad : value and gradient from one eigensolve.
    """
    assembly = AssemblyConfig() if assembly is None else assembly
    solver = SolverConfig() if solver is None else solver
    _check_configs(assembly, solver)
    if equilibrium_map is not None:
        _check_map(eq, equilibrium_map)
        _check_parity(None, diffmat, assembly, solver, optimize=True)
        errorif(
            sigma is not None and solver.eigensolver != "jd",
            ValueError,
            'sigma= (an adaptive shift) is for eigensolver="jd"',
        )
        # The chain closes here and nowhere else: the equilibrium carries the
        # parameters' tracers, so ordinary autodiff of the Hellmann-Feynman
        # quotient continues back through `equilibrium_map` to them.
        eq = equilibrium_map(eq)
        return _lambda_hf(
            eq, diffmat, assembly, solver, v_fixed, v_guess, coarse, on_vector, sigma
        )
    errorif(
        on_vector is not None or sigma is not None,
        TypeError,
        "on_vector and sigma go with equilibrium_map (optimize mode).",
    )
    _check_parity(eq, diffmat, assembly, solver)
    return _forbid_gradient(
        "growth_rate",
        lambda e, d, vf, vg, c: _growth_rate_jit(e, d, assembly, solver, vf, vg, c),
        eq,
        diffmat,
        v_fixed,
        v_guess,
        coarse,
    )


def solve(
    src,
    basis,
    solver="dense",
    family=0,
    assembly=None,
    density=False,
    coarse=None,
    **knobs,
):
    """Solve mode in one call: evaluate a source on ``basis`` and solve one family.

    Parameters
    ----------
    src : source, or anything :func:`agnimhd.load` takes
        A DESC file or ``Equilibrium``, an agnimhd file or ``EquilibriumData``.
    basis : Basis
    solver : str or SolverConfig
        A ``SolverConfig.eigensolver`` name, e.g. ``"eigsh"`` or ``"jd"``, with
        ``knobs`` as :class:`~agnimhd.SolverConfig` fields; or a ``SolverConfig``.
    family : int
        Toroidal mode family (:meth:`~agnimhd.Basis.families`).
    assembly : AssemblyConfig, optional
    density : bool
        Weight the kinetic energy with the source's density.
    coarse : Basis, optional
        ``"jd"`` only: ``basis.coarse(n_theta, n_zeta)`` (default
        ``basis.coarse()``); the source is evaluated on it too.

    Returns
    -------
    gamma2, v, residual
        As :func:`eigenpair`.
    """
    src = src if hasattr(src, "evaluate") else load(src)
    errorif(
        bool(knobs) and not isinstance(solver, str),
        TypeError,
        f"{sorted(knobs)} go with a solver name; set them on the SolverConfig.",
    )
    if isinstance(solver, str):
        solver = SolverConfig(eigensolver=solver, **knobs)
    # a free-boundary vacuum response is one family's: evaluate it for this one
    opts = dict(family=family)
    if assembly is not None:
        opts["n_mode_axisym"] = assembly.n_mode_axisym
    eq = src.evaluate(basis, density, **opts)
    level = None
    if solver.eigensolver == "jd":
        coarse = basis.coarse() if coarse is None else coarse
        level = basis.coarse_level(src.evaluate(coarse, density, **opts), family)
    diffmat = basis.nodes_and_diffmat(eq.NFP, family)[1]
    return eigenpair(eq, diffmat, assembly, solver, coarse=level)


# ---------------------------------------------------------------------------
# Optimize mode
# ---------------------------------------------------------------------------


def _check_map(params, equilibrium_map):
    """Reject the two ways of calling optimize mode that are really solve mode."""
    from .equilibrium import EquilibriumData

    errorif(
        isinstance(params, EquilibriumData),
        TypeError,
        "params is an EquilibriumData, so equilibrium_map has nothing to do "
        "and the derivative would be with respect to grid samples again. "
        "params must be what you control -- boundary or profile coefficients, "
        "coil currents -- and equilibrium_map the differentiable map from them "
        "to an EquilibriumData. A map at fixed state gives the partial "
        "derivative; one through a converged equilibrium solve gives the total. "
        "See docs/desc.md.",
    )
    errorif(
        not callable(equilibrium_map),
        TypeError,
        "equilibrium_map must be a callable params -> EquilibriumData, not "
        f"{type(equilibrium_map).__name__}. If you have an EquilibriumData and "
        "only want its stability, that is solve mode: growth_rate(eq, diffmat).",
    )


def growth_rate_and_grad(
    params,
    equilibrium_map,
    diffmat,
    assembly=None,
    solver=None,
    v_fixed=None,
    v_guess=None,
    coarse=None,
):
    """Optimize mode: value and ``d(gamma^2)/d(params)`` from a single eigensolve.

    Arguments as for :func:`growth_rate`.

    Returns
    -------
    gamma2 : jax.Array
        Scalar squared growth rate ``gamma^2 = -lambda``, positive when unstable.
    grad : pytree
        Same structure as ``params``, holding ``d(gamma^2)/d(each leaf)``.
    """
    return jax.value_and_grad(growth_rate)(
        params,
        diffmat,
        assembly,
        solver,
        v_fixed,
        v_guess,
        coarse,
        equilibrium_map=equilibrium_map,
    )
