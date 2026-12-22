"""The equilibrium interface: ``EquilibriumData``.

This is the **only** way the solver learns about an equilibrium. It holds arrays
and scalars -- nothing more. It is constructible from raw NumPy or JAX arrays
with no equilibrium code present, and serializable to a file.

``agnimhd`` ships adapters for DESC (:mod:`agnimhd.adapters.desc`,
``from_desc``) and for EFIT g-files (``desc_from_eqdsk``). Converting a VMEC
``wout`` file, a GVEC state or any other code into an ``EquilibriumData`` is the
consumer's job and lives in the consumer's repository. What this module owes
them is a contract precise enough to implement against without reading the
solver source; see ``docs/interface.md`` for the per-code checklist, and use
``agnimhd validate <file>`` to check an adapter's output.

Coordinates
-----------
Everything is in **PEST straight-field-line coordinates** ``(rho, theta_PEST,
phi)``, abbreviated ``(r, v, p)`` in the field names.

- ``rho`` is the normalized radial coordinate, ``rho = sqrt(psi / psi_edge)``,
  running on ``(0, 1]``.
- ``theta_PEST`` is the straight-field-line poloidal angle on ``[0, 2*pi)``.
- ``phi`` is the geometric toroidal angle. For a field-period-symmetric device
  the nodes span one field period, ``[0, 2*pi/NFP)``.

Node ordering
-------------
**rho-major.** The flat index of node ``(i, j, k)`` -- radial ``i``, poloidal
``j``, toroidal ``k`` -- is::

    n = (i * n_theta + j) * n_zeta + k

equivalently ``numpy.reshape(arr, (n_rho, n_theta, n_zeta))`` recovers the
tensor-product structure. Every index map in the package assumes it. An adapter
that emits a different ordering will not error -- it will silently solve a
different problem -- so this is checked structurally where it can be
(see :meth:`EquilibriumData.validate`) and asserted in the docs where it cannot.

Units
-----
SI throughout, unnormalized. The solver applies its own normalization
internally, from ``a`` and ``B_N = |psi_rr| / a**2``. Do not pre-normalize.

See Also
--------
docs/theory.md : the energy functional and its discretization.
docs/interface.md : how to write an adapter for a new equilibrium code.
"""

import numpy as np

from .backend import check_posint, errorif, jax, jnp

__all__ = ["EquilibriumData", "FORMAT_VERSION"]

#: Version of the on-disk format written by :meth:`EquilibriumData.save`.
#: Bumped whenever a field is added, removed, or reinterpreted. ``load``
#: refuses a file whose major version it does not know. Version 2 dropped
#: ``Psi``; version 3 added the anisotropic-pressure fields; version 4 added
#: ``phi_matrix``. The optional isotropic current pair uses the same two
#: version 3 current fields with unchanged units and meaning. Older readers
#: reject that combination because they require all anisotropic fields.
FORMAT_VERSION = 4

#: Node-resolved arrays every ``EquilibriumData`` must carry, each of shape
#: ``(n_nodes,)`` in the rho-major ordering documented above.
#:
#: The six covariant metric components are of the PEST coordinate basis:
#: ``g_ab = e_a . e_b`` with ``e_r = de/drho``, ``e_v = de/dtheta_PEST``,
#: ``e_p = de/dphi``.
REQUIRED_ARRAYS = (
    # covariant (lower) PEST metric, m^2 (g_rr too: e_rho = de/drho is a length)
    "g_rr",
    "g_rv",
    "g_rp",
    "g_vv",
    "g_vp",
    "g_pp",
    # contravariant radial metric component, g^rr = grad(rho) . grad(rho), m^-2
    "g_sup_rr",
    # Jacobian sqrt(g) = e_r . (e_v x e_p) and its three partial derivatives,
    # all taken at fixed PEST coordinates. m^3.
    "sqrtg",
    "sqrtg_r",
    "sqrtg_v",
    "sqrtg_p",
    # current density: contravariant toroidal component J^zeta (A m^-3) and the
    # magnitude |J| (A m^-2)
    "J_sup_zeta",
    "abs_J",
    # profiles, evaluated on the same nodes (constant on each rho surface)
    "iota",
    "psi_r",
    "psi_rr",
    "p",
    "p_r",
)

#: Differentiable scalars. ``a`` sets the entire normalization.
REQUIRED_SCALARS = ("a",)

#: The anisotropic-pressure fields. Supplied all together for Bernstein's
#: double-adiabatic energy principle (``docs/theory.md``, ignoring ``p``,
#: ``p_r`` and the instability drive); ``(J_sup_rho, J_sup_theta)`` may also
#: be supplied on their own for ``AssemblyConfig(formulation="direct_bfkk")``.
ANISOTROPY_ARRAYS = (
    "p_perp",
    "p_par",
    "grad_p_perp",
    "grad_p_par",
    "grad_lnB",
    "T_b",
    "J_sup_rho",
    "J_sup_theta",
)

#: Optional arrays. ``finite_n_instability_drive`` may be supplied directly, or
#: derived by AGNI from the two vector fields; see
#: :meth:`EquilibriumData.instability_drive`. Named to match DESC's own compute
#: key, ``"finite-n instability drive"``.
OPTIONAL_ARRAYS = (
    "finite_n_instability_drive",
    "J_cross_grad_rho",
    "B_dot_grad_grad_rho",
    "density",
)

#: Arrays on the outermost (rho = 1) shell rather than on every node. Each is a
#: ``(n_shell, n_shell)`` matrix, ``n_shell = n_theta * n_zeta``, with the shell
#: nodes in the same theta-outer, zeta-fastest order as the volume nodes.
#: ``phi_matrix`` is the vacuum response of the boundary, ``-Phi = phi_matrix @
#: B_n``; its presence makes the problem free-boundary.
SURFACE_ARRAYS = ("phi_matrix",)

OPTIONAL_ARRAYS = OPTIONAL_ARRAYS + ANISOTROPY_ARRAYS + SURFACE_ARRAYS

#: Trailing shape of each optional array, after the leading ``n_nodes``.
_SHAPES = {
    "J_cross_grad_rho": (3,),
    "B_dot_grad_grad_rho": (3,),
    "grad_p_perp": (3,),
    "grad_p_par": (3,),
    "grad_lnB": (3,),
    "T_b": (3, 3),
}


def _as_1d(name, value, n_nodes):
    """Return ``value`` as a flat float array of length ``n_nodes``."""
    arr = jnp.asarray(value, dtype=jnp.float64).reshape(-1)
    errorif(
        arr.size != n_nodes,
        ValueError,
        f"{name} has {arr.size} entries but the grid has {n_nodes} nodes. "
        "Every field must be flattened to (n_rho * n_theta * n_zeta,) in "
        "rho-major order; see agnimhd.equilibrium's module docstring.",
    )
    return arr


@jax.tree_util.register_pytree_node_class
class EquilibriumData:
    """Equilibrium quantities on a PEST tensor-product grid.

    A JAX pytree: the node arrays and ``a`` are leaves, the
    resolution and ``NFP`` are static. That is what lets a consumer write

    .. code-block:: python

        jax.grad(agnimhd.growth_rate)(
            {"a": eq_data.a},
            diffmat,
            cfg,
            equilibrium_map=lambda p: eq_data.replace(a=p["a"]),
        )

    and have the derivative flow through the package boundary. Without
    ``equilibrium_map`` this is solve mode and ``jax.grad`` raises. A map at
    fixed state, as here, gives the partial derivative; one through a converged
    equilibrium solve gives the total. Gradients are first-order and reverse
    mode only: the eigensolve is a ``jax.custom_vjp``, so ``jax.jvp`` and
    second derivatives are not supported.

    Parameters
    ----------
    n_rho, n_theta, n_zeta : int
        Grid resolution, positive integers. ``n_nodes = n_rho * n_theta * n_zeta``.
    a : float
        Minor radius in meters. **Not a free choice** -- see the warning below.
        Differentiable.
    NFP : int, optional
        Number of field periods. Used only to set the toroidal period of the
        node set, ``2*pi/NFP``; a positive integer. Default 1.
    g_rr, g_rv, g_rp, g_vv, g_vp, g_pp : ndarray, shape (n_nodes,)
        Covariant PEST metric components, ``g_ab = e_a . e_b``, in m^2.
    g_sup_rr : ndarray, shape (n_nodes,)
        ``grad(rho) . grad(rho)``, in m^-2.
    sqrtg : ndarray, shape (n_nodes,)
        PEST Jacobian ``e_rho . (e_theta x e_phi)``, in m^3. Must be positive
        everywhere (right-handed coordinates); the mass whitening takes its
        square root.
    sqrtg_r, sqrtg_v, sqrtg_p : ndarray, shape (n_nodes,)
        Partial derivatives of ``sqrtg`` with respect to ``rho``,
        ``theta_PEST`` and ``phi``, at fixed PEST coordinates. m^3.
    J_sup_zeta : ndarray, shape (n_nodes,)
        Contravariant toroidal current density ``J^zeta``, in A m^-3.
    abs_J : ndarray, shape (n_nodes,)
        Current density magnitude ``|J|``, in A m^-2.
    iota : ndarray, shape (n_nodes,)
        Rotational transform, dimensionless. Must be nonzero: the solver's
        variable change divides by it. A mirror (``iota == 0`` everywhere)
        needs the anisotropic-pressure fields.
    psi_r, psi_rr : ndarray, shape (n_nodes,)
        First and second derivatives with respect to ``rho`` of
        ``psi = Psi / (2 pi)``, the toroidal flux ``Psi`` divided by ``2 pi``
        (the paper's and DESC's ``psi``), in Wb. Signed: the sign follows the
        equilibrium code's own. Since ``rho = sqrt(psi / psi_b)``,
        ``psi_rr = 2 psi_b`` at every node, and it sets the field normalization
        ``B_N = |psi_rr| / a^2``. ``Psi`` itself is never needed.
    p, p_r : ndarray, shape (n_nodes,)
        **Pressure** in pascals and its radial derivative in Pa per unit rho.
        See the second trap below.
    finite_n_instability_drive : ndarray, shape (n_nodes,), optional
        The instability drive, in T A m^-1. Named to match DESC's own compute
        key, ``"finite-n instability drive"``. If omitted, supply
        ``J_cross_grad_rho`` and ``B_dot_grad_grad_rho`` instead and AGNI will
        form it; see :meth:`instability_drive`.
    J_cross_grad_rho : ndarray, shape (n_nodes, 3), optional
        ``J x grad(rho)`` in Cartesian components, A m^-3 (``J`` in A m^-2,
        ``grad(rho)`` in m^-1).
    B_dot_grad_grad_rho : ndarray, shape (n_nodes, 3), optional
        ``(B . grad) grad(rho)`` in Cartesian components, T m^-2.
    density : ndarray, shape (n_nodes,), optional
        Mass-density weight of the kinetic energy, e.g. ``ni / max(ni)``.
        Dimensionless. Every solver uses it; without it the weight is 1.
        ``gamma^2`` is then in units of ``B_N^2 / (mu_0 rho_0 a^2)``, with
        ``rho_0`` the mass density that a weight of 1 stands for: declare
        ``rho_0`` to convert the growth rate to s^-1.
    p_perp, p_par : ndarray, shape (n_nodes,), optional
        Perpendicular and parallel pressure, Pa. With these (and the six
        fields below) the solver assembles Bernstein's double-adiabatic energy
        principle instead of the isotropic one; ``p``, ``p_r`` and the
        instability drive are then ignored. See ``docs/theory.md``.
    grad_p_perp, grad_p_par : ndarray, shape (n_nodes, 3), optional
        Partial derivatives ``(d/drho, d/dtheta_PEST, d/dphi)`` of the two
        pressures at fixed PEST coordinates, Pa.
    grad_lnB : ndarray, shape (n_nodes, 3), optional
        The same three partial derivatives of ``ln |B|``.
    T_b : ndarray, shape (n_nodes, 3, 3), optional
        ``T[i, k] = e_i . d_k b``: covariant PEST basis vector ``e_i`` dotted
        with the partial derivative of the UNIT vector ``b = B / |B|`` along
        coordinate ``k``. Meters. ``B^i T[i, k] = 0`` is checked.
    J_sup_rho, J_sup_theta : ndarray, shape (n_nodes,), optional
        ``J . grad rho`` and ``J . grad theta_PEST``, A m^-3. Required together
        with the anisotropic-pressure fields above, or optionally supplied as a
        standalone pair for ``AssemblyConfig(formulation="direct_bfkk")``
        (otherwise ``direct_bfkk`` uses ``J^rho = 0`` and force-balance
        ``J^theta = iota J^zeta + p'/psi'``).
    phi_matrix : ndarray, shape (n_theta * n_zeta, n_theta * n_zeta), optional
        Vacuum response of the plasma boundary, in m: the periodic scalar
        potential on the rho = 1 shell is ``Phi = -phi_matrix @ B_n`` (exterior
        Neumann problem, ``B_n`` along the outward normal), so the vacuum energy
        is ``+(1/2mu_0) int B_n (phi_matrix @ B_n) dS >= 0``. Rows and columns are
        the outer shell's nodes, theta-outer and zeta-fastest. With it the
        problem is **free-boundary**: ``xi^rho`` on the outer shell is kept and
        the vacuum energy is added; without it ``xi^rho = 0`` there. DESC's is
        computed by ``from_desc(..., free_boundary=True)``. It is the response of
        ONE toroidal mode family (``phi_family``), so complex for a family
        ``0 < x < NFP / 2``.
    phi_family : int, optional
        The toroidal mode family ``x`` ``phi_matrix`` was computed for: boundary
        data ``exp(i x zeta)`` times a function of the field period. The family of
        the solve in 3D; on an axisymmetric basis, where each toroidal mode is its
        own family, ``AssemblyConfig.n_mode_axisym`` (checked there). Default 0,
        periodic data.
    validate : bool, optional
        Run :meth:`validate` in the constructor. Default True. Set False only
        when constructing from traced arrays inside a transformation, where the
        finiteness checks cannot be evaluated.

    Warnings
    --------
    **``a`` is not a free choice.** The eigenvalue is hypersensitive to the
    minor radius: it enters the normalization as ``B_N = |psi_rr| / a^2`` and
    the operator's terms carry ``a^2``, ``a^3`` and ``a^4``. Two different
    formulas in DESC -- the ``QuadratureGrid`` area integral and the
    ``LinearGrid`` boundary line integral -- give values of ``a`` that differ by
    **3.76%** on the shipped QH case, which moves lambda far more than any
    discretization error you will be chasing.

    Pin one definition. AGNI's is the **cross-section area integral**::

        A = (1 / n_zeta) * sum_zeta  integral_{S(zeta)} |e_rho x e_theta| dtheta drho
        a = sqrt(A / pi)

    i.e. the zeta-average of the enclosed constant-phi cross-sectional area,
    computed by direct area quadrature -- *not* by a boundary line integral, and
    *not* extrapolated from the outermost surface. ``a`` is an explicit field of
    this interface rather than something recomputed internally precisely so that
    an adapter must make this choice consciously.

    **Pressure, not kinetic energy.** ``p`` is the plasma pressure in pascals.
    Feeding a raw kinetic-energy density (e.g. ``(3/2) n T``, or a ``n*T`` in
    eV) into ``p`` is not caught: ``p`` enters the assembly linearly, so the
    matrix stays finite and the eigenvalue is wrong (``p`` and ``p_r`` scaled
    by 1000 on the shipped case move ``gamma^2`` from 2.3e-3 to 132); ``NaN`` is
    not a symptom to rely on. Convert to pressure first. :meth:`validate`
    asserts finiteness only.

    Examples
    --------
    >>> import numpy as np, agnimhd
    >>> n_rho, n_theta, n_zeta = 4, 6, 5
    >>> n = n_rho * n_theta * n_zeta
    >>> ones = np.ones(n)
    >>> eqd = agnimhd.EquilibriumData(          # doctest: +SKIP
    ...     n_rho=n_rho, n_theta=n_theta, n_zeta=n_zeta, a=0.5,
    ...     g_rr=ones, g_rv=0*ones, ..., finite_n_instability_drive=0*ones,
    ... )
    """

    def __init__(
        self,
        *,
        n_rho,
        n_theta,
        n_zeta,
        a,
        NFP=1,
        phi_family=0,
        validate=True,
        **fields,
    ):
        self.n_rho = check_posint(n_rho, "n_rho", False)
        self.n_theta = check_posint(n_theta, "n_theta", False)
        self.n_zeta = check_posint(n_zeta, "n_zeta", False)
        self.NFP = check_posint(NFP, "NFP", False)
        self.phi_family = int(phi_family)
        n_nodes = self.n_nodes

        missing = [k for k in REQUIRED_ARRAYS if k not in fields]
        errorif(
            bool(missing),
            ValueError,
            f"EquilibriumData is missing required field(s): {sorted(missing)}. "
            "See agnimhd.equilibrium.REQUIRED_ARRAYS and docs/interface.md.",
        )
        unknown = set(fields) - set(REQUIRED_ARRAYS) - set(OPTIONAL_ARRAYS)
        errorif(
            bool(unknown),
            ValueError,
            f"EquilibriumData got unknown field(s): {sorted(unknown)}. "
            "The contract is closed: adding a field here has no effect on the "
            "solver, so a typo would silently do nothing.",
        )

        for key in REQUIRED_ARRAYS:
            setattr(self, key, _as_1d(key, fields[key], n_nodes))

        for key in OPTIONAL_ARRAYS:
            val = fields.get(key, None)
            if val is None:
                setattr(self, key, None)
            elif key in SURFACE_ARRAYS:
                n_shell = self.n_theta * self.n_zeta
                # complex for a mode family 0 < x < NFP / 2
                dtype = jnp.complex128 if jnp.iscomplexobj(val) else jnp.float64
                arr = jnp.asarray(val, dtype=dtype)
                errorif(
                    arr.size != n_shell**2,
                    ValueError,
                    f"{key} has {arr.size} entries but the boundary shell has "
                    f"{n_shell} nodes; it must be ({n_shell}, {n_shell}), rows and "
                    "columns in the shell's theta-outer, zeta-fastest order.",
                )
                setattr(self, key, arr.reshape(n_shell, n_shell))
            elif key in _SHAPES:
                shape = (n_nodes,) + _SHAPES[key]
                setattr(self, key, jnp.asarray(val, dtype=jnp.float64).reshape(shape))
            else:
                setattr(self, key, _as_1d(key, val, n_nodes))

        given = [k for k in ANISOTROPY_ARRAYS if getattr(self, k) is not None]
        is_direct_current_pair = set(given) == {"J_sup_rho", "J_sup_theta"}
        errorif(
            given
            and not is_direct_current_pair
            and len(given) < len(ANISOTROPY_ARRAYS),
            ValueError,
            "the anisotropic-pressure fields are supplied together or not at "
            f"all; got {given}, missing "
            f"{sorted(set(ANISOTROPY_ARRAYS) - set(given))}.",
        )

        self.a = jnp.asarray(a, dtype=jnp.float64)

        errorif(
            self.finite_n_instability_drive is None
            and (self.J_cross_grad_rho is None or self.B_dot_grad_grad_rho is None),
            ValueError,
            "EquilibriumData needs the instability drive. Supply "
            "`finite_n_instability_drive` directly, or supply both "
            "`J_cross_grad_rho` and `B_dot_grad_grad_rho` and AGNI will form "
            "it. See EquilibriumData.instability_drive for the definition and "
            "the s -> rho substitution it depends on.",
        )

        if validate:
            self.validate()

    # -- structure ---------------------------------------------------------

    @property
    def n_nodes(self):
        """int : Total number of grid nodes, ``n_rho * n_theta * n_zeta``."""
        return self.n_rho * self.n_theta * self.n_zeta

    @property
    def resolution(self):
        """tuple of int : ``(n_rho, n_theta, n_zeta)``."""
        return (self.n_rho, self.n_theta, self.n_zeta)

    def reshape(self, arr):
        """Reshape a flat node array to ``(n_rho, n_theta, n_zeta)``.

        Parameters
        ----------
        arr : ndarray, shape (n_nodes,)

        Returns
        -------
        ndarray, shape (n_rho, n_theta, n_zeta)
        """
        return jnp.asarray(arr).reshape(self.n_rho, self.n_theta, self.n_zeta)

    def replace(self, **changes):
        """Return a copy with some fields replaced.

        Anything not named keeps its current value. Validation is skipped, so
        this is safe to call on traced values inside ``jax.grad``.

        Parameters
        ----------
        **changes
            Any constructor keyword.

        Returns
        -------
        EquilibriumData
        """
        kwargs = dict(
            n_rho=self.n_rho,
            n_theta=self.n_theta,
            n_zeta=self.n_zeta,
            NFP=self.NFP,
            a=self.a,
            phi_family=self.phi_family,
            validate=False,
        )
        for key in REQUIRED_ARRAYS + OPTIONAL_ARRAYS:
            val = getattr(self, key)
            if val is not None:
                kwargs[key] = val
        kwargs.update(changes)
        return EquilibriumData(**kwargs)

    # -- pytree ------------------------------------------------------------

    def tree_flatten(self):
        """Flatten to (leaves, aux) for JAX. Arrays and scalars are leaves."""
        keys = tuple(
            k for k in REQUIRED_ARRAYS + OPTIONAL_ARRAYS if getattr(self, k) is not None
        )
        leaves = tuple(getattr(self, k) for k in keys) + (self.a,)
        aux = (keys, self.n_rho, self.n_theta, self.n_zeta, self.NFP, self.phi_family)
        return leaves, aux

    @classmethod
    def tree_unflatten(cls, aux, leaves):
        """Rebuild from (aux, leaves). No validation: leaves may be tracers."""
        keys, n_rho, n_theta, n_zeta, NFP, phi_family = aux
        obj = object.__new__(cls)
        obj.n_rho, obj.n_theta, obj.n_zeta, obj.NFP = n_rho, n_theta, n_zeta, NFP
        obj.phi_family = phi_family
        for key, leaf in zip(keys, leaves[: len(keys)]):
            setattr(obj, key, leaf)
        for key in REQUIRED_ARRAYS + OPTIONAL_ARRAYS:
            if key not in keys:
                setattr(obj, key, None)
        obj.a = leaves[-1]
        return obj

    # -- physics -----------------------------------------------------------

    @property
    def anisotropic(self):
        """bool : True when the anisotropic-pressure fields are present."""
        return self.p_perp is not None

    @property
    def free_boundary(self):
        """bool : True when ``phi_matrix`` is present.

        The outer shell's ``xi^rho`` is then a degree of freedom and the vacuum
        energy is added to the operator; otherwise ``xi^rho = 0`` there.
        """
        return self.phi_matrix is not None

    def instability_drive(self):
        """Return the instability drive on the nodes, in T A m^-1.

        Uses the supplied ``finite_n_instability_drive`` if there is one,
        otherwise forms it from
        ``J_cross_grad_rho`` and ``B_dot_grad_grad_rho`` as

        .. math::

            \\mathrm{drive} = \\frac{2\\,
                (\\mathbf{J} \\times \\nabla\\rho) \\cdot
                (\\mathbf{B}\\cdot\\nabla)\\nabla\\rho}
                {(g^{\\rho\\rho})^2}

        Reference: D. V. Anderson et al., TERPSICHORE,
        doi:10.1007/978-1-4613-0659-7_8, Eq. (5) p. 162.

        Warnings
        --------
        **The paper writes this in terms of** ``s = rho**2``; **AGNI replaces
        every** ``s`` **with** ``rho``. That substitution is not a change of
        variable applied consistently -- it is a redefinition of the radial
        coordinate the whole functional is written in. Re-deriving the
        expression from the paper without making the same substitution produces
        a drive that is wrong by a rho-dependent factor of order two, which
        changes the eigenvalue's magnitude and can change its sign near
        marginality. If you are checking this term against the literature, check
        that first.

        Returns
        -------
        ndarray, shape (n_nodes,)
        """
        if self.finite_n_instability_drive is not None:
            return self.finite_n_instability_drive
        num = jnp.sum(self.J_cross_grad_rho * self.B_dot_grad_grad_rho, axis=-1)
        return 2.0 * num / self.g_sup_rr**2

    def current_consistency(self):
        """Relative L2 mismatch between force balance and supplied ``|J|^2``.

        With ``J^rho = 0``, reconstructs ``J^theta = iota * J^zeta + p_r / psi_r``
        and compares ``g_vv J^theta^2 + 2 g_vp J^theta J^zeta + g_pp J^zeta^2``
        with ``abs_J**2``; isotropic pressure only.

        Returns
        -------
        float
            ``||J_recon^2 - abs_J^2||_2 / ||abs_J^2||_2``.
        """
        errorif(
            self.anisotropic,
            ValueError,
            "current_consistency() applies to isotropic pressure only.",
        )
        j_theta = self.iota * self.J_sup_zeta + self.p_r / self.psi_r
        j2_recon = (
            self.g_vv * j_theta**2
            + 2.0 * self.g_vp * j_theta * self.J_sup_zeta
            + self.g_pp * self.J_sup_zeta**2
        )
        j2_abs = self.abs_J**2
        return float(jnp.linalg.norm(j2_recon - j2_abs) / jnp.linalg.norm(j2_abs))

    # -- validation --------------------------------------------------------

    def validate(self):
        """Check the data against the contract.

        Raises
        ------
        ValueError
            With a message naming the field and the likely cause.

        Notes
        -----
        Requires concrete (non-traced) arrays. Constructors called inside a JAX
        transformation should pass ``validate=False``.
        """
        errorif(
            min(self.n_rho, self.n_theta, self.n_zeta) < 1,
            ValueError,
            f"resolution must be positive, got {self.resolution}.",
        )
        errorif(
            self.n_rho < 3,
            ValueError,
            f"n_rho = {self.n_rho} is too small: the Dirichlet mask removes the "
            "innermost and outermost radial shells, leaving no interior "
            "xi^rho degrees of freedom. Use n_rho >= 3 to assemble at all, and "
            "see docs/options.md for the accuracy floor, which is much "
            "higher.",
        )

        for key in REQUIRED_ARRAYS:
            arr = np.asarray(getattr(self, key))
            bad = int(np.count_nonzero(~np.isfinite(arr)))
            if not bad:
                continue
            hint = ""
            if key in ("p", "p_r"):
                hint = " `p` must be PRESSURE in pascals; check its units."
            elif key == "sqrtg":
                hint = (
                    " A vanishing Jacobian usually means the node set includes "
                    "the magnetic axis (rho = 0). AGNI's radial nodes must be "
                    "strictly inside (0, 1]."
                )
            raise ValueError(f"{key} has {bad} non-finite entries of {arr.size}.{hint}")

        if self.density is not None:
            density = np.asarray(self.density)
            errorif(
                not np.all(np.isfinite(density) & (density > 0.0)),
                ValueError,
                "density weights the kinetic energy and must be finite and "
                "strictly positive; the mass whitening takes its square root.",
            )

        sqrtg = np.asarray(self.sqrtg)
        errorif(
            bool(np.any(sqrtg == 0.0)),
            ValueError,
            "sqrtg vanishes at "
            f"{int(np.count_nonzero(sqrtg == 0.0))} node(s). The solver "
            "divides by it; a node on the magnetic axis is the usual cause.",
        )
        errorif(
            bool(np.any(np.sign(sqrtg) != np.sign(sqrtg.flat[0]))),
            ValueError,
            "sqrtg changes sign across the grid, which means the PEST basis "
            "flips handedness somewhere. Check the sign convention of "
            "theta_PEST and phi in the adapter.",
        )
        errorif(
            bool(np.any(sqrtg < 0.0)),
            ValueError,
            "sqrtg is negative everywhere, so the coordinates are left-handed; "
            "it must be positive. Reorient the coordinates in the adapter "
            "rather than negating sqrtg alone.",
        )

        g_sup_rr = np.asarray(self.g_sup_rr)
        errorif(
            bool(np.any(g_sup_rr <= 0.0)),
            ValueError,
            "g_sup_rr must be strictly positive everywhere: it is "
            "|grad(rho)|^2. Non-positive entries mean the contravariant, not "
            "covariant, metric was supplied, or the sign was flipped.",
        )

        for key in ("g_rr", "g_vv", "g_pp"):
            arr = np.asarray(getattr(self, key))
            errorif(
                bool(np.any(arr <= 0.0)),
                ValueError,
                f"{key} is a diagonal covariant metric component and must be "
                "strictly positive. Non-positive entries usually mean the "
                "CONTRAVARIANT metric was supplied by mistake.",
            )

        iota = np.asarray(self.iota)
        errorif(
            bool(np.any(iota == 0.0)) and not bool(np.all(np.abs(iota) < 1e-12)),
            ValueError,
            "iota vanishes on some but not all nodes. AGNI's variable change "
            "divides by iota, so a partial zero has no meaning here.",
        )
        errorif(
            bool(np.all(np.abs(iota) < 1e-12)) and not self.anisotropic,
            NotImplementedError,
            "iota is zero everywhere (a mirror). The isotropic operator divides "
            "by iota in its compressibility terms and would give NaN; a mirror "
            "needs the anisotropic-pressure fields.",
        )

        drive = np.asarray(self.instability_drive())
        errorif(
            bool(np.any(~np.isfinite(drive))),
            ValueError,
            f"the instability drive has {int(np.count_nonzero(~np.isfinite(drive)))} "
            "non-finite entries. If it was derived from J_cross_grad_rho and "
            "B_dot_grad_grad_rho, check g_sup_rr for near-zero values, which "
            "the 1/(g^rr)^2 amplifies.",
        )

        if self.free_boundary:
            errorif(
                not np.all(np.isfinite(np.asarray(self.phi_matrix))),
                ValueError,
                "phi_matrix has non-finite entries.",
            )

        for key in ("J_sup_rho", "J_sup_theta"):
            val = getattr(self, key)
            if val is not None:
                errorif(
                    not np.all(np.isfinite(np.asarray(val))),
                    ValueError,
                    f"{key} has non-finite entries.",
                )

        if self.anisotropic:
            for key in ANISOTROPY_ARRAYS:
                arr = np.asarray(getattr(self, key))
                errorif(
                    not np.all(np.isfinite(arr)),
                    ValueError,
                    f"{key} has non-finite entries.",
                )
            # e_hat . d_k e_hat = 0, so B^i T_ik = (psi'/sqrt(g)) (iota T_vk +
            # T_pk) must vanish. An adapter that differentiates B instead of
            # the unit vector, or mixes up the two indices, fails this.
            T = np.asarray(self.T_b)
            res = np.abs(iota[:, None] * T[:, 1, :] + T[:, 2, :])
            scale = np.max(np.abs(T)) + 1e-300
            errorif(
                bool(np.max(res) > 1e-6 * scale),
                ValueError,
                "T_b fails B^i T_ik = 0 (max residual "
                f"{np.max(res) / scale:.2e} of max|T_b|). T_ik is e_i . d_k "
                "e_hat with e_hat the UNIT vector along B, i the covariant basis "
                "index and k the coordinate being differentiated.",
            )

        a = float(np.asarray(self.a))
        errorif(
            not (np.isfinite(a) and a > 0.0),
            ValueError,
            f"a must be finite and positive, got {a}.",
        )
        errorif(
            bool(np.any(np.asarray(self.psi_rr) == 0.0)),
            ValueError,
            "psi_rr must be nonzero: the normalization B_N = |psi_rr| / a^2 "
            "divides by it.",
        )
        return self

    # -- serialization -----------------------------------------------------

    def save(self, path, rho=None):
        """Write to a versioned ``.npz`` file.

        The format is a NumPy zip archive containing one array per field, the
        scalar ``a`` as a 0-d array, and the integers ``n_rho``, ``n_theta``,
        ``n_zeta``, ``NFP`` and ``format_version``. It is plain NumPy on
        purpose: HDF5 and NetCDF would each add a dependency, and the package's
        dependency set (jax, numpy, scipy, matfree) is a hard constraint.
        :func:`save_hdf5` is available when ``h5py`` is installed.

        Parameters
        ----------
        path : str or pathlib.Path
            Destination. ``.npz`` is appended if absent.
        rho : array_like, optional
            The radial nodes the arrays were evaluated on, e.g.
            ``basis.nodes_and_diffmat(NFP)[0]["rho"]``. Stored as an optional
            ``rho`` entry, with no change of ``format_version``; ``load`` ignores
            it, and :func:`agnimhd.load` then refuses a basis with other nodes.
            Without it only the resolution of a basis can be checked.

        Returns
        -------
        str
            The path written.
        """
        path = str(path)
        if not path.endswith(".npz"):
            path = path + ".npz"
        out = {
            "format_version": np.asarray(FORMAT_VERSION),
            "n_rho": np.asarray(self.n_rho),
            "n_theta": np.asarray(self.n_theta),
            "n_zeta": np.asarray(self.n_zeta),
            "NFP": np.asarray(self.NFP),
            "a": np.asarray(self.a),
        }
        if rho is not None:
            out["rho"] = np.asarray(rho, dtype=float)
        if self.phi_family:
            out["phi_family"] = np.asarray(self.phi_family)
        for key in REQUIRED_ARRAYS + OPTIONAL_ARRAYS:
            val = getattr(self, key)
            if val is not None:
                out[key] = np.asarray(val)
        np.savez_compressed(path, **out)
        return path

    @classmethod
    def load(cls, path, validate=True):
        """Read a file written by :meth:`save`.

        Parameters
        ----------
        path : str or pathlib.Path
        validate : bool
            Run :meth:`validate` after loading.

        Returns
        -------
        EquilibriumData

        Raises
        ------
        ValueError
            If the file's ``format_version`` is newer than this package knows.
        """
        with np.load(str(path)) as f:
            ver = int(f["format_version"])
            errorif(
                ver > FORMAT_VERSION,
                ValueError,
                f"{path} declares format_version {ver}, but this agnimhd "
                f"understands at most {FORMAT_VERSION}. Upgrade agnimhd.",
            )
            fields = {
                k: f[k] for k in REQUIRED_ARRAYS + OPTIONAL_ARRAYS if k in f.files
            }
            return cls(
                n_rho=int(f["n_rho"]),
                n_theta=int(f["n_theta"]),
                n_zeta=int(f["n_zeta"]),
                NFP=int(f["NFP"]),
                a=float(f["a"]),
                phi_family=int(f["phi_family"]) if "phi_family" in f.files else 0,
                validate=validate,
                **fields,
            )

    def save_hdf5(self, path):
        """Write to HDF5. Requires the optional ``h5py`` package.

        Same contents as :meth:`save`: one dataset per field, with the scalars
        and the format version as root attributes.

        Parameters
        ----------
        path : str or pathlib.Path

        Returns
        -------
        str

        Raises
        ------
        ImportError
            Naming ``h5py`` and this feature. HDF5 is genuinely optional -- the
            native format is ``.npz`` -- so this is an explicit capability
            check rather than a silent fallback.
        """
        try:
            import h5py
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "EquilibriumData.save_hdf5 needs the optional package 'h5py', "
                "which is not installed. `pip install h5py`, or use "
                "EquilibriumData.save, which writes the native .npz format and "
                "needs nothing beyond numpy."
            ) from exc
        path = str(path)
        with h5py.File(path, "w") as f:
            f.attrs["format_version"] = FORMAT_VERSION
            f.attrs["n_rho"] = self.n_rho
            f.attrs["n_theta"] = self.n_theta
            f.attrs["n_zeta"] = self.n_zeta
            f.attrs["NFP"] = self.NFP
            f.attrs["a"] = float(np.asarray(self.a))
            f.attrs["phi_family"] = self.phi_family
            for key in REQUIRED_ARRAYS + OPTIONAL_ARRAYS:
                val = getattr(self, key)
                if val is not None:
                    f.create_dataset(key, data=np.asarray(val))
        return path

    @classmethod
    def load_hdf5(cls, path, validate=True):
        """Read an HDF5 file written by :meth:`save_hdf5`.

        Parameters
        ----------
        path : str or pathlib.Path
        validate : bool

        Returns
        -------
        EquilibriumData

        Raises
        ------
        ImportError
            Naming ``h5py``.
        """
        try:
            import h5py
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "EquilibriumData.load_hdf5 needs the optional package 'h5py', "
                "which is not installed. `pip install h5py`, or use "
                "EquilibriumData.load on a native .npz file."
            ) from exc
        with h5py.File(str(path), "r") as f:
            ver = int(f.attrs["format_version"])
            errorif(
                ver > FORMAT_VERSION,
                ValueError,
                f"{path} declares format_version {ver}, but this agnimhd "
                f"understands at most {FORMAT_VERSION}.",
            )
            fields = {k: f[k][()] for k in REQUIRED_ARRAYS + OPTIONAL_ARRAYS if k in f}
            return cls(
                n_rho=int(f.attrs["n_rho"]),
                n_theta=int(f.attrs["n_theta"]),
                n_zeta=int(f.attrs["n_zeta"]),
                NFP=int(f.attrs["NFP"]),
                a=float(f.attrs["a"]),
                phi_family=int(f.attrs.get("phi_family", 0)),
                validate=validate,
                **fields,
            )

    def __repr__(self):
        """Short summary."""
        return (
            f"EquilibriumData(n_rho={self.n_rho}, n_theta={self.n_theta}, "
            f"n_zeta={self.n_zeta}, NFP={self.NFP}, "
            f"a={float(np.asarray(self.a)):.6g})"
        )
