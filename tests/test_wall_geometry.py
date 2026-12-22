"""Pure geometry tests for :class:`agnimhd.FourierWall`.

No DESC required.
"""

import inspect

import numpy as np
import pytest

from agnimhd import FourierWall


def test_wall_orientation_and_aspect_ratio():
    """Clockwise (DESC) and counter-clockwise (VMEC) walls share outward normals."""
    walls = (
        FourierWall.circular_torus(R0=1.0, a_wall=0.2),
        FourierWall(m=(0, 1), n=(0, 0), R_cos=(1.0, 0.2), Z_sin=(0.0, 0.2)),
    )
    th = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    ze = np.zeros_like(th)
    for wall in walls:
        g = wall.geometry(th, ze)
        nv = g["e_theta_PEST x e_phi|r,v"]
        assert nv[0, 0] > 0.0 and abs(nv[0, 2]) < 1e-14
        assert nv[8, 0] < 0.0 and abs(nv[8, 2]) < 1e-14
        assert np.all((g["R"] - 1.0) * nv[:, 0] + g["Z"] * nv[:, 2] > 0.0)

    wall = FourierWall.circular_torus(R0=3.0, a_wall=0.4)
    np.testing.assert_allclose(
        wall.aspect_ratio_params(), 3.0 / 0.4 + 0.4 / (2.0 * 3.0), atol=1e-14
    )


def test_wall_shaped_axisymmetric_and_3d_geometry():
    """Shaped axisymmetric and 3-D stellarator-symmetric walls and NFP checks."""
    wall_2d = FourierWall(
        m=(0, 1, 2), n=(0, 0, 0), R_cos=(2.0, 0.45, 0.04), Z_sin=(0.0, -0.55, 0.0)
    )
    assert wall_2d.is_axisymmetric and wall_2d.stellsym
    wall_2d.check_nfp(4)
    u = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    g = wall_2d.geometry(u, np.zeros_like(u))
    np.testing.assert_allclose(
        g["R"], 2.0 + 0.45 * np.cos(u) + 0.04 * np.cos(2.0 * u), atol=1e-14
    )
    np.testing.assert_allclose(g["Z"], -0.55 * np.sin(u), atol=1e-14)

    wall_3d = FourierWall(
        m=(0, 1, 1), n=(0, 0, 4), R_cos=(3.0, 0.5, 0.05), Z_sin=(0.0, -0.55, -0.04)
    )
    assert (not wall_3d.is_axisymmetric) and wall_3d.stellsym
    wall_3d.check_nfp(4)
    with pytest.raises(ValueError, match="NFP"):
        wall_3d.check_nfp(3)


def test_wall_rejects_invalid_inputs():
    """Reject non-integer modes, mismatched/nonfinite coefficients, and bad radii."""
    for bad in (0.5, True, np.nan, "1"):
        with pytest.raises(ValueError, match="integer"):
            FourierWall((0, 1, bad), (0, 0, 0), (3, 0.5, 0.02), (0, -0.5, -0.02))
        with pytest.raises(ValueError, match="integer"):
            FourierWall((0, 1, 1), (0, 0, bad), (3, 0.5, 0.02), (0, -0.5, -0.02))
    wall = FourierWall((0.0, np.int64(-1)), (0, 0.0), (3, 0.5), (0, 0.5))
    assert wall.m == (0, -1) and wall.n == (0, 0)

    with pytest.raises(ValueError, match="at least one mode"):
        FourierWall((), (), (), ())
    with pytest.raises(ValueError, match="same length"):
        FourierWall((0, 1), (0,), (2, 1), (0, 1))
    with pytest.raises(ValueError, match="R_sin length"):
        FourierWall((0, 1), (0, 0), (2, 1), (0, 1), R_sin=(0,))
    with pytest.raises(ValueError, match="coefficients must all be finite"):
        FourierWall((0, 1), (0, 0), (2, 1), (0, 1), Z_cos=(0, np.nan))
    with pytest.raises(ValueError, match="circular_torus"):
        FourierWall.circular_torus(R0=1.0, a_wall=1.2)
    with pytest.raises(ValueError, match="st, sz, q"):
        FourierWall.circular_torus(R0=2.0, a_wall=0.5, st=6)
    assert "_outward_sign" not in inspect.signature(FourierWall).parameters


def test_wall_rejects_degenerate_and_self_intersecting_sections():
    """Reject R <= 0, vanishing Jacobian/volume, and 2-D/3-D self-crossings."""
    a1, a4 = np.pi / 64.0, np.pi / 32.0
    cases = [
        (
            "R <= 0",
            dict(
                m=(0, 1),
                n=(0, 0),
                R_cos=(0.9999, np.cos(a1)),
                Z_sin=(0.0, -np.cos(a1)),
                R_sin=(0.0, np.sin(a1)),
                Z_cos=(0.0, np.sin(a1)),
            ),
        ),
        ("vanishing surface Jacobian", dict(m=(0,), n=(0,), R_cos=(2,), Z_sin=(0,))),
        (
            "zero enclosed volume",
            dict(m=(0, 1, 3), n=(0, 0, 0), R_cos=(0.2, 0.04, 0), Z_sin=(0, 0, 0.04)),
        ),
        (
            "self-intersects",
            dict(
                m=(0, 1, 2), n=(0, 0, 0), R_cos=(2.0, 0.3, 0.5), Z_sin=(0.0, 0.3, 0.5)
            ),
        ),
        (
            "self-intersects",
            dict(
                m=(0, 1, 1, 1),
                n=(0, 0, 1, -1),
                R_cos=(4.0, 1.0, 0.5 * np.cos(a4), 0.5 * np.cos(a4)),
                Z_sin=(0.0, 0.5, 0.0, 0.0),
                R_sin=(0.0, 0.0, -0.5 * np.sin(a4), 0.5 * np.sin(a4)),
            ),
        ),
    ]
    for pattern, kwargs in cases:
        with pytest.raises(ValueError, match=pattern):
            FourierWall(**kwargs)


def test_wall_check_encloses():
    """Strict interior points pass; boundary, outside, and nonfinite points fail."""
    w_circ = FourierWall.circular_torus(R0=2.0, a_wall=0.5)
    w_circ.check_encloses([2.0, 2.2, 1.8], [0.0, 1.0, 2.0], [0.0, 0.2, -0.2])
    for R, phi, Z, pat in (
        ([2.0, 2.6], [0.0, 0.0], [0.0, 0.0], "does not strictly enclose"),
        ([2.5], [0.0], [0.0], "does not strictly enclose"),
        ([np.nan], [0.0], [0.0], "finite"),
        ([2.0], [np.inf], [0.0], "finite"),
        ([], [], [], "non-empty"),
    ):
        with pytest.raises(ValueError, match=pat):
            w_circ.check_encloses(R, phi, Z)

    w3d = FourierWall(
        m=(0, 1, 1), n=(0, 0, 5), R_cos=(1.0, 0.2, 0.01), Z_sin=(0.0, 0.2, 0.01)
    )
    w3d.check_encloses([1.0, 1.05], [0.0, 0.3], [0.0, 0.05])
    with pytest.raises(ValueError, match="does not strictly enclose"):
        w3d.check_encloses([1.3], [0.0], [0.0])


def test_wall_rejects_outside_concave_chord_point():
    """Adaptive chord refinement rejects a point inside a concave bean's sagitta."""
    wall = FourierWall(
        m=(0, 1, 2), n=(0, 0, 0), R_cos=(3.0, 0.5, 0.18), Z_sin=(0.0, -0.7, 0.0)
    )
    th = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
    g = wall.geometry(np.array([th[64], th[65]]), np.zeros(2))
    r = float(0.5 * (g["R"][0] + g["R"][1]) + 1e-5)
    z = float(0.5 * (g["Z"][0] + g["Z"][1]))
    with pytest.raises(ValueError, match="does not strictly enclose"):
        wall.check_encloses([r], [0.0], [z])
