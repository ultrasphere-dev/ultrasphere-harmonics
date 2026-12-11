from collections.abc import Mapping
from typing import Any

import array_api_extra as xpx
import array_api_random as xpr
import pytest
from array_api._2024_12 import Array, ArrayNamespaceFull
from array_api_compat import to_device
from scipy.special import sph_harm_y_all
from ultrasphere import (
    SphericalCoordinates,
    create_hopf,
    create_spherical,
    create_standard,
    integrate,
)

from ultrasphere_harmonics._core import Phase, harmonics
from ultrasphere_harmonics._core._flatten import flatten_harmonics
from ultrasphere_harmonics._ndim import harm_n_ndim_le


@pytest.mark.parametrize(
    "c",
    [
        (create_spherical()),
        (create_standard(3)),
        (create_hopf(2)),
    ],
)
@pytest.mark.parametrize("n_end", [4])
@pytest.mark.parametrize("phase", Phase.all())
def test_harmonics_orthogonal[TSpherical, TCartesian](
    c: SphericalCoordinates[TSpherical, TCartesian],
    n_end: int,
    phase: Phase,
    xp: ArrayNamespaceFull,
    device: Any,
    dtype: Any,
) -> None:
    expected = xp.eye(
        int(harm_n_ndim_le(n_end, c_ndim=c.c_ndim)),
        device=device,
        dtype=xp.result_type(dtype, xp.complex64),
    )

    def f(s: Mapping[TSpherical, Array]) -> Array:
        Y = harmonics(
            c,
            s,
            n_end=n_end,
            phase=phase,
            concat=True,
            expand_dims=True,
        )
        return Y[..., :, None] * xp.conj(Y[..., None, :])

    actual = integrate(c, f, False, 2 * n_end - 1, xp=xp, device=device, dtype=dtype)
    assert xp.all(xpx.isclose(actual, expected, rtol=1e-6, atol=1e-6))


@pytest.mark.parametrize("n_end", [1, 2, 12])  # scipy does not support n_end == 0
def test_match_scipy(n_end: int, xp: ArrayNamespaceFull, device: Any, dtype: Any) -> None:
    if device != "cpu":
        pytest.skip("sph_harm_y_all only supports CPU")
    if dtype != xp.float64:
        pytest.skip("sph_harm_y_all only supports float64")
    c = create_spherical()
    shape = ()
    x = xpr.uniform(0, (c.c_ndim, *shape), low=-1, high=1, xp=xp, device=device, dtype=dtype)
    x_spherical = c.from_cartesian(x)
    expected = sph_harm_y_all(
        n_end - 1,
        n_end - 1,
        to_device(x_spherical["theta"], "cpu"),
        to_device(x_spherical["phi"], "cpu"),
    )
    expected = xp.moveaxis(xp.asarray(expected), (0, 1), (-2, -1))
    expected = flatten_harmonics(
        c,
        expected,
    )
    actual = harmonics(
        c,
        x_spherical,
        n_end=n_end,
        phase=Phase.NEGATIVE_LEGENDRE | Phase.CONDON_SHORTLEY,
        concat=True,
        expand_dims=True,
        flatten=True,
    )
    assert xp.all(xpx.isclose(actual, expected, rtol=1e-3, atol=1e-3))
