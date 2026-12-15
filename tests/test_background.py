"""
The growth factors, on top of cosmoprimo's background.

The first order one is cosmoprimo's own, untouched, so what is tested here is what jaxsim adds: the
second and third order factors, their consistency with the ODE they solve, and the inverse used by
the solvers. An exact Einstein-de Sitter universe is not reachable through cosmoprimo (radiation and
neutrinos do not switch off), so the Einstein-de Sitter coefficients are checked as the high
redshift *limit* rather than exactly.
"""
import numpy as np
from jax import config
config.update('jax_enable_x64', True)
import jax
from jax import numpy as jnp

from jaxsim import Background
from jaxsim.background import ORDERS, ORDER_POWERS, ORDER_EDS


def make_cosmology(Omega_m=0.31, h=0.6736, Omega_b=0.05, **kwargs):
    """A cosmoprimo cosmology on a jax-native engine, so the background stays differentiable."""
    from cosmoprimo import Cosmology
    return Cosmology(Omega_cdm=Omega_m - Omega_b, Omega_b=Omega_b, h=h, engine='eisenstein_hu', **kwargs)


def test_first_order_is_cosmoprimo():
    """The first order growth factor is cosmoprimo's ODE solution, not a reimplementation of it."""
    from cosmoprimo.cosmology import DefaultBackground
    cosmo = make_cosmology()
    background = Background(cosmo, mass='m')
    z = np.linspace(0., 5., 20)
    # against DefaultBackground's own solution: the engine here replaces it by a fitting formula,
    # which the higher orders could not be made consistent with
    ref = np.asarray(DefaultBackground.growth_factor(cosmo.get_background(), z, mass='m'))
    assert np.allclose(np.asarray(background.growth_factor(z)), ref, rtol=1e-10)
    ref = np.asarray(DefaultBackground.growth_rate(cosmo.get_background(), z, mass='m'))
    assert np.allclose(np.asarray(background.growth_rate(z)), ref, rtol=1e-10)


def test_eds_limit():
    """Deep in matter domination every D_n / D_1^n tends to its Einstein-de Sitter coefficient."""
    background = Background(make_cosmology(), mass='m')
    z = 30.
    D1 = background.growth_factor(z)
    for order, power, eds in zip(ORDERS, ORDER_POWERS, ORDER_EDS):
        ratio = float(background.growth_factor(z, order=order) / D1**power)
        print('D{} / D1^{:d} = {:+.5f} at z = {:.0f}, Einstein-de Sitter {:+.5f}'.format(order, power, ratio, z, eds))
        assert np.allclose(ratio, eds, rtol=3e-3)
        # the rate tends to n times the first order one --- not to n itself: radiation keeps f_1
        # a per cent below 1 even deep in matter domination
        ratio = float(background.growth_rate(z, order=order) / background.growth_rate(z))
        assert np.allclose(ratio, power, rtol=3e-3)


def test_ratio():
    """D2 / D1^2 is close to, but not exactly, -3/7 in LCDM, and drifts the right way."""
    background = Background(make_cosmology(), mass='m')
    z = np.linspace(0., 3., 10)
    ratio = np.asarray(background.growth_factor(z, order=2) / background.growth_factor(z)**2)
    print('D2 / D1^2 = {:.4f} at z = 0, vs -3/7 = {:.4f}'.format(ratio[0], -3. / 7.))
    assert np.all(ratio < -3. / 7.) and np.all(ratio > -0.45)
    assert np.all(np.diff(ratio) > 0.)  # tends to the Einstein-de Sitter value at high redshift


def test_ode():
    """Each growth factor solves its own equation: check dD/dlna against the tabulated rate."""
    background = Background(make_cosmology(), mass='m')
    z, D, f = background._growth_tables()
    lna = np.log(1. / (1. + np.asarray(z)))
    for order, index in zip(ORDERS, range(len(ORDERS))):
        Dn, fn = np.asarray(D[index]), np.asarray(f[index])
        # differenced in log: exact for a power law, so this tests the ODE and not the finite difference
        assert np.allclose(np.gradient(np.log(np.abs(Dn)), lna)[2:-2], fn[2:-2], rtol=1e-3)


def test_roundtrip():
    """The growth factor is the solvers' time variable, hence must be invertible."""
    background = Background(make_cosmology(), mass='m')
    z = np.linspace(0., 5., 50)
    back = np.asarray(background.redshift_at_growth(background.growth_factor(z)))
    # compared in scale factor: a relative tolerance on redshift is meaningless where z passes through 0
    assert np.allclose(1. / (1. + back), 1. / (1. + z), rtol=1e-3)
    # and D_n as a function of D_1 must agree with D_n as a function of z
    growth = background.growth_factor(z)
    for order in [2, '3a']:
        assert np.allclose(np.asarray(background.growth_factor_at_growth(growth, order=order)),
                           np.asarray(background.growth_factor(z, order=order)), rtol=1e-3)


def test_distance():
    """The comoving distance is cosmoprimo's; only its inverse is added here."""
    cosmo = make_cosmology()
    background = Background(cosmo)
    z = np.linspace(0.1, 3., 20)
    chi = background.comoving_radial_distance(z)
    assert np.allclose(np.asarray(chi), np.asarray(cosmo.get_background().comoving_radial_distance(z)), rtol=1e-6)
    assert np.allclose(np.asarray(background.redshift_at_distance(chi)), z, rtol=1e-4)
    # close to z = 0 the two differ, jaxsim forcing cosmoprimo down its jax path (so that the
    # background can be evaluated at traced redshifts) and the two integrate the distance differently
    # there: a relative difference, on a distance going to zero, but well under a hundredth of a Mpc/h
    z = np.array([0.001, 0.01, 0.05])
    diff = np.abs(np.asarray(background.comoving_radial_distance(z))
                  - np.asarray(cosmo.get_background().comoving_radial_distance(z)))
    print('comoving distance vs cosmoprimo, close to z = 0: {:.1e} Mpc/h at most'.format(diff.max()))
    assert np.all(diff < 0.05)


def test_early_start():
    """Below the first node of the grid, a = 1 / 501, every order continues as its power law."""
    background = Background(make_cosmology(), mass='m')
    amin = float(1. / (1. + background._growth_tables()[0][0]))
    print('growth grid starts at a = {:.6f} (z = {:.1f})'.format(amin, 1. / amin - 1.))
    a = np.array([1e-3, 1.5e-3, amin])
    z = 1. / a - 1.
    D1 = np.asarray(background.growth_factor(z))
    assert np.all(np.isfinite(D1)) and np.all(D1 > 0.)
    # D_1 goes as a, so the ratio is the one held at the first node --- and D_n / D_1^n with it
    assert np.allclose(D1 / a, D1[-1] / amin, rtol=1e-10)
    assert np.allclose(np.asarray(background.growth_rate(z)), background.growth_rate(1. / amin - 1.), rtol=1e-10)
    for order, power, eds in zip(ORDERS, ORDER_POWERS, ORDER_EDS):
        Dn = np.asarray(background.growth_factor(z, order=order))
        assert np.all(np.isfinite(Dn))
        assert np.allclose(Dn / D1**power, eds, rtol=3e-3)
    # and the inverse follows, so that a solver started there knows where it is
    assert np.allclose(np.asarray(background.redshift_at_growth(D1)), z, rtol=1e-6)


def test_jit():
    """Growth factors are jit-able and differentiable w.r.t. cosmological parameters."""

    @jax.jit
    def growth(Omega_m, z=1., order=2):
        return Background(make_cosmology(Omega_m=Omega_m), mass='m').growth_factor(z, order=order)

    value = growth(0.3)
    grad = jax.grad(growth)(0.3)
    eps = 1e-4
    ref = (growth(0.3 + eps) - growth(0.3 - eps)) / (2. * eps)
    print('dD2 / dOmega_m = {:.5f}, finite differences {:.5f}'.format(grad, ref))
    assert np.allclose(grad, ref, rtol=1e-3)


if __name__ == '__main__':
    test_first_order_is_cosmoprimo()
    test_eds_limit()
    test_ratio()
    test_ode()
    test_roundtrip()
    test_distance()
    test_early_start()
    test_jit()
    print('background tests passed')
