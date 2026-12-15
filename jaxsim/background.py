r"""
Background cosmology: :mod:`cosmoprimo`'s, extended with the second and third order growth factors.

:math:`D_{1}` is bit-for-bit :mod:`cosmoprimo`'s, and the higher orders are consistent with it by construction.
"""
# Background subclasses cosmoprimo's DefaultBackground, which is differentiable with respect to the cosmological parameters,
# and augments its ODE system with the higher order growth factors, integrated on the same grid, with the same coefficients and solver.

import numpy as np
import jax
from jax import numpy as jnp

from cosmoprimo.cosmology import DefaultBackground, _GROWTH_ZMAX
from cosmoprimo.jax import odeint


# The growth factors, in the order they are stored: first, second, and the three third order ones.
# ORDER_POWERS is the power of D_1 each goes as deep in matter domination.
ORDERS = (1, 2, '3a', '3b', '3c')
ORDER_POWERS = (1, 2, 3, 3, 3)
# Einstein-de Sitter coefficients, which set the initial conditions deep in matter domination
ORDER_EDS = (1., -3. / 7., -1. / 3., 10. / 21., -1. / 7.)


def _order_index(order):
    """Index of a growth factor, from 1, 2, '3a', '3b' or '3c'."""
    try:
        return ORDERS.index(order)
    except ValueError:
        raise ValueError('unknown order {!r}, choose from {}'.format(order, list(ORDERS)))


class Background(DefaultBackground):
    r"""
    :mod:`cosmoprimo`'s background, with the growth factors of second and third order.

    Everything else --- :meth:`efunc`, :meth:`Omega_m`, :meth:`comoving_radial_distance`, the
    densities --- is inherited unchanged, and so are :mod:`cosmoprimo`'s conventions: every function
    takes a redshift, and the densities today are ``Omega0_*``.

    The growth factors of all orders are reached through a single ``order`` keyword, 1, 2, or one of
    ``'3a'``, ``'3b'``, ``'3c'`` --- third order has three of them, multiplying the three displacement
    fields of :func:`~jaxsim.lpt.compute_lpt3_sources`. Deep in matter domination they go as
    :math:`D_{1}^{n}`, with the Einstein-de Sitter coefficients :data:`ORDER_EDS`.

    Every order, the first included, is the solution of the same ODE system: exactly what the ``class`` engine gives,
    even with engines whose :meth:`~cosmoprimo.cosmology.DefaultBackground.growth_factor` is a fitting formula.

    Parameters
    ----------
    cosmo : cosmoprimo.Cosmology, cosmoprimo engine
        Cosmology.
    mass : str, default='cb'
        What clusters: 'cb' for cold dark matter and baryons only (massive neutrinos being smooth, as AbacusSummit treats them),
        or 'm' to include massive neutrinos.
    """
    # Fitting formulae (eisenstein_hu, bbks, camb engines) differ from the ODE solution by about a part in a thousand,
    # and the higher orders are sourced by D1: mixing the two would make D2 / D1^2 inconsistent at that level.
    def __init__(self, cosmo, mass: str='cb'):
        super().__init__(getattr(cosmo, 'engine', cosmo))
        # cosmoprimo routes its array operations through _np, and picks numpy whenever the cosmological parameters are plain floats.
        # Here the background is evaluated at traced redshifts, inside the jitted solvers of jaxsim.nbody, so it must be jax throughout.
        self._np, self._use_jax = jnp, True
        self.mass = mass
        self._growth_tables()  # eagerly: solved inside a jit trace, the tables would be tracers

    def tree_flatten(self):
        # `mass` is a string: it labels the tables, it is not one of their leaves
        children, aux_data = super().tree_flatten()
        aux_data['mass'] = children[0].pop('mass')
        return children, aux_data

    def _growth_tables(self, mass=None):
        r"""
        Solve for the growth factors of every order, from the redshift where cosmoprimo starts its own :math:`D_{1}`.

        The first order equation is :math:`D^{\prime\prime} = f_{2} D + f_{1} D^{\prime}`, with
        :math:`^{\prime} = d / d \ln a`, :math:`f_{1} = -\nu` and :math:`f_{2} = \frac{3}{2} \Omega`;
        the higher orders add a source to it,

        .. math::

            D_{2}^{\prime\prime} &= f_{2} D_{2} + f_{1} D_{2}^{\prime} - f_{2} D_{1}^{2}, \\
            D_{3a}^{\prime\prime} &= \ldots - 2 f_{2} D_{1}^{3}, \\
            D_{3b}^{\prime\prime} &= \ldots - \frac{20}{3} f_{2} D_{1} D_{2}, \\
            D_{3c}^{\prime\prime} &= \ldots + 2 f_{2} D_{1} D_{2},

        which reproduce the Einstein-de Sitter values of :data:`ORDER_EDS`.

        Returns
        -------
        z, D, f : the redshifts of the grid (decreasing, i.e. in order of increasing scale factor),
            and the growth factors and rates, one array per entry of :data:`ORDERS`, normalized
            such that :math:`D_{1}(z = 0) = 1`.
        """
        mass = self.mass if mass is None else mass
        name = '_jaxsim_growth_{}'.format(mass)
        if name in self._cache:
            return self._cache[name]

        if mass == 'm':
            Omega_mass = self.Omega_m
        elif mass == 'cb':
            Omega_mass = lambda z: self.Omega_cdm(z) + self.Omega_b(z)
        else:
            raise ValueError("mass must be one of ['m', 'cb']")

        # Exactly cosmoprimo's coefficients, so that D1 comes out identical to its own
        def f1(eta):
            z = self._np.exp(-eta) - 1.
            w_fld = self.w0_fld + z / (1. + z) * self.wa_fld
            adotdot_over_a_over_H2 = -1. / 2. * (1. - self.Omega_k(z) + self.Omega_r(z) + 3 * w_fld * self.Omega_de(z))
            return -1. - adotdot_over_a_over_H2

        def f2(eta):
            z = self._np.exp(-eta) - 1.
            return 3. / 2. * Omega_mass(z)

        def equations(y, eta):
            D1, dD1, D2, dD2, D3a, dD3a, D3b, dD3b, D3c, dD3c = y
            coefficient1, coefficient2 = f1(eta), f2(eta)
            # First order system for (D, dD / dln a), with a source term
            grow = lambda D, dD, source: (dD, coefficient2 * D + coefficient1 * dD + source)
            return self._np.array([*grow(D1, dD1, 0.),
                                   *grow(D2, dD2, -coefficient2 * D1**2),
                                   *grow(D3a, dD3a, -2. * coefficient2 * D1**3),
                                   *grow(D3b, dD3b, -20. / 3. * coefficient2 * D1 * D2),
                                   *grow(D3c, dD3c, 2. * coefficient2 * D1 * D2)])

        # The first node must be that of DefaultBackground.growth_factor: both impose D = D' = a there, which radiation makes slightly wrong,
        # so that different starts give different D1 (0.8% at z = 402 between starts at z = 402 and 500)
        eta = np.linspace(-np.log(1. + _GROWTH_ZMAX) - 1e-6, 0., 512)
        a0 = np.exp(eta[0])
        # In matter domination D_n = c_n a^n, hence dD_n / dln a = n D_n
        y0 = []
        for coeff, power in zip(ORDER_EDS, ORDER_POWERS):
            y0 += [coeff * a0**power, power * coeff * a0**power]
        y = odeint(equations, self._np.array(y0), eta)
        D = [y[:, 2 * i] for i in range(len(ORDERS))]
        f = [y[:, 2 * i + 1] / y[:, 2 * i] for i in range(len(ORDERS))]
        # Normalize such that D1(z = 0) = 1, which leaves D_n / D_1^n untouched
        norm = D[0][-1]
        D = [Dn / norm**power for Dn, power in zip(D, ORDER_POWERS)]
        z = self._np.exp(-eta) - 1.
        tables = (z, D, f)
        # Only concrete tables are cached: computed inside a jit trace, they would be tracers of it, and leak into whatever is traced next
        if not any(isinstance(value, jax.core.Tracer) for value in (z, *D, *f)):
            self._cache[name] = tables
        return tables

    def growth_factor(self, z, order=1, mass=None, znorm=None):
        r"""
        Growth factor :math:`D_{n}(z)`, normalized such that :math:`D_{1}(z = 0) = 1`.

        Zero at infinite redshift, which is where a particle mesh run may start.
        """
        def evaluate(z):
            if order == 1:
                # DefaultBackground's ODE, not an engine's fitting formula: the higher orders are
                # sourced by this D1, and must be consistent with it. Its grid stops where ours does,
                # and its cubic interpolator returns nan beyond it, so continue it by hand.
                zclip = _clip_to_table(z, self._growth_tables(mass=mass)[0])
                growth = DefaultBackground.growth_factor(self, zclip, mass=self.mass if mass is None else mass, znorm=znorm)
                return growth * _scale_factor(z) / _scale_factor(zclip)
            ztable, D, _ = self._growth_tables(mass=mass)
            return _interp_scaled(z, ztable, D[_order_index(order)], ORDER_POWERS[_order_index(order)])

        return _at_infinite_redshift(z, evaluate, 0.)

    def growth_rate(self, z, order=1, mass=None):
        r"""Growth rate :math:`f_{n}(z) = d \ln D_{n} / d \ln a`."""
        if order == 1:
            zclip = _clip_to_table(z, self._growth_tables(mass=mass)[0])  # f_1 = 1 beyond the grid, where D_1 goes as a
            return DefaultBackground.growth_rate(self, zclip, mass=self.mass if mass is None else mass)
        ztable, _, f = self._growth_tables(mass=mass)
        return jnp.interp(_scale_factor(z), _scale_factor(ztable), f[_order_index(order)])

    def dgrowth_dgrowth(self, z, order=2, mass=None):
        r"""
        :math:`d D_{n} / d D_{1} = D_{n} f_{n} / (D_{1} f_{1})`.

        At infinite redshift it goes as :math:`D_{1}^{n - 1}`, hence vanishes beyond first order,
        where it is one.
        """
        def evaluate(z):
            numerator = self.growth_factor(z, order=order, mass=mass) * self.growth_rate(z, order=order, mass=mass)
            denominator = self.growth_factor(z, order=1, mass=mass) * self.growth_rate(z, order=1, mass=mass)
            return numerator / denominator

        return _at_infinite_redshift(z, evaluate, 1. if _order_index(order) == 0 else 0.)

    # The growth factor is the time variable of the solvers, hence the need to invert it
    def redshift_at_growth(self, growth, mass=None):
        r"""Redshift at input :math:`D_{1}`, the inverse of :meth:`growth_factor`."""
        ztable, D, _ = self._growth_tables(mass=mass)
        # The scale factor is interpolated rather than the redshift, which diverges: D1 is proportional to it in matter domination,
        # so a linear interpolant is exact there. D1 increases with the scale factor, which is the order the tables are in.
        return 1. / _interp_scaled(growth, D[0], 1. / (1. + ztable), 1, increasing=True) - 1.

    def growth_factor_at_growth(self, growth, order=2, mass=None):
        r""":math:`D_{n}` as a function of :math:`D_{1}`."""
        _, D, _ = self._growth_tables(mass=mass)
        index = _order_index(order)
        return _interp_scaled(growth, D[0], D[index], ORDER_POWERS[index], increasing=True)

    def dgrowth_dgrowth_at_growth(self, growth, order=2, mass=None):
        r""":math:`d D_{n} / d D_{1}` as a function of :math:`D_{1}`."""
        # Interpolated against D1 directly, rather than through redshift_at_growth: the solvers difference this over a step,
        # and a round trip through redshift would leave the kinks of one interpolant inside the derivative of another.
        _, D, f = self._growth_tables(mass=mass)
        index = _order_index(order)
        ratio = D[index] * f[index] / (D[0] * f[0])  # a power law D_1^(n - 1) in matter domination
        return _interp_scaled(growth, D[0], ratio, ORDER_POWERS[index] - 1, increasing=True)

    def redshift_at_distance(self, distance, zmax: float=10., steps: int=2048):
        """Redshift at input comoving radial distance, the inverse of :meth:`comoving_radial_distance`."""
        z = jnp.linspace(0., zmax, steps)
        return jnp.interp(distance, self.comoving_radial_distance(z), z)


def _at_infinite_redshift(z, fun, limit):
    """Evaluate ``fun`` at a redshift that may be infinite, where it is ``limit``."""
    # a = 0 is where a particle mesh run starts, so that its first step reproduces 2LPT.
    # The redshift is sanitized on the way in as well as out, so that neither the value nor its gradient
    # picks up the nan an interpolator returns beyond its last node.
    z = jnp.asarray(z)
    infinite = jnp.isinf(z)
    return jnp.where(infinite, limit, fun(jnp.where(infinite, 0., z)))


def _clip_to_table(z, ztable):
    r"""Clip a redshift to the first node of the growth grid, the highest redshift of cosmoprimo's growth factor (:math:`z = 500`)."""
    # The grid starts deep enough in matter domination for the Einstein-de Sitter initial condition D_n = c_n a^n to hold,
    # and earlier radiation would make that initial condition wrong. Below the first node every growth factor is therefore
    # continued by the power law it was started with, which _interp_scaled does for the higher orders by clamping.
    # The first order comes from cosmoprimo, whose interpolator returns nan outside its range: it is clipped here,
    # and rescaled by a / a_min on the way out. Otherwise a run started at, say, a = 1e-3 (as fastpm needs) would turn nan silently.
    # The tables run in order of increasing scale factor, so their first entry is the highest redshift.
    return jnp.minimum(jnp.asarray(z), ztable[0])


def _scale_factor(z):
    """Return the scale factor, a monotonically increasing variable to interpolate against."""
    return 1. / (1. + jnp.asarray(z))


def _interp_scaled(x, xp, fp, power: int, increasing: bool=False):
    r"""Interpolate :math:`D_{n}`, dividing out its :math:`D_{1}^{n}` behaviour first."""
    # Growth factors are power laws in matter domination, so dividing out the leading power removes
    # most of the interpolation error, and all of it in an Einstein-de Sitter universe.
    if increasing:
        x_increasing, xp_increasing = jnp.asarray(x), jnp.asarray(xp)
    else:  # functions of redshift: interpolate against the scale factor, which increases
        x_increasing, xp_increasing = _scale_factor(x), _scale_factor(xp)
    ratio = jnp.where(xp_increasing > 0., fp / jnp.where(xp_increasing > 0., xp_increasing, 1.)**power, 0.)
    return x_increasing**power * jnp.interp(x_increasing, xp_increasing, ratio)
