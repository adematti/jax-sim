r"""
Particle-mesh N-body solvers, in growth time.

The time variable is the linear growth factor :math:`D_{1}`, and the state is
:math:`(x, v = dx / dD_{1})`. Each step is a kick-drift-kick (or drift-kick-drift) sequence
whose kick operator is *exact at second order in perturbation theory*, following

* **BullFrog**, `List, Hahn & Rampf 2024 <https://arxiv.org/abs/2409.19049>`_:
  a single step from :math:`D_{1} = 0` reproduces 2LPT exactly, and the scheme converges
  to the N-body solution as the number of steps increases.
* **FastPM**, `Feng et al. 2016 <https://arxiv.org/abs/1603.00476>`_: the kick operator
  is exact for the Zel'dovich approximation.

Both solvers only differ by the coefficient :math:`\alpha` weighting the old velocity against
the freshly computed force in the kick,

.. math:: v \rightarrow \alpha v + (1 - \alpha) \frac{F}{D_{1} + \Delta D_{1} / 2}.
"""

import numbers
from functools import lru_cache, partial

import numpy as np
import jax
from jax import numpy as jnp


from . import kernels, utils
from . import SimAttrs
from .lpt import iter_forces, compute_lpt_sources, compute_potential, _jitted_displace, _redshift
from .utils import generate_grid_positions


# Second order response of the force to a first order displacement, with the conventions of :mod:`~jaxsim.lpt`:
# F(q + lambda Psi1) = lambda Psi1 - lambda^2 Psi2 + O(lambda^3).
# This is a purely spatial statement, independent of cosmology: it follows from the growth-time equation
# of motion x'' + (3 / 2D) x' = (3 / 2D^2) F, whose second order solution D2 = -3/7 D1^2 (Einstein-de Sitter)
# requires 7/2 D2 = 3/2 (D2 + coeff D1^2), i.e. coeff = -1.
_force2_coeff = -1.


def alpha_bullfrog(background, growth, dgrowth):
    r"""
    BullFrog kick coefficient, `List, Hahn & Rampf 2024 <https://arxiv.org/abs/2409.19049>`_.

    It is the coefficient for which the kick maps the exact 2LPT velocity at the beginning of the step
    onto the exact 2LPT velocity at its end: writing the drifted state as
    :math:`x = q + D_{1} \Psi^{(1)} + \tilde{D}_{2} \Psi^{(2)}` (with :math:`\tilde{D}_{2}` the
    linearization of :math:`D_{2}` about the beginning of the step), the force reads
    :math:`F / D_{1} = \Psi^{(1)} + \lambda \Psi^{(2)}` with
    :math:`\lambda = \tilde{D}_{2} / D_{1} - D_{1}`, so that matching
    :math:`\alpha (d D_{2} / d D_{1})_{0} + (1 - \alpha) \lambda = (d D_{2} / d D_{1})_{2}` gives :math:`\alpha`.

    Parameters
    ----------
    background : Background
        Background cosmology.
    growth : float
        Growth factor :math:`D_{1}` at the beginning of the step.
    dgrowth : float
        Growth factor step :math:`\Delta D_{1}`.

    Returns
    -------
    alpha : float
    """
    growth1, growth2 = growth + dgrowth / 2., growth + dgrowth
    # d D2 / d D1, at the beginning and the end of the step
    slope0 = background.dgrowth_dgrowth_at_growth(growth, order=2)
    slope2 = background.dgrowth_dgrowth_at_growth(growth2, order=2)
    # Second order part of the force at mid-step, in units of Psi2, divided by the growth factor
    ratio = (background.growth_factor_at_growth(growth, order=2) + slope0 * dgrowth / 2.) / growth1 + _force2_coeff * growth1
    return (slope2 - ratio) / (slope0 - ratio)


def alpha_fastpm(background, growth, dgrowth):
    r"""
    FastPM kick coefficient, Eq. 3.16 of `List, Hahn & Rampf 2024 <https://arxiv.org/abs/2409.19049>`_,
    equivalent to `Feng et al. 2016 <https://arxiv.org/abs/1603.00476>`_. See :func:`alpha_bullfrog` for parameters.
    """
    def coeff(growth):
        z = background.redshift_at_growth(growth)
        a = 1. / (1. + z)
        return background.efunc(z) * a**2 * growth * background.growth_rate(z)

    return coeff(growth) / coeff(growth + dgrowth)


_alphas = {'bullfrog': alpha_bullfrog, 'fastpm': alpha_fastpm}


def make_step(background, dgrowth, simattrs, solver: str='bullfrog', staged: bool=False):
    r"""
    Return the drift-kick-drift step function ``(state, growth) -> state``,
    with ``state`` the tuple of positions and (growth-time) velocities.

    Parameters
    ----------
    background : Background
        Background cosmology.
    dgrowth : float
        Growth factor step :math:`\Delta D_{1}`.
    attrs : MeshAttrs
        Mesh attributes, defining the mesh on which forces are computed.
    solver : str, default='bullfrog'
        Kick coefficient, 'bullfrog' or 'fastpm'.
    staged : bool, default=False
        If ``True``, the step is split into separately jitted stages (drift, potential, and one
        update per direction), such that mesh buffers are released in between. This is what makes
        billions of particles fit on a single device; it precludes differentiating through the step
        as a whole (and is only useful outside :func:`jax.lax.scan`).
    **kwargs : dict
        Optional arguments for :func:`~jaxsim.lpt.compute_forces`.

    Returns
    -------
    step : callable
    """
    alpha_fun = _alphas[solver]
    # growth quantities are computed in double precision: cast them, else particle arrays would be promoted
    cast = lambda value, ref: jnp.asarray(value, dtype=ref.dtype)

    def drift(state, dgrowth):
        positions, velocities = state
        return positions + velocities * cast(dgrowth, positions), velocities

    def get_potential(positions):
        return compute_potential(positions, simattrs)

    def get_force(potential, axis):
        return -potential.apply(kernels.gradient(axis, order=simattrs.gradient_order, cellsize=potential.attrs.cellsize)).c2r()

    def update_velocities(velocities, force, positions, growth, axis):
        alpha = cast(alpha_fun(background, growth, dgrowth), velocities)
        factor = cast((1. - alpha_fun(background, growth, dgrowth)) / (growth + dgrowth / 2.), velocities)
        value = alpha * velocities[..., axis] + factor * utils.read(force, positions, resampler=simattrs.resampler)
        return velocities.at[..., axis].set(value)

    if staged:  # each stage releases its buffers before the next one allocates
        jitted_drift = jax.jit(drift, donate_argnums=(0,))
        jitted_potential = jax.jit(get_potential)
        jitted_force = jax.jit(get_force, static_argnames=('axis',))
        jitted_update = jax.jit(update_velocities, static_argnames=('axis',))
    else:
        jitted_drift, jitted_potential, jitted_force, jitted_update = drift, get_potential, get_force, update_velocities

    def kick(state, growth):
        positions, velocities = state
        potential = jitted_potential(positions)
        for axis in range(len(simattrs.mattrs.meshsize)):
            force = jitted_force(potential, axis=axis)
            velocities = jitted_update(velocities, force, positions, growth, axis=axis)
            del force
        return positions, velocities

    def step(state, growth):
        state = jitted_drift(state, dgrowth / 2.)
        state = kick(state, growth)
        state = jitted_drift(state, dgrowth / 2.)
        return state, None

    return step


def _distribute_steps(nsteps, nsegments):
    """Split ``nsteps`` steps as evenly as possible into ``nsegments`` segments, at least one step each."""
    if isinstance(nsteps, numbers.Integral):
        nsteps = np.diff(np.round(np.linspace(0, int(nsteps), nsegments + 1)).astype('i4'))
    nsteps = np.atleast_1d(nsteps).astype('i4')
    if nsteps.size == 1:
        nsteps = np.repeat(nsteps, nsegments)
    assert nsteps.size == nsegments, 'provide the number of steps for each of the {:d} segments'.format(nsegments)
    return np.maximum(nsteps, 1)


def nbody(mesh, positions=None, background=None, a=1., a_init: float=0., nsteps=5,
          solver: str='bullfrog', lpt_order: int=2, lpt_resampler: str='cic', force_meshsize=None,
          resampler: str='tsc', compensate: bool=True, checkpoint: bool=True, scan: bool=True,
          callback=None, simattrs=None, **kwargs):
    r"""
    Run a particle-mesh simulation, from LPT initial conditions.

    The simulation is stepped uniformly in growth factor :math:`D_{1}`, from ``a_init`` to ``a``.
    Since the solvers are exact at second order in perturbation theory, they can be started
    at :math:`a_\mathrm{init} = 0` (the default, in which case the LPT initial conditions are trivial)
    --- except FastPM, which is only first order accurate, hence requires a non-zero starting time.

    Parameters
    ----------
    mesh : RealMeshField, ComplexMeshField
        Linear density contrast, linearly extrapolated to :math:`a = 1`
        (i.e. generated with the linear power spectrum at :math:`a = 1`).
    positions : jax.Array, default=None
        Lagrangian positions. Defaults to the regular grid of the mesh, see :func:`~jaxsim.utils.generate_grid_positions`.
    background : Background
        Background cosmology, providing the growth factors.
    a : float, array, default=1.
        Scale factor(s) of the output snapshot(s). If a sequence is provided,
        a list of snapshots is returned.
    a_init : float, default=0.
        Scale factor of the LPT initial conditions.
    nsteps : int, array, default=5
        Total number of steps, split as evenly as possible between the requested snapshots;
        or the number of steps for each of them.
    solver : str, default='bullfrog'
        Solver, 'bullfrog' or 'fastpm'.
    lpt_order : int, default=2
        LPT order for the initial conditions.
    lpt_resampler : str, default='cic'
        Resampler used to read the initial displacement from the input mesh.
        Defaults to 'cic', which is exact for Lagrangian positions on the mesh grid;
        higher orders would smooth the initial conditions.
    force_meshsize : int, array, default=None
        Mesh on which forces are computed, if different from that of the input mesh
        (i.e. from the Lagrangian grid of the particles).
    resampler : str, default='tsc'
        Resampler used to paint the particles and read the force at each step.
    compensate : bool, default=True
        Whether to deconvolve the painting and reading windows from the force.
        Both defaults matter for accuracy: without compensation the force is damped, and
        the large-scale power drops by several percent; with 'cic', deconvolution amplifies
        aliasing instead. 'tsc' or 'pcs' with ``compensate = True`` preserve the linear power
        to better than a percent, independently of the number of steps.
        Turn it off when ``force_meshsize`` is finer than the particle grid: there the painted
        density is shot noise dominated, which deconvolution amplifies into spurious forces
        (288^3 particles on a 576^3 force mesh give sigma(delta) = 6.8 instead of 1.1).
    checkpoint : bool, default=True
        If ``True``, rematerialize each step in the backward pass, which makes the memory footprint
        of the gradient independent of the number of steps.
    scan : bool, default=True
        If ``True``, steps are run through :func:`jax.lax.scan`, which compiles them once and,
        with ``checkpoint``, keeps the gradient memory independent of their number.
        If ``False``, steps are run in a Python loop of donated (in-place) jitted calls:
        the state is then held once rather than twice, which matters for huge particle numbers.
    callback : Callable, default=None
        Called after each step, as ``callback(positions, z_start, z_end)``, with the redshifts the
        step ran between. Requires ``scan = False``, since a scanned loop has no room for it. This is
        how :class:`~jaxsim.lensing.ConvergenceMap` fills the light cone as the run proceeds.
    simattrs : SimAttrs, dict, default=None
        Numerical scheme, see :class:`~jaxsim.SimAttrs`. ``resampler`` and ``compensate`` above
        take precedence over it, the particle mesh wanting its own defaults; keyword arguments update it.

    Returns
    -------
    positions, velocities : jax.Array, or list of them
        Positions, and velocities :math:`v = dx / dD_{1}`, one pair per requested scale factor.
    """
    assert solver in _alphas, 'unknown solver {}, choose from {}'.format(solver, list(_alphas))
    simattrs = SimAttrs(simattrs, **kwargs).clone(resampler=resampler, compensate=compensate)
    attrs = mesh.attrs
    force_attrs = attrs if force_meshsize is None else attrs.clone(meshsize=force_meshsize)
    simattrs = simattrs.clone(mattrs=force_attrs)
    donate = positions is None
    if donate:
        positions = generate_grid_positions(attrs)

    scalar = np.ndim(a) == 0
    a = np.atleast_1d(a)
    assert np.all(np.diff(a) > 0.), 'output scale factors must be strictly increasing'
    nsteps = _distribute_steps(nsteps, len(a))

    # Initial conditions
    lpt_simattrs = simattrs.clone(resampler=lpt_resampler)
    sources = compute_lpt_sources(mesh, background=background, a=a_init, order=lpt_order, simattrs=lpt_simattrs)
    if a_init == 0.:  # growth factors vanish: particles sit on their Lagrangian positions
        sources = (None,) + sources[1:]
    # jitted: eagerly, each component of the displacement allocates and frees on its own and the
    # peak is 12 bytes a particle higher (93 against 81 at 512^3 over four GPUs); XLA reuses the
    # buffers instead. Cached on the (static) options, so that repeated runs do not recompile.
    state = _jitted_displace(donate=donate, simattrs=lpt_simattrs)(sources, positions)
    del positions

    growth = background.growth_factor(_redshift(a_init))
    toret = []
    for aa, nstep in zip(a, nsteps):
        growth_stop = background.growth_factor(_redshift(aa))
        dgrowth = (growth_stop - growth) / nstep
        step = make_step(background, dgrowth, simattrs, solver=solver, staged=not scan)
        growths = growth + dgrowth * jnp.arange(nstep)
        if scan:
            if checkpoint:
                step = jax.checkpoint(step)
            state = jax.lax.scan(step, state, growths)[0]
        else:
            for istep in range(nstep):
                state = step(state, growths[istep])[0]
                if callback is not None:
                    # the light cone is swept between the two ends of the step, in growth time
                    stop = growths[istep] + dgrowth
                    callback(state[0], background.redshift_at_growth(growths[istep]), background.redshift_at_growth(stop))
        growth = growth_stop
        toret.append(tuple(state))

    if scalar:
        return toret[0]
    return toret
