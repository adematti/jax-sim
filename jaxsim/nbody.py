r"""
Particle-mesh N-body solvers, in growth time.

The time variable is the linear growth factor :math:`D_{1}`, and the state is
:math:`(x, v = dx / dD_{1})`. Each step is a kick-drift-kick (or drift-kick-drift) sequence
whose kick operator is *exact at second order in perturbation theory*, following

* **BullFrog**, `Rampf, List & Hahn 2024 <https://arxiv.org/abs/2409.19049>`_:
  a single step from :math:`D_{1} = 0` reproduces 2LPT exactly, and the scheme converges
  to the N-body solution as the number of steps increases.
* **FastPM**, `Feng et al. 2016 <https://arxiv.org/abs/1603.00476>`_: the kick operator
  is exact for the Zel'dovich approximation.

Both solvers only differ by the coefficient :math:`\alpha` weighting the old velocity against
the freshly computed force in the kick,

.. math:: v \rightarrow \alpha v + (1 - \alpha) \frac{F}{D_{1} + \Delta D_{1} / 2}.
"""

import numbers
import numpy as np
import jax
from jax import numpy as jnp


from jaxpower import RealMeshField, ComplexMeshField

from . import kernels, utils
from . import SimAttrs
from .lpt import iter_forces, compute_lpt_sources, compute_potential, _displace, _redshift
from .utils import generate_grid_positions


# Second order response of the force to a first order displacement, with the conventions of :mod:`~jaxsim.lpt`:
# F(q + lambda Psi1) = lambda Psi1 - lambda^2 Psi2 + O(lambda^3).
# This is a purely spatial statement, independent of cosmology: it follows from the growth-time equation
# of motion x'' + (3 / 2D) x' = (3 / 2D^2) F, whose second order solution D2 = -3/7 D1^2 (Einstein-de Sitter)
# requires 7/2 D2 = 3/2 (D2 + coeff D1^2), i.e. coeff = -1.
_force2_coeff = -1.


def alpha_bullfrog(background, growth, dgrowth):
    r"""
    BullFrog kick coefficient, `Rampf, List & Hahn 2024 <https://arxiv.org/abs/2409.19049>`_.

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
    FastPM kick coefficient, Eq. 3.16 of `Rampf, List & Hahn 2024 <https://arxiv.org/abs/2409.19049>`_,
    equivalent to `Feng et al. 2016 <https://arxiv.org/abs/1603.00476>`_. See :func:`alpha_bullfrog` for parameters.
    """
    def coeff(growth):
        z = background.redshift_at_growth(growth)
        a = 1. / (1. + z)
        return background.efunc(z) * a**2 * growth * background.growth_rate(z)

    return coeff(growth) / coeff(growth + dgrowth)


_alphas = {'bullfrog': alpha_bullfrog, 'fastpm': alpha_fastpm}


def make_step(background, dgrowth, simattrs, solver: str='bullfrog'):
    r"""
    Return the drift-kick-drift step function ``(state, growth) -> state, None``,
    with ``state`` the tuple of positions and (growth-time) velocities.

    The step is returned unjitted, for the caller to compile as a whole --- which is what
    :func:`nbody` does, donating the state:

    .. code-block:: python

        step = jax.jit(make_step(background, dgrowth, simattrs), donate_argnums=(0,))
        for growth in growths:
            state = step(state, growth)[0]

    One jit around the whole step, rather than one per stage: XLA then sees every mesh-sized
    temporary at once and places the buffers itself. At 512^3 particles on an A100 the two peak at
    the very same 19.3 GB, and the whole step is the faster of the two by a few per cent --- so
    there is nothing to be gained by compiling the stages apart.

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

    Returns
    -------
    step : callable
    """
    alpha_fun = _alphas[solver]

    def drift(state, half):
        positions, velocities = state
        return positions + velocities * half, velocities

    def get_potential(positions):
        return compute_potential(positions, simattrs)

    def get_force(potential, axis):
        return -potential.apply(kernels.gradient(axis, order=simattrs.gradient_order, cellsize=potential.attrs.cellsize)).c2r()

    def kick(state, alpha, factor):
        # one direction at a time: the force mesh of the next one is not allocated until this one
        # has been read and released
        positions, velocities = state
        potential = get_potential(positions)
        for axis in range(len(simattrs.mattrs.meshsize)):
            force = get_force(potential, axis=axis)
            value = alpha * velocities[..., axis] + factor * utils.read(force, positions, resampler=simattrs.resampler)
            velocities = velocities.at[..., axis].set(value)
            del force
        return positions, velocities

    def step(state, growth):
        alpha = alpha_fun(background, growth, dgrowth)
        factor = (1. - alpha) / (growth + dgrowth / 2.)
        # the background is solved in double precision, the particles are single: the coefficients
        # of the step cross over to their dtype here, once, rather than promoting the particle arrays
        dtype = state[0].dtype
        half, alpha, factor = jnp.asarray(dgrowth / 2., dtype=dtype), jnp.asarray(alpha, dtype=dtype), jnp.asarray(factor, dtype=dtype)
        state = drift(state, half)
        state = kick(state, alpha, factor)
        state = drift(state, half)
        return state, None

    return step


# What `nbody` wants where a bare :class:`~jaxsim.SimAttrs` wants cic and no compensation, see the
# `compensate` entry of its docstring. Applied only when the caller passes no scheme of their own.
_pm_defaults = dict(resampler='tsc', compensate=True)

# The initial conditions `nbody` builds when handed a mesh, see its `mesh` entry. Not settings: to
# start from anything else, displace the particles with `lpt` and pass the state in.
_lpt_order, _lpt_resampler = 2, 'cic'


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
          solver: str='bullfrog', checkpoint: bool=True, scan: bool=True,
          callback=None, simattrs=None, **kwargs):
    r"""
    Run a particle-mesh simulation, from LPT initial conditions.

    The simulation is stepped uniformly in growth factor :math:`D_{1}`, from ``a_init`` to ``a``.
    Since the solvers are exact at second order in perturbation theory, they can be started
    at :math:`a_\mathrm{init} = 0` (the default, in which case the LPT initial conditions are trivial)
    --- except FastPM, which is only first order accurate, hence requires a non-zero starting time.

    Parameters
    ----------
    mesh : RealMeshField, ComplexMeshField, tuple
        Linear density contrast, linearly extrapolated to :math:`a = 1` (i.e. generated with the
        linear power spectrum at :math:`a = 1`), from which the initial conditions are built.

        From a mesh, the initial conditions are 2LPT read with cic --- cic because the particles
        are still on the mesh grid, where it reads a mesh *exactly* and anything wider would only
        smooth them, and second order because that is what both solvers are exact at.

        Anything else is the caller's business: run :func:`~jaxsim.lpt.lpt` or
        :func:`~jaxsim.lpt.alpt` with the order and the :class:`~jaxsim.SimAttrs` of their choosing,
        and pass the displaced state ``(positions, velocities)`` here instead of a mesh. Then
        ``positions`` no longer applies, ``a_init`` says only *when* that state is --- where the
        stepping starts --- and the mesh the forces are solved on has to come from ``simattrs``,
        particles carrying none of their own.
    positions : jax.Array, default=None
        Lagrangian positions, when the initial conditions are built from a mesh. Defaults to the
        regular grid of the mesh, see :func:`~jaxsim.utils.generate_grid_positions`.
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
    checkpoint : bool, default=True
        If ``True``, rematerialize each step in the backward pass, which makes the memory footprint
        of the gradient independent of the number of steps.
    scan : bool, default=True
        If ``True``, steps are run through :func:`jax.lax.scan`, which compiles them once and,
        with ``checkpoint``, keeps the gradient memory independent of their number.
        If ``False``, they are run in a Python loop of jitted calls with the state donated,
        so that it is held once rather than twice, which matters for huge particle numbers.
        Forward-only, and what ``callback`` requires.
    callback : Callable, default=None
        Called after each step, as ``callback(positions, z_start, z_end)``, with the redshifts the
        step ran between. Requires ``scan = False``, since a scanned loop has no room for it. This is
        how :class:`~jaxsim.lensing.ConvergenceMap` fills the light cone as the run proceeds.
    simattrs : SimAttrs, dict, default=None
        Numerical scheme, see :class:`~jaxsim.SimAttrs`; keyword arguments update it, so
        ``resampler='pcs'`` and ``compensate=True`` are written inline as well as in a scheme.

        Its ``mattrs`` is the mesh the forces are solved on. Left unset it is the mesh the particles
        came from --- their own Lagrangian grid; set it to solve the force on a coarser (or finer)
        one, ``SimAttrs(mattrs=mesh.attrs.clone(meshsize=...))``. It is *required* when the initial
        conditions are passed in already displaced, particles carrying no mesh of their own.

        A scheme passed in is the scheme that runs. The particle mesh wants 'tsc' and compensation
        where a bare :class:`~jaxsim.SimAttrs` wants cic and none (see its ``compensate``): those
        fill in when no scheme is given at all, so that ``nbody(mesh, ...)`` is accurate out of the
        box, and are not imposed on a scheme that is given.

    Returns
    -------
    positions, velocities : jax.Array, or list of them
        Positions, and velocities :math:`v = dx / dD_{1}`, one pair per requested scale factor.
    """
    assert solver in _alphas, 'unknown solver {}, choose from {}'.format(solver, list(_alphas))
    displaced = not isinstance(mesh, (RealMeshField, ComplexMeshField))
    # tsc and compensation are what the particle mesh wants where a bare SimAttrs wants cic and
    # none: its defaults, not an override --- a scheme the caller hands in wins
    if simattrs is None:
        simattrs = dict(_pm_defaults, **kwargs)
        kwargs = {}
    simattrs = SimAttrs(simattrs, **kwargs)
    # `simattrs.mattrs` is the force mesh, and the particle grid stands in for it when it says
    # nothing --- a mesh the caller did name is theirs, not ours to overwrite
    if simattrs.mattrs is None:
        assert not displaced, 'particles carry no mesh: name the one the forces are solved on, simattrs=SimAttrs(mattrs=...)'
        simattrs = simattrs.clone(mattrs=mesh.attrs)

    scalar = np.ndim(a) == 0
    a = np.atleast_1d(a)
    assert np.all(np.diff(a) > 0.), 'output scale factors must be strictly increasing'
    nsteps = _distribute_steps(nsteps, len(a))

    # Initial conditions, unless the caller has already displaced the particles themselves
    if displaced:
        state = tuple(mesh)
    else:
        if positions is None:
            positions = generate_grid_positions(mesh.attrs)
        # cic reads a mesh exactly at its nodes, which is where the particles still are, and second
        # order is what the solvers are exact at: anything else is what the displaced input is for
        lpt_simattrs = simattrs.clone(resampler=_lpt_resampler)
        sources = compute_lpt_sources(mesh, background=background, a=a_init, order=_lpt_order, simattrs=lpt_simattrs)
        if a_init == 0.:  # growth factors vanish: particles sit on their Lagrangian positions
            sources = (None,) + sources[1:]
        state = _displace(sources, positions, simattrs=lpt_simattrs)
        del positions

    growth = background.growth_factor(_redshift(a_init))
    toret = []
    for isnapshot, (aa, nstep) in enumerate(zip(a, nsteps)):
        growth_stop = background.growth_factor(_redshift(aa))
        dgrowth = (growth_stop - growth) / nstep
        step = make_step(background, dgrowth, simattrs, solver=solver)
        growths = growth + dgrowth * jnp.arange(nstep)
        if scan:
            if checkpoint:
                step = jax.checkpoint(step)
            state = jax.lax.scan(step, state, growths)[0]
        else:
            # the whole step under one jit, with the state donated: XLA reuses the buffers of the
            # mesh-sized temporaries within it, and the particle arrays are updated in place
            jitted_step = jax.jit(step, donate_argnums=(0,))
            for istep in range(nstep):
                state = jitted_step(state, growths[istep])[0]
                if callback is not None:
                    # the light cone is swept between the two ends of the step, in growth time
                    stop = growths[istep] + dgrowth
                    callback(state[0], background.redshift_at_growth(growths[istep]), background.redshift_at_growth(stop))
        growth = growth_stop
        # the steps of the next snapshot would donate --- hence delete --- the state we keep here
        last = isnapshot == len(a) - 1
        toret.append(tuple(state) if scan or last else tuple(jnp.copy(value) for value in state))

    if scalar:
        return toret[0]
    return toret
