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
import time
from functools import partial
import numpy as np
import jax
from jax import numpy as jnp


from jaxpower import RealMeshField, ComplexMeshField

from . import kernels, utils
from . import pp as _pp
from . import resample as _resample
from . import SimAttrs
from .lpt import lpt, compute_potential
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


def make_step(background, dgrowth, simattrs, solver: str='bullfrog', presorted: bool=False):
    r"""
    Return the drift-kick-drift step function ``(state, growth) -> (state, None)``, ready for :func:`jax.lax.scan`,
    with ``state`` the tuple of positions and (growth-time) velocities.

    The step is returned unjitted, for the caller to compile as a whole, as :func:`nbody` does, donating the state:

    .. code-block:: python

        step = jax.jit(make_step(background, dgrowth, simattrs), donate_argnums=(0,))
        for growth in growths:
            state = step(state, growth)[0]

    Parameters
    ----------
    background : Background
        Background cosmology.
    dgrowth : float
        Growth factor step :math:`\Delta D_{1}`; ``None`` for a step taking it as third argument,
        ``(state, growth, dgrowth) -> (state, None)``.
    simattrs : SimAttrs
        Numerical scheme; its ``mattrs`` is the mesh on which forces are computed and, if ``pp`` is
        set, the force is P3M: the long range on that mesh, the short range summed over particle pairs.
    solver : str, default='bullfrog'
        Kick coefficient, 'bullfrog' or 'fastpm'.
    presorted : bool, default=False
        With ``simattrs.backend = 'cuda'``: particles come sorted by cell (or nearly), not to be sorted again.

    Returns
    -------
    step : callable
    """
    # One jit around the whole step rather than one per stage: XLA then sees every mesh-sized temporary at once.
    # At 512^3 particles on an A100 both peak at 19.3 GB, and the whole step is a few per cent faster
    alpha_fun = _alphas[solver]

    def drift(state, half):
        positions, velocities = state
        return positions + velocities * half, velocities

    def get_potential(positions):
        potential = compute_potential(positions, simattrs)
        if simattrs.pp:  # the mesh keeps the long range only, the particles sum the rest
            potential = potential.apply(_pp.longrange_kernel(_pp.get_scales(simattrs)[0]))
        return potential

    def get_force(potential, axis):
        return -potential.apply(kernels.gradient(potential.attrs, axis, order=simattrs.gradient_order)).c2r()

    if simattrs.backend == 'cuda':
        unsupported = dict(gradient_order=simattrs.gradient_order not in [None, 2, 4], laplace_order=simattrs.laplace_order, smoothing=simattrs.smoothing,
                           interlacing=simattrs.interlacing != 1, pyramid=simattrs.pyramid)
        unsupported = [name for name, value in unsupported.items() if value]
        if unsupported:
            raise NotImplementedError('backend=\'cuda\' does not support {}'.format(unsupported))
    elif simattrs.backend != 'jax':
        raise ValueError('unknown backend {}, choose from [\'jax\', \'cuda\']'.format(simattrs.backend))

    def kick(state, alpha, factor):
        positions, velocities = state
        if simattrs.backend == 'cuda':  # the whole force at once: particles sorted once, painted and read in that order
            # 'presorted': the caller keeps the particles sorted by cell (nbody, unscanned); else sorted here
            kw = dict(resampler=simattrs.resampler, compensate=simattrs.compensate, gradient_order=simattrs.gradient_order)
            if simattrs.pp:  # P3M: the mesh keeps the long range, the pair sum (CUDA, jaxsim.pp) the rest
                kw['longrange_rsplit'] = _pp.get_scales(simattrs)[0]
            if presorted and simattrs.gradient_order is None:  # force read and applied in place: no force array
                velocities = _resample.compute_forces(positions, simattrs.mattrs, method='presorted', kick=(velocities, alpha, factor),
                                                      low_memory=simattrs.low_memory, **kw)
            else:
                forces = _resample.compute_forces(positions, simattrs.mattrs, method='presorted' if presorted else 'sorted', **kw)
                velocities = alpha * velocities + factor * forces.astype(velocities.dtype)
                del forces
            if simattrs.pp:  # the pair sum sorts by its own chaining cells and returns the forces in the order given
                velocities = velocities + factor * _pp.compute_pp_forces(positions, simattrs).astype(velocities.dtype)
            return positions, velocities
        # one direction at a time: the force mesh of the next one is not allocated until this one
        # has been read and released
        shortrange = _pp.compute_pp_forces(positions, simattrs) if simattrs.pp else None
        potential = get_potential(positions)
        for axis in range(len(simattrs.mattrs.meshsize)):
            force = get_force(potential, axis=axis)
            force = utils.read(force, positions, resampler=simattrs.resampler)
            if shortrange is not None:
                force = force + shortrange[..., axis]
            value = alpha * velocities[..., axis] + factor * force
            velocities = velocities.at[..., axis].set(value)
            del force
        return positions, velocities

    def step_dynamic(state, growth, dgrowth):
        alpha = alpha_fun(background, growth, dgrowth)
        factor = (1. - alpha) / (growth + dgrowth / 2.)
        # the background is solved in double precision, the particles are single: the coefficients
        # of the step cross over to their dtype here, once, rather than promoting the particle arrays
        dtype = state[0].dtype
        half, alpha, factor = jnp.asarray(dgrowth / 2., dtype=dtype), jnp.asarray(alpha, dtype=dtype), jnp.asarray(factor, dtype=dtype)
        state = drift(state, half)
        state = kick(state, alpha, factor)
        return drift(state, half), None

    if dgrowth is None:  # the step size an argument: one compilation for all step sizes
        return step_dynamic

    def step(state, growth):
        return step_dynamic(state, growth, dgrowth)

    return step


# What `nbody` wants where a bare :class:`~jaxsim.SimAttrs` wants cic and no compensation, see the
# `compensate` entry of its docstring. Applied only when the caller passes no scheme of their own.
_pm_defaults = dict(resampler='tsc', compensate=True)
# And over several devices: room for the particles to drift out of their block, and one force component at a time
_distributed_defaults = dict(halo_add=32, low_memory=True)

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


@partial(jax.jit, donate_argnums=(0,))
def _unpermute(value, permutation):
    """Put the particles back in their original order, ``permutation`` giving the original index of each, ``value`` being donated."""
    return jnp.zeros_like(value).at[permutation].set(value, unique_indices=True)


@partial(jax.jit, donate_argnums=(0,))
def _take(value, order):
    """Return ``value[order]``, ``value`` being donated."""
    return value[order]


def nbody(mesh, positions=None, background=None, a=1., a_init: float=0., nsteps=5,
          solver: str='bullfrog', checkpoint: bool=True, scan: bool=True, simattrs=None, sort_every: int=4,
          step_callback=None, snapshot_callback=None, keep=None, timings=None, sync_every_step: bool=True, **kwargs):
    r"""
    Run a particle-mesh simulation, from LPT initial conditions, on one device or several.

    The simulation is stepped uniformly in growth factor :math:`D_{1}`, from ``a_init`` to ``a``.
    Since the solvers are exact at second order in perturbation theory, they can be started
    at :math:`a_\mathrm{init} = 0` (the default, in which case the LPT initial conditions are trivial)
    --- except FastPM, which is only first order accurate, hence requires a non-zero starting time.

    The run is distributed when the force mesh, ``simattrs.mattrs``, is sharded over several devices, i.e. when called under
    ``with sharding_mesh:`` (see :func:`jaxpower.create_sharding_mesh` and :func:`jaxsim.distributed.distribute_mesh`).
    It is then that of :mod:`jaxsim.distributed`: pencil Fourier transform, each device keeping the particles born in its block.

    Parameters
    ----------
    mesh : RealMeshField, ComplexMeshField, tuple
        Linear density contrast, linearly extrapolated to :math:`a = 1` (i.e. generated with the
        linear power spectrum at :math:`a = 1`), from which the initial conditions are built.

        From a mesh, the initial conditions are 2LPT read with cic --- cic because the particles
        are still on the mesh grid, where it reads a mesh *exactly* and anything wider would only
        smooth them, and second order because that is what both solvers are exact at.
        Over several devices, they are built from the grid at :math:`a = 0` only, and the mesh values are deleted.

        Anything else is the caller's business: run :func:`~jaxsim.lpt.lpt`
        with the order and the :class:`~jaxsim.SimAttrs` of their choosing,
        and pass the displaced state ``(positions, velocities)`` here instead of a mesh. Then
        ``positions`` no longer applies, ``a_init`` says only *when* that state is --- where the
        stepping starts --- and the mesh the forces are solved on has to come from ``simattrs``,
        particles carrying none of their own. Over several devices, the particles of each device must be within
        ``halo_add`` cells of its block, as the outputs of a distributed run.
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
        Forward-only, and what ``step_callback`` requires. Over several devices, the steps are always unscanned.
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
        box, and are not imposed on a scheme that is given. Over several devices, so do ``halo_add=32``
        and ``low_memory=True``.

        Its ``pp`` turns the run into a P3M one, see :mod:`~jaxsim.pp`: the mesh then solves only the
        long-range force, and the short range is summed over particle pairs on the GPU, from the scale
        factor ``pp.a_start`` on (0.2 by default: not from the start, see :class:`~jaxsim.PPAttrs`).
        That force converges only with many more steps than the handful a particle mesh needs:
        put them after ``a_start``, e.g. ``a=[0.2, 1.], nsteps=[5, 80]``.
    sort_every : int, default=4
        With ``backend='cuda'`` and ``scan=False``, or over several devices: the particles are kept sorted by cell, re-sorted every
        ``sort_every`` steps (painting and reading are fastest on sorted particles; a few steps move them little),
        and put back in the order of the Lagrangian grid for the outputs and the callbacks.
    step_callback : Callable, default=None
        Called after each step, as ``step_callback(positions, z_start, z_end)``, with the redshifts the
        step ran between. Requires ``scan = False``, since a scanned loop has no room for it. This is
        how :func:`~jaxsim.lensing.compute_convergence` maps the light cone as the run proceeds.
        ``positions`` may be donated by the next step: use them within the call.
    snapshot_callback : Callable, default=None
        Called at each output, as ``snapshot_callback(isnapshot, positions, velocities)``, instead of returning the particles,
        so that only one snapshot is held at a time.
    keep : list, default=None
        Indices of the outputs to return (or to pass to ``snapshot_callback``); default all. The others are not copied.
    timings : list, default=None
        If not ``None``, the (step index, seconds) of each step, the sort included, are appended to it (blocking after each step).
    sync_every_step : bool, default=True
        Over several devices: if ``True``, check after every step that the particles stay within the halo of their block (a device-to-host copy).
        If ``False``, the check is made once at the end of each output segment, so that consecutive steps are dispatched without waiting for the host.

    Returns
    -------
    positions, velocities : jax.Array, or list of them
        Positions, and velocities :math:`v = dx / dD_{1}`, one pair per requested (and kept) scale factor;
        ``None`` with ``snapshot_callback``. Over several devices, the arrays are of shape (N, 3), the particles of each device
        in the order of its Lagrangian block, see :func:`jaxsim.utils.unravel_grid`.
    """
    assert solver in _alphas, 'unknown solver {}, choose from {}'.format(solver, list(_alphas))
    displaced = not isinstance(mesh, (RealMeshField, ComplexMeshField))
    # tsc and compensation are what the particle mesh wants where a bare SimAttrs wants cic and
    # none: its defaults, not an override --- a scheme the caller hands in wins
    if simattrs is None:
        sharded = not displaced and mesh.attrs.sharding_mesh.devices.size > 1
        simattrs = {**_pm_defaults, **(_distributed_defaults if sharded else {}), **kwargs}
        kwargs = {}
    simattrs = SimAttrs(simattrs, **kwargs)
    # `simattrs.mattrs` is the force mesh, and the particle grid stands in for it when it says
    # nothing --- a mesh the caller did name is theirs, not ours to overwrite
    if simattrs.mattrs is None:
        assert not displaced, 'particles carry no mesh: name the one the forces are solved on, simattrs=SimAttrs(mattrs=...)'
        simattrs = simattrs.clone(mattrs=mesh.attrs)
    sharding_mesh = simattrs.mattrs.sharding_mesh
    sharded = sharding_mesh.devices.size > 1
    if sharded:  # the pencil decomposition of jaxsim.distributed, forward only
        from . import distributed as _distributed
        scan = False
    assert step_callback is None or not scan, 'step_callback requires scan = False'

    scalar = np.ndim(a) == 0
    a = np.atleast_1d(a)
    assert np.all(np.diff(a) > 0.), 'output scale factors must be strictly increasing'
    nsteps = _distribute_steps(nsteps, len(a))

    # Initial conditions, unless the caller has already displaced the particles themselves
    if displaced:
        state = tuple(mesh)
    elif sharded:
        assert positions is None and a_init == 0., 'over several devices, the initial conditions are built from the grid at a = 0: else, pass the displaced particles'
        state = _distributed.initial_conditions(mesh if isinstance(mesh, RealMeshField) else mesh.c2r(), sharding_mesh)
    else:
        grid = positions is None
        if grid:
            positions = generate_grid_positions(mesh.attrs)
        # cic reads a mesh exactly at its nodes, which is where the particles still are, and second
        # order is what the solvers are exact at: anything else is what the displaced input is for
        lpt_simattrs = simattrs.clone(resampler=_lpt_resampler)
        if a_init == 0. and grid and simattrs.backend == 'cuda':
            # On the grid nodes, reading the velocity field is the field itself: -grad nabla^-2 of the density, raveled.
            # Jitted, each component written into the velocity array in place: eagerly, the three component meshes, their list
            # and the stacked copy were alive at once, 30 bytes a particle on top of the state, the peak of a whole run
            @jax.jit
            def get_grid_velocities(mesh):
                potential = compute_potential(mesh, lpt_simattrs)
                ndim = len(potential.attrs.meshsize)
                velocities = jnp.zeros((potential.attrs.meshsize.prod(), ndim), dtype=potential.attrs.rdtype)
                for axis in range(ndim):
                    value = -potential.apply(kernels.gradient(potential.attrs, axis, order=lpt_simattrs.gradient_order)).c2r().value
                    velocities = velocities.at[:, axis].set(value.ravel().astype(velocities.dtype))
                return velocities

            state = (positions, get_grid_velocities(mesh))
        else:
            state = lpt(mesh, positions, background=background, a=a_init, order=_lpt_order, simattrs=lpt_simattrs)
        del positions

    # Unscanned, the state is kept sorted by cell (CUDA kernels): `permutation` gives the original index of each slot,
    # `take` sorts a particle array, `untake` puts it back in the original order, both donating it
    presorted = not scan and (sharded or simattrs.backend == 'cuda')
    if sharded:
        sort = partial(_distributed.sort_by_cell, simattrs=simattrs, sharding_mesh=sharding_mesh)
        take = partial(_distributed.reorder, sharding_mesh=sharding_mesh)
        untake = partial(_distributed.reorder, sharding_mesh=sharding_mesh, inverse=True)
    else:
        sort = jax.jit(lambda positions: _resample.sort_by_cell(positions, simattrs.mattrs, resampler=simattrs.resampler)[0])
        take, untake = _take, _unpermute
    # Compiled steps of the unscanned loop, per scheme: the step size is an argument, so that the segments do not recompile
    jitted_steps = {}

    growth = background.growth_factor(1. / jnp.asarray(a_init) - 1.)  # at infinite redshift for a_init = 0
    outputs, permutation, istep_total = [], None, 0
    for isnapshot, (aa, nstep) in enumerate(zip(a, nsteps)):
        growth_stop = background.growth_factor(1. / aa - 1.)
        dgrowth = (growth_stop - growth) / nstep
        growths = growth + dgrowth * jnp.arange(nstep)
        # with a short-range force from `a_start` on, the steps starting earlier are plain PM ones
        segments = [(simattrs, growths)]
        if simattrs.pp and simattrs.pp.a_start > 0.:
            growth_start = background.growth_factor(1. / simattrs.pp.a_start - 1.)
            nstep_pm = int(np.sum(np.asarray(growths) < np.asarray(growth_start) * (1. - 1e-9)))
            segments = [(simattrs.clone(pp=None), growths[:nstep_pm]), (simattrs, growths[nstep_pm:])]
        overflows = []  # over several devices, without sync_every_step: checked at the end of the segment
        for segment_simattrs, segment_growths in segments:
            if len(segment_growths) == 0:
                continue
            if scan:
                step = make_step(background, dgrowth, segment_simattrs, solver=solver)
                if checkpoint:
                    step = jax.checkpoint(step)
                state = jax.lax.scan(step, state, segment_growths)[0]
                continue
            for growth_step in segment_growths:
                t0 = time.time()
                if presorted and (permutation is None or istep_total % sort_every == 0):
                    # The state is kept sorted by cell, re-sorted every few steps: no sort, gather or scatter in between.
                    # One array at a time, each donated: in one jit both gathered arrays and both originals were alive at once
                    # with the sort's temporaries, 62 bytes a particle, the peak of a whole run (1152^3 did not fit an A100)
                    order = sort(state[0])
                    state = tuple(take(value, order) for value in state)
                    permutation = order if permutation is None else take(permutation, order)
                if sharded:  # the coefficients of the step computed on the host, once for all devices
                    alpha = float(_alphas[solver](background, growth_step, dgrowth))
                    coefficients = jnp.asarray([dgrowth / 2., alpha, (1. - alpha) / (growth_step + dgrowth / 2.)], dtype=state[0].dtype)
                    *state, overflow = _distributed.step(*state, coefficients, segment_simattrs, sharding_mesh)
                    if sync_every_step:
                        _distributed.check_overflow(overflow)
                    else:
                        overflows.append(overflow)
                else:
                    # the whole step under one jit, with the state donated: XLA reuses the buffers of the
                    # mesh-sized temporaries within it, and the particle arrays are updated in place
                    if segment_simattrs not in jitted_steps:
                        jitted_steps[segment_simattrs] = jax.jit(make_step(background, None, segment_simattrs, solver=solver, presorted=presorted),
                                                                 donate_argnums=(0,))
                    state = jitted_steps[segment_simattrs](state, growth_step, dgrowth)[0]
                if timings is not None:
                    jax.block_until_ready(state)
                    timings.append((istep_total, time.time() - t0))
                if step_callback is not None:
                    # the light cone is swept between the two ends of the step, in growth time
                    step_positions = state[0] if permutation is None else untake(jnp.copy(state[0]), permutation)
                    step_callback(step_positions, background.redshift_at_growth(growth_step), background.redshift_at_growth(growth_step + dgrowth))
                istep_total += 1
        if overflows:
            _distributed.check_overflow(jnp.max(jnp.stack(overflows), axis=0))
        growth = growth_stop
        if keep is not None and isnapshot not in keep:
            continue
        # the steps of the next snapshot would donate --- hence delete --- the state we keep here
        last = isnapshot == len(a) - 1
        values = [value if scan or last else jnp.copy(value) for value in state]
        if last:
            state = None
        if permutation is not None:  # back to the order of the Lagrangian grid, one array at a time, each donated
            values = [untake(value, permutation) for value in values]
        if snapshot_callback is not None:
            snapshot_callback(isnapshot, *values)
        else:
            outputs.append(tuple(values))
        del values  # with snapshot_callback, not held while the next snapshot runs

    if snapshot_callback is not None:
        return None
    if scalar:
        return outputs[0]
    return outputs
