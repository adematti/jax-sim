r"""
Particle-mesh and P3M N-body simulations over several GPUs and nodes, with the pencil Fourier transform, the halo exchange
and the CUDA kernels of jaxpower.

The mesh is cut into pencils over a 2D grid of :math:`P_{x} \times P_{y}` devices (:func:`jaxpower.create_sharding_mesh`), and each device
keeps the particles born in its block (Lagrangian decomposition). Forward only, with the spectral gradient, BullFrog or FastPM.

The numerical scheme is a :class:`~jaxsim.SimAttrs`, as for :func:`jaxsim.nbody.nbody`. ``halo_add`` is the distance, in cells, that the particles
may move out of their block. ``low_memory`` is to read the three force components one after the other. ``pyramid`` splits the force between a
coarser mesh and a local one, with a Gaussian (``rsplit``, ``rcut``) rather than the B-splines of :mod:`~jaxsim.pyramid`. ``pp`` adds the pair force.
The painting and reading always run on the CUDA kernels.
"""

# Device (i_x, i_y) owns the block of n_x x n_y x N cells (n_x = N / P_x, n_y = N / P_y) and the particles born in it, one per cell,
# which are never exchanged. The price is a halo around the block along the sharded axes, deep enough for the particles to stay in, which is
# checked at every step (check_overflow). Each device paints its particles onto its block and halo, and jaxpower's unpad_halo sums the halos
# into the neighbours' blocks. The density is then a jaxpower mesh, sharded over its first two axes, and the force components come from its
# Fourier transform. exchange_halo fills the halo of each component, which is read at the particles and kicked into the velocities in place.
# The particle arrays are those of the sharded jaxsim.nbody: shape (N^3, 3), the blocks of the devices one after the other, see
# utils.unravel_grid to put them back on the Lagrangian grid.
# Positions are never wrapped into the box: a particle that crosses a face of the box stays in the halo of its device.
# At a = 0 (BullFrog) the particles sit on the mesh nodes with the velocity -grad nabla^-2 delta, read exactly there, as in jaxsim.nbody.

import math
import time
from functools import partial

import numpy as np
import jax
from jax import numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
from jaxpower import RealMeshField, iter_gradient
from jaxpower.mesh import pad_halo, unpad_halo, exchange_halo, next_fft_size
from jaxpower.resamplers import get_resampler

from . import SimAttrs, kernels
from . import resample as _resample
from .pp import compute_shortrange_forces, longrange_kernel, get_scales
from .nbody import _alphas, _distribute_steps, _pm_defaults
from .utils import generate_grid_positions, ravel_grid


# Sharding of the meshes and of the particle arrays
_mesh_spec, _particle_spec = P('x', 'y'), P(('x', 'y'))


# The CUDA kernels run on the block of each device, inside jax.shard_map. Their outputs are not marked as varying over the devices, hence check_vma=False.


def _get_block_attrs(mattrs, sharding_mesh, halo=0):
    """Return the attributes of the mesh of one device, its block with ``halo`` cells on each side along the sharded axes. Inside a ``shard_map``."""
    ndevices = np.array(sharding_mesh.devices.shape + (1,))
    block = np.asarray(mattrs.meshsize) // ndevices
    cellsize = np.asarray(mattrs.boxsize, dtype='f8') / np.asarray(mattrs.meshsize)  # mattrs.cellsize would be traced under jit
    start = jnp.stack([jax.lax.axis_index('x'), jax.lax.axis_index('y'), 0]) * block
    meshsize = block + 2 * halo * (ndevices > 1)
    boxcenter = np.asarray(mattrs.boxcenter, dtype='f8') + (start + (block - np.asarray(mattrs.meshsize)) / 2.) * cellsize
    return mattrs.clone(meshsize=meshsize, boxsize=meshsize * cellsize, boxcenter=boxcenter)


def _paint(positions, simattrs, sharding_mesh, halo):
    r"""Paint the particles of all devices, at most ``halo`` cells out of their block, and return :math:`1 + \delta` as a :class:`jaxpower.RealMeshField`."""
    mattrs = simattrs.mattrs
    for size, ndevices in zip(mattrs.meshsize.tolist(), sharding_mesh.devices.shape):
        assert ndevices == 1 or halo <= size // ndevices, f'the halo ({halo:d} cells) must be at most a block: fewer devices, or a smaller halo_add'

    def paint(positions):
        return _resample.paint(positions, _get_block_attrs(mattrs, sharding_mesh, halo), resampler=simattrs.resampler, runs=True).value

    value = jax.shard_map(paint, mesh=sharding_mesh, in_specs=_particle_spec, out_specs=_mesh_spec, check_vma=False)(positions)
    value = unpad_halo(value, halo_size=halo, sharding_mesh=sharding_mesh)
    return RealMeshField(value, attrs=mattrs) * (math.prod(mattrs.meshsize.tolist()) / positions.shape[0])


def _iter_forces(mesh, filters=()):
    r"""Yield the three components of :math:`-\nabla \nabla^{-2} \delta` on the mesh of the density ``mesh``, multiplied by the Fourier kernels ``filters``."""
    potential = mesh.r2c()
    for kernel in [*filters, kernels.invlaplace(mesh.attrs)]:
        potential = potential.apply(kernel, sparse=True)
    for gradient in iter_gradient(potential, partial(kernels.gradient, mesh.attrs)):
        yield -gradient


def _kick(positions, velocities, alpha, factor, simattrs, sharding_mesh):
    """
    Return ``alpha * velocities + factor * forces``, with the force of ``simattrs``: one mesh, two meshes or P3M.

    Returns
    -------
    velocities : jax.Array
    overflow : jax.Array
        Largest number of ghost particles beyond a buffer (> 0 if a buffer was too small), -1 without P3M.
    """
    for name, default in [('interlacing', 1), ('gradient_order', None), ('laplace_order', None), ('smoothing', 0.)]:
        if getattr(simattrs, name) != default:
            raise NotImplementedError(f'{name} = {getattr(simattrs, name)} is not available with jaxsim.distributed')
    if simattrs.pyramid and simattrs.pp:
        raise ValueError('pyramid and pp both add the short-range force: choose one')

    mattrs, resampler = simattrs.mattrs, get_resampler(simattrs.resampler)
    ndevices = np.array(sharding_mesh.devices.shape + (1,))
    block, sharded = np.asarray(mattrs.meshsize) // ndevices, ndevices > 1
    # Python floats, weakly typed: numpy scalars would promote single-precision arrays under x64. mattrs.cellsize would be traced under jit
    boxsize, boxcenter = (np.asarray(value, dtype='f8').tolist() for value in (mattrs.boxsize, mattrs.boxcenter))
    cellsize = boxsize[0] / mattrs.meshsize.tolist()[0]  # used by the force splits only, which have cubic cells
    # The painting and reading windows are divided out
    windows = [resampler.compensate] * 2 if simattrs.compensate else []

    # Scheme and Fourier kernels of the force which is solved on the mesh distributed over all devices. The force splits leave it the long range only
    simattrs_global, filters = simattrs, windows

    if simattrs.pyramid:
        # Two meshes: each device solves the short range on its own block, and the long range is left to a mesh 2**levels times coarser
        pyramid, ratio = simattrs.pyramid, 2**simattrs.pyramid.levels
        assert np.all(mattrs.meshsize % ratio == 0), f'the mesh size must be a multiple of {ratio:d}'
        longrange = longrange_kernel(pyramid.rsplit * ratio * cellsize)

        def shortrange(value, kvec):
            return value - longrange(value, kvec)

        shortrange.kind = longrange.kind

        # The local mesh has a halo deep enough for the particle drift and the reach of the force. Its FFT treats the block as periodic, which is
        # wrong only within the reach of the force from its edges, where no particle reads it. There is no all-to-all.
        # The halo is rounded up so that the block sizes have no prime factor beyond 7 (an FFT of 718 = 2 x 359 took 1.4x that of 700)
        halo_paint = simattrs.halo_add + resampler.order
        halo = halo_paint + math.ceil(pyramid.rcut * pyramid.rsplit * ratio)
        while any(next_fft_size(int(size) + 2 * halo) > size + 2 * halo for size in block[sharded]):
            halo += 1
        assert np.all((halo <= block) | ~sharded), f'the short-range halo ({halo:d} cells) must be at most a block: fewer devices, or fewer levels'

        def kick_shortrange(value, positions, velocities, alpha, factor):
            mattrs_block = _get_block_attrs(mattrs, sharding_mesh, halo)
            for axis, force in enumerate(_iter_forces(RealMeshField(value, attrs=mattrs_block), filters=windows + [shortrange])):
                velocities = _resample.read_kick(force.value[None], positions, velocities, alpha, factor, mattrs_block, resampler=simattrs.resampler, axis=axis)
            return velocities

        value = pad_halo(_paint(positions, simattrs, sharding_mesh, halo_paint).value, halo_size=halo, sharding_mesh=sharding_mesh)[0]
        value = exchange_halo(value, halo_size=halo, sharding_mesh=sharding_mesh)
        in_specs = (_mesh_spec, _particle_spec, _particle_spec, P(), P())
        velocities = jax.shard_map(kick_shortrange, mesh=sharding_mesh, in_specs=in_specs, out_specs=_particle_spec, check_vma=False)(value, positions, velocities, alpha, factor)
        alpha, filters = jnp.ones_like(alpha), windows + [longrange]  # the velocities are already multiplied by alpha
        with jax.ensure_compile_time_eval():  # the box size stays concrete
            simattrs_global = simattrs.clone(mattrs=mattrs.clone(meshsize=mattrs.meshsize // ratio), halo_add=-(-simattrs.halo_add // ratio), pyramid=None)

    if simattrs.pp:
        rsplit, rcut, softening = get_scales(simattrs)
        filters = windows + [longrange_kernel(rsplit)]

    # Force of the distributed mesh
    halo = simattrs_global.halo_add + resampler.order

    def kick_global(components, positions, velocities, alpha, factor, axis=None):
        mattrs_block = _get_block_attrs(simattrs_global.mattrs, sharding_mesh, halo)
        return _resample.read_kick(components, positions, velocities, alpha, factor, mattrs_block, resampler=simattrs.resampler, axis=axis)

    with sharding_mesh:  # the transforms of a jaxpower mesh are distributed over the current sharding mesh
        forces = _iter_forces(_paint(positions, simattrs_global, sharding_mesh, halo), filters=filters)
        components = (exchange_halo(pad_halo(force.value, halo_size=halo)[0], halo_size=halo) for force in forces)
        if simattrs.low_memory:  # one pass over the particles for each component, so that a single one is held at a time
            passes = ((component[None], axis) for axis, component in enumerate(components))
        else:  # one pass for the three components
            passes = [(jnp.stack(list(components)), None)]
        in_specs = (P(None, *_mesh_spec), _particle_spec, _particle_spec, P(), P())
        for component, axis in passes:
            velocities = jax.shard_map(partial(kick_global, axis=axis), mesh=sharding_mesh, in_specs=in_specs, out_specs=_particle_spec,
                                       check_vma=False)(component, positions, velocities, alpha, factor)

    if not simattrs.pp:
        return velocities, jnp.asarray(-1, dtype='i4')

    # P3M: the short range is the sum over the pairs of particles.
    # A device needs the particles of its block, which may have moved out of it by halo_add cells, and those within the pair range of them
    width = [size * cellsize for size in block.tolist()]
    reach = simattrs.halo_add * cellsize + rcut

    def get_coordinate(positions, axis):
        # Coordinate along a sharded axis, from the start of the block of this device, at the nearest periodic image
        start = boxcenter[axis] - boxsize[axis] / 2. + jax.lax.axis_index(sharding_mesh.axis_names[axis]) * width[axis]
        coordinate = positions[:, axis] - start.astype(positions.dtype)
        return coordinate - boxsize[axis] * jnp.floor((coordinate - (width[axis] - boxsize[axis]) / 2.) / boxsize[axis])

    def kick_pairs(positions, velocities, factor):
        # Ghost particles come from the neighbours along x, then along y, which carries the diagonals. The buffers have a fixed size,
        # and used tells which of their slots hold a particle
        sources, used, overflow = positions, jnp.ones(positions.shape[0], dtype=bool), [jnp.asarray(-1, dtype='i4')]
        for axis, (name, size) in enumerate(zip(sharding_mesh.axis_names, sharding_mesh.devices.shape)):
            if size == 1: continue
            # One image per ghost: the reach of both sides must not overlap the box, nor, with 2 devices, the block,
            # the lower and upper neighbours being then the same device
            assert width[axis] + 2 * reach <= boxsize[axis] and (size > 2 or 2 * reach <= width[axis]), \
                f'P3M: blocks too thin for the pair reach ({reach / cellsize:.1f} cells)'
            capacity = math.ceil(simattrs.pp.capacity * reach / width[axis] * sources.shape[0]) + 1024
            coordinate = get_coordinate(sources, axis)
            received = [(sources, used)]
            for direction, send in [(1, coordinate >= width[axis] - reach), (-1, coordinate < reach)]:
                send &= used
                count = jnp.sum(send, dtype='i4')
                overflow.append(count - capacity)
                ghosts = sources[jnp.nonzero(send, size=capacity, fill_value=0)[0]], jnp.arange(capacity) < count
                received.append(jax.lax.ppermute(ghosts, name, perm=[(index, (index + direction) % size) for index in range(size)]))
            sources, used = (jnp.concatenate(values) for values in zip(*received))

        # The pair sum runs on a local box, periodic as the kernel wants it. Along a sharded axis, it spans the block +- (reach + 6 pair ranges), wide
        # enough that nothing wraps. Unused ghost slots are parked 3 pair ranges beyond the reach, in a chaining cell no particle visits and whose
        # threads return at once (all piled on one point, they made that cell quadratic: a 1152^3 P3M run over 4 GPUs took > 20 min)
        coordinates, local_boxsize, local_boxcenter, park = [sources[:, axis] for axis in range(3)], list(boxsize), list(boxcenter), list(boxcenter)
        for axis in np.flatnonzero(sharded):
            coordinates[axis] = get_coordinate(sources, axis)
            local_boxsize[axis], local_boxcenter[axis] = width[axis] + 2. * (reach + 6. * rcut), width[axis] / 2.
            park[axis] = width[axis] + reach + 3. * rcut
        coordinates = jnp.where(used[:, None], jnp.stack(coordinates, axis=-1), jnp.asarray(park, dtype=positions.dtype))
        weight = cellsize**3 * math.prod(mattrs.meshsize.tolist()) / (positions.shape[0] * sharding_mesh.devices.size)  # volume per particle
        forces = compute_shortrange_forces(coordinates, local_boxsize, local_boxcenter, rsplit=rsplit, rcut=rcut, softening=softening, weight=weight,
                                           park=park if sharded.any() else None)
        return velocities + factor * forces[:positions.shape[0]], jax.lax.pmax(jnp.max(jnp.stack(overflow)), ('x', 'y'))

    return jax.shard_map(kick_pairs, mesh=sharding_mesh, in_specs=(_particle_spec, _particle_spec, P()), out_specs=(_particle_spec, P()),
                         check_vma=False)(positions, velocities, factor)


# Jitted, per scheme and device mesh


@partial(jax.jit, static_argnames=('simattrs', 'sharding_mesh'), donate_argnames=('positions', 'velocities'))
def step(positions, velocities, coefficients, simattrs, sharding_mesh):
    """
    Make one drift-kick-drift step.

    Parameters
    ----------
    positions : jax.Array
        Positions, of shape (N, 3), donated.
    velocities : jax.Array
        Velocities, of shape (N, 3), donated.
    coefficients : jax.Array
        Half drift, alpha and kick factor, see :func:`nbody`.
    simattrs : SimAttrs
        Numerical scheme.
    sharding_mesh : jax.sharding.Mesh
        Device mesh.

    Returns
    -------
    positions : jax.Array
    velocities : jax.Array
    overflow : jax.Array
        Largest distance (in cells) by which a particle leaves the halo, and largest number of ghost particles beyond their buffer
        (-1 without P3M), see :func:`check_overflow`.
    """
    half, alpha, factor = coefficients
    positions = positions + velocities * half
    velocities, ghosts = _kick(positions, velocities, alpha, factor, simattrs, sharding_mesh)
    positions = positions + velocities * half

    def get_excess(positions):
        # Largest distance, in cells, by which the particles are out of the block of their device along the sharded axes
        mattrs = _get_block_attrs(simattrs.mattrs, sharding_mesh)
        excess = [jnp.asarray(-simattrs.halo_add, dtype=positions.dtype)]
        for axis, size in enumerate(sharding_mesh.devices.shape):
            if size == 1: continue
            distance = jnp.abs(positions[:, axis] - mattrs.boxcenter[axis]) / mattrs.cellsize[axis]
            excess.append(jnp.max(distance) - int(mattrs.meshsize[axis]) / 2.)
        return jax.lax.pmax(jnp.max(jnp.stack(excess)), ('x', 'y'))

    excess = jax.shard_map(get_excess, mesh=sharding_mesh, in_specs=_particle_spec, out_specs=P(), check_vma=False)(positions)
    return positions, velocities, jnp.stack([excess - simattrs.halo_add, ghosts])


@partial(jax.jit, static_argnames=('simattrs', 'sharding_mesh'))
def compute_forces(positions, simattrs, sharding_mesh):
    """
    Compute the force at the particle positions.

    Parameters
    ----------
    positions : jax.Array
        Positions, of shape (N, 3), the particles of each device within ``simattrs.halo_add`` cells of its block (not wrapped into the box).
    simattrs : SimAttrs
        Numerical scheme.
    sharding_mesh : jax.sharding.Mesh
        Device mesh.

    Returns
    -------
    forces : jax.Array
        Forces, of shape (N, 3).
    """
    alpha, factor = jnp.array([0., 1.], dtype=positions.dtype)
    return _kick(positions, jnp.zeros_like(positions), alpha, factor, simattrs, sharding_mesh)[0]


@partial(jax.jit, static_argnames=('simattrs', 'sharding_mesh'))
def sort_by_cell(positions, simattrs, sharding_mesh):
    """
    Return the order sorting the particles of each device by their anchor cell in its block and halo.

    Parameters
    ----------
    positions : jax.Array
        Positions, of shape (N, 3).
    simattrs : SimAttrs
        Numerical scheme.
    sharding_mesh : jax.sharding.Mesh
        Device mesh.

    Returns
    -------
    order : jax.Array
        Indices within each device, of shape (N,).
    """
    def get_order(positions):
        halo = simattrs.halo_add + get_resampler(simattrs.resampler).order
        return _resample.sort_by_cell(positions, _get_block_attrs(simattrs.mattrs, sharding_mesh, halo), resampler=simattrs.resampler)[0]

    return jax.shard_map(get_order, mesh=sharding_mesh, in_specs=_particle_spec, out_specs=_particle_spec, check_vma=False)(positions)


@partial(jax.jit, static_argnames=('sharding_mesh', 'inverse'), donate_argnames=('value',))
def reorder(value, order, sharding_mesh, inverse=False):
    """
    Reorder the particles of each device.

    Parameters
    ----------
    value : jax.Array
        Particle array, of shape (N, ...), donated.
    order : jax.Array
        Indices within each device, of shape (N,), see :func:`sort_by_cell`.
    sharding_mesh : jax.sharding.Mesh
        Device mesh.
    inverse : bool, default=False
        If ``True``, put the particles ``value[order]`` back to the order of ``value``.

    Returns
    -------
    value : jax.Array
    """
    def local(value, order):
        if inverse:
            return jnp.zeros_like(value).at[order].set(value, unique_indices=True)
        return value[order]

    return jax.shard_map(local, mesh=sharding_mesh, in_specs=(_particle_spec, _particle_spec), out_specs=_particle_spec, check_vma=False)(value, order)


# Driver


def distribute_mesh(value, mattrs, sharding_mesh):
    """
    Return a mesh sharded over the devices, each process reading the blocks of its own devices only.

    Parameters
    ----------
    value : np.ndarray
        Mesh values, possibly memory-mapped. If smaller than the mesh size, they are repeated periodically.
    mattrs : MeshAttrs
        Mesh attributes.
    sharding_mesh : jax.sharding.Mesh
        Device mesh.

    Returns
    -------
    mesh : RealMeshField
    """
    meshsize = tuple(mattrs.meshsize.tolist())
    assert all(size % tile == 0 for size, tile in zip(meshsize, value.shape)), 'the mesh size must be a multiple of that of the input mesh'

    def get_block(index):
        return np.asarray(value[np.ix_(*[np.arange(size)[sl] % tile for size, sl, tile in zip(meshsize, index, value.shape)])], dtype=mattrs.dtype)

    return RealMeshField(jax.make_array_from_callback(meshsize, NamedSharding(sharding_mesh, _mesh_spec), get_block), attrs=mattrs)


def initial_conditions(mesh, sharding_mesh):
    """
    Return particles on the mesh nodes and their (growth-time) velocities at a = 0, from the linear density at a = 1.

    Parameters
    ----------
    mesh : RealMeshField
        Linear density contrast at a = 1, sharded over its first two axes, see :func:`distribute_mesh`. Its values are deleted here.
    sharding_mesh : jax.sharding.Mesh
        Device mesh.

    Returns
    -------
    positions : jax.Array
        Positions, of shape (N, 3).
    velocities : jax.Array
        Velocities, of shape (N, 3).
    """
    mattrs = mesh.attrs

    @partial(jax.jit, out_shardings=NamedSharding(sharding_mesh, _particle_spec))
    def get_velocities(value):
        velocities = jnp.zeros((math.prod(mattrs.meshsize.tolist()), 3), dtype=value.dtype)
        for axis, force in enumerate(_iter_forces(RealMeshField(value, attrs=mattrs))):
            velocities = velocities.at[:, axis].set(ravel_grid(mattrs, force.value))
        return velocities

    with sharding_mesh:
        velocities = jax.block_until_ready(get_velocities(mesh.value))
        # Donation would not free the density, the outputs having other shapes: 4 bytes a particle held for the whole run
        mesh.value.delete()
        # Made last: held during the transforms, the positions would set the memory peak of the run
        return generate_grid_positions(mattrs), velocities


def check_overflow(overflow):
    """Raise an error if particles left the halo of their block, or if ghost particles did not fit their buffer (``overflow`` of :func:`step`)."""
    excess, ghosts = np.asarray(overflow, dtype='f8')
    if not excess <= 0.:  # or NaN
        raise RuntimeError(f'particles left the halo of their block by {excess:.2f} cells: raise SimAttrs.halo_add')
    if ghosts > 0.:
        raise RuntimeError(f'P3M: {ghosts:.0f} ghost particles did not fit their buffer: raise PPAttrs.capacity')


def nbody(mesh, sharding_mesh, background, a=1., nsteps=5, solver='bullfrog', simattrs=None, sort_every=4, callback=None, timings=None, keep=None,
          sync_every_step=True, **kwargs):
    r"""
    Run a particle-mesh simulation from a = 0, as :func:`jaxsim.nbody.nbody` with ``backend='cuda'`` and ``scan=False``, over several devices.

    Parameters
    ----------
    mesh : RealMeshField
        Linear density contrast at a = 1, sharded over its first two axes, see :func:`distribute_mesh`. Its values are deleted.
    sharding_mesh : jax.sharding.Mesh
        Device mesh, see :func:`jaxpower.create_sharding_mesh`.
    background : Background
        Background cosmology.
    a : float, list, default=1.
        Output scale factor(s).
    nsteps : int, list, default=5
        Number of steps per output.
    solver : str, default='bullfrog'
        'bullfrog' or 'fastpm'.
    simattrs : SimAttrs, dict, default=None
        Numerical scheme, updated by the keyword arguments. The force mesh ``mattrs`` defaults to that of ``mesh``. Without a scheme,
        the defaults are 'tsc', ``compensate=True``, ``halo_add=32`` and ``low_memory=True``.
        With ``pp``, the steps are P3M from the scale factor ``pp.a_start`` on, plain particle-mesh before.
    sort_every : int, default=4
        Number of steps between two sorts of the particles by cell.
    callback : callable, default=None
        If not ``None``, ``callback(isnapshot, positions, velocities)`` is called at each output, instead of returning the particles
        (the state is then not copied).
    timings : list, default=None
        If not ``None``, the (step index, seconds) of each step, the sort included, are appended to it (blocking after each step).
    keep : list, default=None
        Indices of the outputs to return (or to pass to ``callback``); default all. The others are not copied.
    sync_every_step : bool, default=True
        If ``True``, check the halo overflow (a device-to-host copy) and time each step after every step.
        If ``False``, the overflows stay on the devices and are checked once at the end of each output segment, without per-step timing,
        so that consecutive steps are dispatched without waiting for the host.

    Returns
    -------
    outputs : list
        (positions, velocities) of each output, empty with ``callback``; a single tuple if ``a`` is a scalar. The arrays are of shape (N, 3),
        the particles of each device in the order of its Lagrangian block, see :func:`jaxsim.utils.unravel_grid`.
    """
    alpha_fun = _alphas[solver]
    scalar = np.ndim(a) == 0
    a = np.atleast_1d(a)
    nsteps = _distribute_steps(nsteps, len(a))
    simattrs = SimAttrs(dict(_pm_defaults, halo_add=32, low_memory=True) if simattrs is None else simattrs, **kwargs)
    if simattrs.mattrs is None:
        simattrs = simattrs.clone(mattrs=mesh.attrs)
    simattrs_pm = simattrs.clone(pp=None)
    growth_pp = float(background.growth_factor(1. / simattrs.pp.a_start - 1.)) if simattrs.pp and simattrs.pp.a_start > 0. else 0.
    growth = 0.  # growth factor at a = 0
    state = initial_conditions(mesh, sharding_mesh)
    permutation, istep_total, outputs = None, 0, []
    for isnapshot, (anext, nstep) in enumerate(zip(a, nsteps)):
        growth_next = float(background.growth_factor(1. / anext - 1.))
        dgrowth = (growth_next - growth) / nstep
        overflows = []
        for istep in range(nstep):
            growth_step = growth + dgrowth * istep
            alpha = float(alpha_fun(background, growth_step, dgrowth))
            factor = (1. - alpha) / (growth_step + dgrowth / 2.)
            coefficients = jnp.asarray([dgrowth / 2., alpha, factor], dtype=state[0].dtype)
            t0 = time.time()
            if permutation is None or istep_total % sort_every == 0:
                # Sort the particles of each device by cell. permutation gives the current order from the Lagrangian one
                order = sort_by_cell(state[0], simattrs, sharding_mesh)
                state = [reorder(value, order, sharding_mesh) for value in state]
                permutation = order if permutation is None else reorder(permutation, order, sharding_mesh)
            simattrs_step = simattrs if growth_step >= growth_pp * (1. - 1e-9) else simattrs_pm
            *state, overflow = step(*state, coefficients, simattrs_step, sharding_mesh)
            if sync_every_step:
                if timings is not None:
                    jax.block_until_ready(state)
                    timings.append((istep_total, time.time() - t0))
                check_overflow(overflow)
            else:
                overflows.append(overflow)
            istep_total += 1
        if overflows:  # deferred check: the largest overflow of the segment
            check_overflow(jnp.max(jnp.stack(overflows), axis=0))
        growth = growth_next
        last = isnapshot == len(a) - 1
        if keep is not None and isnapshot not in keep:
            continue
        values = [reorder(value if last else jnp.copy(value), permutation, sharding_mesh, inverse=True) for value in state]
        if last:
            state = permutation = None
        if callback is not None:
            callback(isnapshot, *values)
        else:
            outputs.append(tuple(values))
    if scalar and callback is None:
        return outputs[0]
    return outputs
