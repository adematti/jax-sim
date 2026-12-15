r"""
Particle-mesh and P3M N-body simulations over several GPUs and nodes, with the CUDA kernels of :mod:`~jaxsim.resample`.

The mesh is cut into pencils over a 2D grid of :math:`P_{x} \times P_{y}` devices, and each device keeps the particles born
in its block (Lagrangian decomposition). Forward only, in float32, with the spectral gradient, BullFrog or FastPM.
"""

# Device (i_x, i_y) owns the block of n_x x n_y x N cells (n_x = N / P_x, n_y = N / P_y) and the particles born in it, one per cell,
# which are never exchanged. The price is a halo of ``halo`` cells around the block along the sharded axes, deep enough for the
# particles to stay in, which is checked at every step (check_overflow). Each device paints its particles onto its block and halo,
# the kernel taking the nearest periodic image of each particle. The halos are summed into the neighbours' blocks (ppermute).
# The density is Fourier transformed by a pencil transform (an rfft along the local z, then two all_to_all transposes), which keeps
# half the complex modes, unlike the full complex mesh of jaxdecomp. Each force component is transformed back, its halo is filled
# from the neighbours, and it is read at the particles and kicked into the velocities in place, one component at a time.
# Everything one step does runs inside one shard_map. The particle arrays are laid out as (P_x, P_y, n, 3), with n = n_x n_y N
# particles per device, sharded over the first two axes; the meshes never exist as global arrays.
# At a = 0 (BullFrog) the particles sit on the mesh nodes with the velocity -grad nabla^-2 delta, read exactly there, as in jaxsim.nbody.

import time
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
import jax
from jax import numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
from jaxpower.resamplers import get_resampler

from . import kernels
from . import resample as _resample
from .pp import compute_shortrange_forces
from .lpt import _redshift
from .nbody import _alphas, _distribute_steps


@dataclass(frozen=True)
class Layout:
    """
    Distributed mesh of a simulation and its force options.

    Parameters
    ----------
    meshsize : int
        Number of cells, and particles, per axis.
    boxsize : float
        Side of the cubic box.
    boxcenter : float, default=0.
        Box center, the same along the three axes.
    devices : tuple, default=(1, 1)
        Device grid :math:`(P_{x}, P_{y})`.
    halo : int, default=32
        Number of halo cells around each block along the sharded axes, in which the particles of the block must stay.
    resampler : str, default='tsc'
        'cic', 'tsc' or 'pcs'.
    compensate : bool, default=True
        If ``True``, divide by the painting and reading windows.
    levels : int, default=0
        If > 0, the long-range force is solved on a mesh :math:`2^{\mathrm{levels}}` coarser, and the short-range force locally on each block.
    rsplit : float, default=1.25
        Split scale of the two-mesh force, in cells of the coarse mesh.
    rcut : float, default=4.5
        Reach of the short-range mesh force, in units of ``rsplit``.
    pp : bool, default=False
        If ``True``, P3M: the mesh keeps the long-range force, and the short-range force is summed over particle pairs,
        with ghost particles from the neighbouring devices.
    pp_rsplit : float, default=0.75
        P3M split scale, in cells, as :class:`jaxsim.PPAttrs`.
    pp_rcut : float, default=4.5
        Range of the pair force, in units of ``pp_rsplit``.
    pp_softening : float, default=0.04
        Plummer-equivalent softening length, in cells.
    pp_capacity : float, default=1.3
        Size of the ghost buffers, relative to the number of ghost particles of a uniform distribution.
    pp_subdiv : int, default=2
        Number of chaining cells per pair range, see :func:`jaxsim.pp.compute_shortrange_forces`.
    read_all : bool, default=False
        If ``True``, the three force components are read and kicked in one pass, with two more component meshes in memory.
    """
    meshsize: int
    boxsize: float
    boxcenter: float = 0.
    devices: tuple = (1, 1)
    halo: int = 32
    resampler: str = 'tsc'
    compensate: bool = True
    levels: int = 0
    rsplit: float = 1.25
    rcut: float = 4.5
    pp: bool = False
    pp_rsplit: float = 0.75
    pp_rcut: float = 4.5
    pp_softening: float = 0.04
    pp_capacity: float = 1.3
    pp_subdiv: int = 2
    read_all: bool = False

    def __post_init__(self):
        assert all(self.meshsize % ndevices == 0 for ndevices in self.devices), 'the mesh size must be a multiple of the device grid'
        for ndevices, block, halo in [(self.devices[0], self.nx, self.hx), (self.devices[1], self.ny, self.hy)]:
            assert ndevices == 1 or halo <= block, 'the halo must be at most a block'

    @property
    def nx(self):
        """Block size :math:`n_{x}` along x."""
        return self.meshsize // self.devices[0]

    @property
    def ny(self):
        """Block size :math:`n_{y}` along y."""
        return self.meshsize // self.devices[1]

    @property
    def hx(self):
        """Halo along x, 0 if x is not sharded."""
        return self.halo if self.devices[0] > 1 else 0

    @property
    def hy(self):
        """Halo along y, 0 if y is not sharded."""
        return self.halo if self.devices[1] > 1 else 0

    @property
    def kz(self):
        """Number of Hermitian modes along z, padded to a multiple of :math:`P_{y}` for the transposes."""
        return -(-(self.meshsize // 2 + 1) // self.devices[1]) * self.devices[1]

    @property
    def cellsize(self):
        return self.boxsize / self.meshsize

    @property
    def order(self):
        """Order of the resampler."""
        return _resample._orders[self.resampler]

    @property
    def nlocal(self):
        """Number of particles per device."""
        return self.nx * self.ny * self.meshsize

    @property
    def padded_shape(self):
        """Shape of a block with its halo."""
        return (self.nx + 2 * self.hx, self.ny + 2 * self.hy, self.meshsize)

    @property
    def pp_reach(self):
        """Number of cells beyond its own block from which a device needs particles: the particle drift plus the pair range."""
        return self.halo + int(np.ceil(self.pp_rcut * self.pp_rsplit))

    @property
    def pp_capacities(self):
        """Sizes of the ghost buffers from the x neighbours, from the y neighbours, and from the diagonal neighbours."""
        fraction_x = self.pp_reach / self.nx if self.devices[0] > 1 else 0.
        fraction_y = self.pp_reach / self.ny if self.devices[1] > 1 else 0.
        capacity_x = int(np.ceil(self.pp_capacity * fraction_x * self.nlocal)) + 1024 if fraction_x else 0
        capacity_y = int(np.ceil(self.pp_capacity * fraction_y * self.nlocal)) + 1024 if fraction_y else 0
        capacity_diagonal = int(np.ceil(self.pp_capacity * fraction_y * capacity_x)) + 1024 if fraction_x and fraction_y else 0
        return capacity_x, capacity_y, capacity_diagonal

    @property
    def coarse(self):
        """Layout of the long-range mesh, :math:`2^{\mathrm{levels}}` coarser, whose halo covers the same particle drift."""
        factor = 2**self.levels
        assert self.meshsize % factor == 0
        return Layout(meshsize=self.meshsize // factor, boxsize=self.boxsize, boxcenter=self.boxcenter, devices=self.devices,
                      halo=-(-self.halo // factor) + 2, resampler=self.resampler, compensate=self.compensate)

    @property
    def rs(self):
        """Split scale of the two-mesh force, in fine cells."""
        return self.rsplit * 2**self.levels

    @property
    def short_halo(self):
        """Reach of the short-range mesh force, in fine cells, the resampler included."""
        return int(np.ceil(self.rcut * self.rs)) + self.order

    @property
    def short_shape(self):
        """Shape and halos (along x and y) of the local block on which the short-range mesh force is solved."""
        # The halo is rounded up so that the block size has no prime factor beyond 7 (an FFT of 718 = 2 x 359 took 1.4x that of 700)
        def smooth(size, halo):
            while True:
                remainder = size + 2 * halo
                for prime in (2, 3, 5, 7):
                    while remainder % prime == 0:
                        remainder //= prime
                if remainder == 1:
                    return halo
                halo += 1

        halo_x = smooth(self.nx, self.hx + self.short_halo) if self.devices[0] > 1 else 0
        halo_y = smooth(self.ny, self.hy + self.short_halo) if self.devices[1] > 1 else 0
        return (self.nx + 2 * halo_x, self.ny + 2 * halo_y, self.meshsize), (halo_x, halo_y)


def create_sharding_mesh(devices):
    """Return the :math:`(P_{x}, P_{y})` device mesh, with axes 'x' and 'y' (:func:`jaxpower.create_sharding_mesh` may swap them)."""
    return jax.make_mesh(tuple(devices), axis_names=('x', 'y'), axis_types=(jax.sharding.AxisType.Auto,) * 2)


# Inside the shard_map: per-device arrays


def _geometry(layout, ix, iy, dtype='f4'):
    """Return the (offset, cell size, period, reference) of the padded block (see csrc/resample.cu), for the nearest periodic image of each particle."""
    meshsize, cellsize = layout.meshsize, layout.cellsize
    origin = layout.boxcenter - layout.boxsize / 2.
    offset = jnp.stack([origin + (ix * layout.nx - layout.hx) * cellsize, origin + (iy * layout.ny - layout.hy) * cellsize, jnp.asarray(origin, dtype='f8')])
    reference = [layout.hx + layout.nx / 2. - meshsize / 2., layout.hy + layout.ny / 2. - meshsize / 2., 0.]
    rest = jnp.asarray([cellsize] * 3 + [float(meshsize)] * 3 + reference, dtype='f8')
    return jnp.concatenate([offset.astype('f8'), rest]).astype(dtype)


def _rfft3(value, layout):
    """Transform a real block (n_x, n_y, N) into its complex pencil (kz / P_y, N / P_x, N): kz blocks over 'y', ky blocks over 'x', kx full and last."""
    # Every FFT runs along the last (contiguous) axis, with explicit transposes next to the all-to-alls. Along axes 0 or 1, XLA transposes
    # in and out of each FFT, and a gradient multiply fused into such a transform wrote a strided array (1.7x the time of the transform alone)
    px, py = layout.devices
    value = jnp.fft.rfft(value, axis=2)
    value = jnp.pad(value, ((0, 0), (0, 0), (0, layout.kz - value.shape[2])))
    if py > 1:
        value = jax.lax.all_to_all(value, 'y', split_axis=2, concat_axis=1, tiled=True)  # (n_x, N, kz / P_y)
    value = jnp.fft.fft(jnp.transpose(value, (0, 2, 1)), axis=2)  # (n_x, kz / P_y, N): y last
    if px > 1:
        value = jax.lax.all_to_all(value, 'x', split_axis=2, concat_axis=0, tiled=True)  # (N, kz / P_y, N / P_x)
    return jnp.fft.fft(jnp.transpose(value, (1, 2, 0)), axis=2)  # (kz / P_y, N / P_x, N): x last


def _inverse_x(value, layout):
    """Transform x back to real space, from (kz / P_y, N / P_x, N) to (n_x, kz / P_y, N), with ky full and last."""
    value = jnp.transpose(jnp.fft.ifft(value, axis=2), (2, 0, 1))  # (N, kz / P_y, N / P_x)
    if layout.devices[0] > 1:
        value = jax.lax.all_to_all(value, 'x', split_axis=0, concat_axis=2, tiled=True)  # (n_x, kz / P_y, N)
    return value


def _inverse_yz(value, layout):
    """Transform y and z back to real space, from (n_x, kz / P_y, N) to the real block (n_x, n_y, N)."""
    value = jnp.transpose(jnp.fft.ifft(value, axis=2), (0, 2, 1))  # (n_x, N, kz / P_y)
    if layout.devices[1] > 1:
        value = jax.lax.all_to_all(value, 'y', split_axis=1, concat_axis=2, tiled=True)  # (n_x, n_y, kz)
    return jnp.fft.irfft(value[..., :layout.meshsize // 2 + 1], n=layout.meshsize, axis=2)


def _irfft3(value, layout):
    """Inverse of :func:`_rfft3`."""
    return _inverse_yz(_inverse_x(value, layout), layout)


def _kvec(layout, ix, iy, dtype='f4'):
    """Return the local circular wavenumbers (x, y, z), in [-pi, pi), of the pencil of :func:`_rfft3`, as sparse arrays (kz, ky, kx)."""
    meshsize, (px, py) = layout.meshsize, layout.devices
    frequencies = jnp.asarray(2. * np.pi * np.fft.fftfreq(meshsize), dtype=dtype)
    kx = frequencies
    ky = jax.lax.dynamic_slice(frequencies, (ix * (meshsize // px),), (meshsize // px,))
    kz = jnp.asarray(2. * np.pi * np.arange(layout.kz) / meshsize, dtype=dtype)  # the padding (beyond pi) is zero anyway
    kz = jax.lax.dynamic_slice(kz, (iy * (layout.kz // py),), (layout.kz // py,))
    return kx[None, None, :], ky[None, :, None], kz[:, None, None]


def _shift(value, name, size, direction):
    """Send ``value`` to the neighbour at +direction (periodic) along device axis ``name``, and return what arrives from -direction."""
    return jax.lax.ppermute(value, name, perm=[(index, (index + direction) % size) for index in range(size)])


def _halo_reduce(value, axis, name, block, halo, size):
    """Add the halos of a painted block (..., block + 2 halo, ...) into the neighbours' blocks, and return the block (..., block, ...)."""
    if size == 1 or halo == 0:
        return value
    lower = jax.lax.slice_in_dim(value, 0, halo, axis=axis)
    upper = jax.lax.slice_in_dim(value, block + halo, block + 2 * halo, axis=axis)
    from_lower, from_upper = _shift(upper, name, size, +1), _shift(lower, name, size, -1)
    interior = jax.lax.slice_in_dim(value, halo, block + halo, axis=axis)
    index_lower = [slice(None)] * value.ndim
    index_upper = list(index_lower)
    index_lower[axis], index_upper[axis] = slice(0, halo), slice(block - halo, block)
    interior = interior.at[tuple(index_lower)].add(from_lower)
    return interior.at[tuple(index_upper)].add(from_upper)


def _halo_fill(value, axis, name, block, halo, size):
    """Extend a block (..., block, ...) to (..., block + 2 halo, ...), the halo copied from the neighbours."""
    if size == 1 or halo == 0:
        return value
    lower = _shift(jax.lax.slice_in_dim(value, block - halo, block, axis=axis), name, size, +1)
    upper = _shift(jax.lax.slice_in_dim(value, 0, halo, axis=axis), name, size, -1)
    return jnp.concatenate([lower, value, upper], axis=axis)


def _paint_local(positions, geometry, layout):
    """Paint the particles of a device on its padded block."""
    dtype = positions.dtype
    call = _resample._ffi_call('paint', dtype, jax.ShapeDtypeStruct(layout.padded_shape, dtype))
    return call(positions, jnp.zeros((1,), dtype=dtype), geometry, order=np.int64(layout.order), has_weights=np.int64(0), runs=np.int64(1))


def _read_kick_local(component, positions, velocities, geometry, coefficients, axis, layout):
    """Update in place the velocities along ``axis`` with ``coefficients = (alpha, factor)`` times (velocities, force component read from the padded block)."""
    call = _resample._ffi_call('readkick', velocities.dtype, jax.ShapeDtypeStruct(velocities.shape, velocities.dtype), input_output_aliases={2: 0})
    return call(component[None], positions, velocities, geometry, coefficients, order=np.int64(layout.order), component=np.int64(axis))


def _density_k(positions, layout, ix, iy, geometry):
    """Return the Fourier transform of the painted 1 + delta (one particle per cell on average), compensated twice if asked."""
    px, py = layout.devices
    mesh = _paint_local(positions, geometry, layout)
    mesh = _halo_reduce(mesh, 0, 'x', layout.nx, layout.hx, px)
    mesh = _halo_reduce(mesh, 1, 'y', layout.ny, layout.hy, py)
    delta = _rfft3(mesh, layout)
    del mesh
    if layout.compensate:
        kvec = _kvec(layout, ix, iy)
        compensate = get_resampler(layout.resampler).compensate
        delta = compensate(compensate(delta, kvec), kvec)
    return delta


def _iter_force_components(potential, layout, ix, iy):
    """Yield (axis, -grad_axis potential in real space with its halo, (n_x + 2 h_x, n_y + 2 h_y, N))."""
    px, py = layout.devices
    cellsize = np.float32(layout.cellsize)
    dtype = potential.real.dtype

    def fill_halo(component):
        component = _halo_fill(component, 0, 'x', layout.nx, layout.hx, px)
        return _halo_fill(component, 1, 'y', layout.ny, layout.hy, py)

    component = kernels.gradient(0, cellsize=cellsize)(-potential, _kvec(layout, ix, iy))
    yield 0, fill_halo(_irfft3(component, layout).astype(dtype))
    del component
    # y and z share the first inverse stage (x back to real space, and the all-to-all over 'x'), i k_y and i k_z applying after it:
    # three such all-to-alls a step instead of four (8% off a 2304^3 step over 16 GPUs)
    half = _inverse_x(-potential, layout)
    del potential
    # Wavenumbers (y, z) of the layout (n_x, kz / P_y, N) of _inverse_x
    ky = jnp.asarray(2. * np.pi * np.fft.fftfreq(layout.meshsize), dtype='f4')[None, None, :]
    kz = jnp.asarray(2. * np.pi * np.arange(layout.kz) / layout.meshsize, dtype='f4')
    kz = jax.lax.dynamic_slice(kz, (iy * (layout.kz // py),), (layout.kz // py,))[None, :, None]
    for axis, kaxis in [(1, ky), (2, kz)]:
        component = half * kernels._gradient_eigenvalue(kaxis, cellsize=cellsize).astype(half.dtype)
        yield axis, fill_halo(_inverse_yz(component, layout).astype(dtype))


def _potential(positions, layout, ix, iy, geometry):
    """Return the potential of the painted particles in Fourier space, only its long-range part with P3M."""
    delta = _density_k(positions, layout, ix, iy, geometry)
    kvec = _kvec(layout, ix, iy)
    if layout.pp:  # P3M: the mesh keeps the long range only
        delta = delta * _split_kernel(kvec, layout.pp_rsplit, long=True).astype(delta.real.dtype)
    return kernels.invlaplace(cellsize=np.float32(layout.cellsize))(delta, kvec)


def _split_kernel(kvec, rsplit, long):
    """Return exp(-k^2 r_s^2) (``long``) or 1 minus it, for circular wavenumbers ``kvec`` and ``rsplit`` in cells of that mesh."""
    k2 = sum(kaxis**2 for kaxis in kvec)
    kernel = jnp.exp(-k2 * np.float32(rsplit**2))
    return kernel if long else 1. - kernel


def _pp_kick(positions, velocities, factor, layout, ix, iy):
    """
    Add ``factor`` times the short-range pair force to the velocities.

    Returns
    -------
    velocities : jax.Array
    overflow : jax.Array
        Largest number of ghost particles beyond a buffer (> 0 if a buffer was too small).
    """
    # Ghost particles come from the neighbours, x first, then y, which carries the diagonals. The pair sum of jaxsim.pp then runs on a
    # local box enclosing the block and its reach, periodic as the kernel wants it, but wide enough that nothing wraps. Unused ghost
    # slots are parked where no particle is within the pair range.
    px, py = layout.devices
    meshsize, cellsize = layout.meshsize, layout.cellsize
    reach = layout.pp_reach
    rcut = layout.pp_rcut * layout.pp_rsplit  # in cells
    capacity_x, capacity_y, capacity_diagonal = layout.pp_capacities
    for ndevices, block in [(px, layout.nx), (py, layout.ny)]:
        # One image per ghost: the reach of both sides must not overlap the box, nor, with 2 devices, the block,
        # the lower and upper neighbours being then the same device
        assert ndevices == 1 or (block + 2 * reach <= meshsize and (ndevices > 2 or 2 * reach <= block)), \
            'P3M: blocks too thin for the pair reach ({:d} cells)'.format(reach)

    def block_coordinate(positions, axis):
        # Coordinate along x (0) or y (1), in cells from the start of this device's block, nearest periodic image
        block = (layout.nx, layout.ny)[axis]
        start = (ix, iy)[axis] * block
        coordinate = (positions[:, axis] - np.float32(layout.boxcenter - layout.boxsize / 2.)) / np.float32(cellsize) - start.astype(positions.dtype)
        reference = np.float32(block / 2. - meshsize / 2.)
        return coordinate - np.float32(meshsize) * jnp.floor((coordinate - reference) / np.float32(meshsize))

    def exchange(to_lower, to_upper, values, capacity, name, size):
        # Send the rows of ``to_upper`` to the neighbour at +1 and those of ``to_lower`` to -1, in buffers of ``capacity`` rows
        # (junk beyond the count). Return what arrives from -1 and from +1, as (buffer, count), and the largest count sent.
        def compact(mask):
            return values[jnp.nonzero(mask, size=capacity, fill_value=0)[0]], jnp.sum(mask, dtype='i4')

        upper, count_upper = compact(to_upper)
        lower, count_lower = compact(to_lower)
        from_lower = (_shift(upper, name, size, +1), _shift(count_upper, name, size, +1))
        from_upper = (_shift(lower, name, size, -1), _shift(count_lower, name, size, -1))
        return [from_lower, from_upper], jnp.maximum(count_upper, count_lower)

    sources, valid, overflow = [positions], [jnp.ones(positions.shape[0], dtype=bool)], []
    if px > 1:
        coordinate = block_coordinate(positions, 0)
        ghosts_x, sent = exchange(coordinate < reach, coordinate >= layout.nx - reach, positions, capacity_x, 'x', px)
        overflow.append(sent - capacity_x)
        for ghosts, count in ghosts_x:
            sources.append(ghosts)
            valid.append(jnp.arange(capacity_x) < count)
    if py > 1:
        coordinate = block_coordinate(positions, 1)
        ghosts_y, sent = exchange(coordinate < reach, coordinate >= layout.ny - reach, positions, capacity_y, 'y', py)
        overflow.append(sent - capacity_y)
        for ghosts, count in ghosts_y:
            sources.append(ghosts)
            valid.append(jnp.arange(capacity_y) < count)
        if px > 1:  # the diagonal neighbours: x ghosts passed on along y
            for ghosts, count in ghosts_x:
                coordinate = block_coordinate(ghosts, 1)
                used = jnp.arange(capacity_x) < count
                ghosts_diagonal, sent = exchange(used & (coordinate < reach), used & (coordinate >= layout.ny - reach), ghosts, capacity_diagonal, 'y', py)
                overflow.append(sent - capacity_diagonal)
                for ghosts_from, count_from in ghosts_diagonal:
                    sources.append(ghosts_from)
                    valid.append(jnp.arange(capacity_diagonal) < count_from)
    nlocal = positions.shape[0]
    sources = jnp.concatenate(sources, axis=0)
    valid = jnp.concatenate(valid, axis=0)
    # The local box spans, along a sharded axis, the block +- (reach + 6 pair ranges), centred on the block; along an unsharded axis,
    # the whole box. Unused ghost slots are parked 3 pair ranges beyond the reach, in a chaining cell no particle visits and whose threads
    # return at once (all piled on one point, they made that cell quadratic: a 1152^3 P3M run over 4 GPUs took > 20 min)
    boxsize, boxcenter, coordinates, park = [], [], [], []
    for axis, (block, ndevices) in enumerate([(layout.nx, px), (layout.ny, py), (meshsize, 1)]):
        if ndevices > 1:
            boxsize.append((block + 2. * (reach + 6. * rcut)) * cellsize)
            boxcenter.append(block / 2. * cellsize)
            coordinates.append(block_coordinate(sources, axis) * np.float32(cellsize))
            park.append((block + reach + 3. * rcut) * cellsize)
        else:
            boxsize.append(meshsize * cellsize)
            boxcenter.append(layout.boxcenter)
            coordinates.append(sources[:, axis])
            park.append(layout.boxcenter)
    # On a single device there is no ghost, and no cell to skip: the parking point would be the box centre, where there are particles
    local = jnp.stack(coordinates, axis=-1)
    local = jnp.where(valid[:, None], local, jnp.asarray(park, dtype=local.dtype))
    del sources, coordinates
    forces = compute_shortrange_forces(local, boxsize, boxcenter, rsplit=layout.pp_rsplit * cellsize, rcut=rcut * cellsize,
                                       softening=layout.pp_softening * cellsize, weight=cellsize**3, park=park if px * py > 1 else None, subdiv=layout.pp_subdiv)
    velocities = velocities + factor * forces[:nlocal]
    overflow = jnp.max(jnp.stack(overflow)) if overflow else jnp.asarray(-1, dtype='i4')
    return velocities, overflow


def _kick_split(positions, velocities, layout, ix, iy, geometry, alpha, factor):
    """Update the velocities to ``alpha v + factor (F_short + F_long)``, each force read from its own mesh, one component at a time."""
    px, py = layout.devices
    dtype = positions.dtype
    cellsize = np.float32(layout.cellsize)
    # Short range: the density with a halo deep enough for the particle drift and the short-range reach, solved by a local FFT of that
    # block as if periodic (wrong only within short_halo of its edges, which are cropped), with the kernel 1 - exp(-k^2 r_s^2).
    # No all-to-all.
    mesh = _paint_local(positions, geometry, layout)
    mesh = _halo_reduce(mesh, 0, 'x', layout.nx, layout.hx, px)
    mesh = _halo_reduce(mesh, 1, 'y', layout.ny, layout.hy, py)
    shape, (halo_x, halo_y) = layout.short_shape
    assert halo_x <= layout.nx and halo_y <= layout.ny, 'the short-range halo must be at most a block: fewer devices, or fewer levels'
    mesh = _halo_fill(mesh, 0, 'x', layout.nx, halo_x, px)
    mesh = _halo_fill(mesh, 1, 'y', layout.ny, halo_y, py)
    delta = jnp.fft.rfftn(mesh)
    del mesh
    kvec = (jnp.asarray(2. * np.pi * np.fft.fftfreq(shape[0]), dtype=dtype)[:, None, None],
            jnp.asarray(2. * np.pi * np.fft.fftfreq(shape[1]), dtype=dtype)[None, :, None],
            jnp.asarray(2. * np.pi * np.fft.rfftfreq(shape[2]), dtype=dtype)[None, None, :])
    if layout.compensate:
        compensate = get_resampler(layout.resampler).compensate
        delta = compensate(compensate(delta, kvec), kvec)
    potential = kernels.invlaplace(cellsize=cellsize)(delta * _split_kernel(kvec, layout.rs, long=False).astype(dtype), kvec)
    del delta
    crop = (slice(halo_x - layout.hx, shape[0] - halo_x + layout.hx), slice(halo_y - layout.hy, shape[1] - halo_y + layout.hy))
    coefficients = jnp.stack([alpha, factor])
    for axis in range(3):
        component = jnp.fft.irfftn(kernels.gradient(axis, cellsize=cellsize)(-potential, kvec), s=shape).astype(dtype)[crop]
        velocities = _read_kick_local(component, positions, velocities, geometry, coefficients, axis, layout)
        del component
    del potential
    # Long range: the potential on the coarse mesh (pencil layout), filtered by exp(-k^2 r_s^2)
    coarse = layout.coarse
    geometry = _geometry(coarse, ix, iy, dtype=dtype)
    delta = _density_k(positions, coarse, ix, iy, geometry)
    kvec = _kvec(coarse, ix, iy)
    norm = np.float32(1. / 8**layout.levels)  # 8^levels particles per coarse cell
    delta = delta * (norm * _split_kernel(kvec, layout.rsplit, long=True)).astype(delta.real.dtype)
    potential = kernels.invlaplace(cellsize=np.float32(coarse.cellsize))(delta, kvec)
    del delta
    coefficients = jnp.stack([jnp.ones_like(alpha), factor])
    for axis, component in _iter_force_components(potential, coarse, ix, iy):
        velocities = _read_kick_local(component, positions, velocities, geometry, coefficients, axis, coarse)
        del component
    return velocities


# Jitted, per layout


@partial(jax.jit, static_argnames=('layout', 'sharding_mesh'), donate_argnames=('positions', 'velocities'))
def step(positions, velocities, coefficients, layout, sharding_mesh):
    """
    Make one kick-drift-kick step.

    Parameters
    ----------
    positions : jax.Array
        Positions, of shape (P_x, P_y, n, 3), donated.
    velocities : jax.Array
        Velocities, of shape (P_x, P_y, n, 3), donated.
    coefficients : jax.Array
        Half drift, alpha and kick factor, see :func:`nbody`.
    layout : Layout
        Distributed mesh.
    sharding_mesh : jax.sharding.Mesh
        Device mesh, see :func:`create_sharding_mesh`.

    Returns
    -------
    positions : jax.Array
    velocities : jax.Array
    overflow : jax.Array
        Largest distance (in cells) by which a particle leaves the halo, and largest number of ghost particles beyond their buffer
        (-1 without P3M), see :func:`check_overflow`.
    """
    def local(positions, velocities, coefficients):
        ix, iy = jax.lax.axis_index('x'), jax.lax.axis_index('y')
        positions, velocities = positions[0, 0], velocities[0, 0]
        half, alpha, factor = coefficients[0], coefficients[1], coefficients[2]
        geometry = _geometry(layout, ix, iy, dtype=positions.dtype)
        positions = positions + velocities * half
        if layout.levels:
            velocities = _kick_split(positions, velocities, layout, ix, iy, geometry, alpha, factor)
        else:
            potential = _potential(positions, layout, ix, iy, geometry)
            kick = jnp.stack([alpha, factor])
            if layout.read_all:  # one pass over the particles for the three components (planar (3, ...) mesh, component -1)
                components = jnp.stack([component for _, component in _iter_force_components(potential, layout, ix, iy)])
                del potential
                call = _resample._ffi_call('readkick', velocities.dtype, jax.ShapeDtypeStruct(velocities.shape, velocities.dtype), input_output_aliases={2: 0})
                velocities = call(components, positions, velocities, geometry, kick, order=np.int64(layout.order), component=np.int64(-1))
                del components
            else:
                for axis, component in _iter_force_components(potential, layout, ix, iy):
                    velocities = _read_kick_local(component, positions, velocities, geometry, kick, axis, layout)
                    del component
                del potential
        ghosts = jnp.asarray(-1., dtype='f4')
        if layout.pp:
            velocities, ghosts = _pp_kick(positions, velocities, factor, layout, ix, iy)
            ghosts = jax.lax.pmax(jax.lax.pmax(ghosts.astype('f4'), 'x'), 'y')
        positions = positions + velocities * half
        # How far (in cells) the particles stick out of the region the halo allows, along x and y (<= 0 is fine)
        margin = (layout.order - 1) / 2. + 0.5
        overflow = [jnp.asarray(-1., dtype='f4')]
        for axis, (block, halo) in enumerate([(layout.nx, layout.hx), (layout.ny, layout.hy)]):
            if halo == 0:
                continue
            coordinate = (positions[:, axis] - geometry[axis]) / geometry[3 + axis]
            coordinate = coordinate - geometry[6 + axis] * jnp.floor((coordinate - geometry[9 + axis]) / geometry[6 + axis])
            overflow.append(jnp.maximum(margin - coordinate.min(), coordinate.max() - (block + 2 * halo - 1 - margin)).astype('f4'))
        overflow = jax.lax.pmax(jax.lax.pmax(jnp.max(jnp.stack(overflow)), 'x'), 'y')
        return positions[None, None], velocities[None, None], jnp.stack([overflow, ghosts])

    specs = P('x', 'y')
    return jax.shard_map(local, mesh=sharding_mesh, in_specs=(specs, specs, P()), out_specs=(specs, specs, P()), check_vma=False)(positions, velocities, coefficients)


@partial(jax.jit, static_argnames=('layout', 'sharding_mesh'))
def compute_forces(positions, layout, sharding_mesh):
    """
    Compute the force at the particle positions.

    Parameters
    ----------
    positions : jax.Array
        Positions, of shape (P_x, P_y, n, 3), the particles of each device within its block and halo.
    layout : Layout
        Distributed mesh.
    sharding_mesh : jax.sharding.Mesh
        Device mesh, see :func:`create_sharding_mesh`.

    Returns
    -------
    forces : jax.Array
        Forces, of shape (P_x, P_y, n, 3).
    """
    def local(positions):
        ix, iy = jax.lax.axis_index('x'), jax.lax.axis_index('y')
        positions = positions[0, 0]
        geometry = _geometry(layout, ix, iy, dtype=positions.dtype)
        forces = jnp.zeros_like(positions)
        one = jnp.ones((), dtype=positions.dtype)
        if layout.levels:
            return _kick_split(positions, forces, layout, ix, iy, geometry, jnp.zeros_like(one), one)[None, None]
        potential = _potential(positions, layout, ix, iy, geometry)
        kick = jnp.stack([jnp.zeros_like(one), one])
        for axis, component in _iter_force_components(potential, layout, ix, iy):
            forces = _read_kick_local(component, positions, forces, geometry, kick, axis, layout)
        if layout.pp:
            forces = _pp_kick(positions, forces, one, layout, ix, iy)[0]
        return forces[None, None]

    specs = P('x', 'y')
    return jax.shard_map(local, mesh=sharding_mesh, in_specs=(specs,), out_specs=specs, check_vma=False)(positions)


@partial(jax.jit, static_argnames=('layout', 'sharding_mesh'))
def sort_by_cell(positions, layout, sharding_mesh):
    """
    Return the order sorting the particles of each device by their anchor cell in its padded block.

    Parameters
    ----------
    positions : jax.Array
        Positions, of shape (P_x, P_y, n, 3).
    layout : Layout
        Distributed mesh.
    sharding_mesh : jax.sharding.Mesh
        Device mesh, see :func:`create_sharding_mesh`.

    Returns
    -------
    order : jax.Array
        Local indices, of shape (P_x, P_y, n).
    """
    def local(positions):
        ix, iy = jax.lax.axis_index('x'), jax.lax.axis_index('y')
        positions = positions[0, 0]
        geometry = _geometry(layout, ix, iy, dtype=positions.dtype)
        shape = layout.padded_shape
        anchors = []
        for axis in range(3):
            # Nearest periodic image, then the nearest node for odd orders, the node below for even orders, as the kernels
            coordinate = (positions[:, axis] - geometry[axis]) / geometry[3 + axis]
            coordinate = coordinate - geometry[6 + axis] * jnp.floor((coordinate - geometry[9 + axis]) / geometry[6 + axis])
            anchor = (jnp.round(coordinate) if layout.order % 2 else jnp.floor(coordinate)).astype('i4')
            anchors.append(jnp.clip(jnp.mod(anchor, shape[axis]) if axis == 2 else anchor, 0, shape[axis] - 1))
        key = (anchors[0] * shape[1] + anchors[1]) * shape[2] + anchors[2]
        order = jax.lax.sort((key, jnp.arange(positions.shape[0], dtype='i4')), num_keys=1, is_stable=False)[1]
        return order[None, None]

    specs = P('x', 'y')
    return jax.shard_map(local, mesh=sharding_mesh, in_specs=(specs,), out_specs=specs, check_vma=False)(positions)


@partial(jax.jit, static_argnames=('sharding_mesh',), donate_argnames=('value',))
def _take(value, order, sharding_mesh):
    """Reorder the particles of each device, ``value[order]``, ``value`` being donated."""
    specs = P('x', 'y')
    return jax.shard_map(lambda value, order: value[0, 0][order[0, 0]][None, None], mesh=sharding_mesh,
                         in_specs=(specs, specs), out_specs=specs, check_vma=False)(value, order)


@partial(jax.jit, static_argnames=('sharding_mesh',), donate_argnames=('value',))
def unpermute(value, permutation, sharding_mesh):
    """Put the particles of each device back to their Lagrangian order, given the ``permutation`` of :func:`resort`; ``value`` is donated."""
    def local(value, permutation):
        value, permutation = value[0, 0], permutation[0, 0]
        return jnp.zeros_like(value).at[permutation].set(value, unique_indices=True)[None, None]

    specs = P('x', 'y')
    return jax.shard_map(local, mesh=sharding_mesh, in_specs=(specs, specs), out_specs=specs, check_vma=False)(value, permutation)


# Driver


def initial_conditions(delta, layout, sharding_mesh):
    """
    Return particles on the mesh nodes and their (growth-time) velocities at a = 0, from the linear density at a = 1.

    Parameters
    ----------
    delta : jax.Array
        Linear density contrast at a = 1, of shape (P_x, P_y, n_x, n_y, N), see :func:`make_delta_blocks`. It is deleted here.
    layout : Layout
        Distributed mesh.
    sharding_mesh : jax.sharding.Mesh
        Device mesh, see :func:`create_sharding_mesh`.

    Returns
    -------
    positions : jax.Array
        Positions, of shape (P_x, P_y, n, 3).
    velocities : jax.Array
        Velocities, of shape (P_x, P_y, n, 3).
    """
    def local(delta):
        ix, iy = jax.lax.axis_index('x'), jax.lax.axis_index('y')
        delta = delta[0, 0]
        dtype = delta.dtype
        meshsize, cellsize = layout.meshsize, layout.cellsize
        origin = layout.boxcenter - layout.boxsize / 2.
        indices = [ix * layout.nx + jnp.arange(layout.nx), iy * layout.ny + jnp.arange(layout.ny), jnp.arange(meshsize)]
        coordinates = [(origin + index.astype('f8') * cellsize).astype(dtype) for index in indices]
        positions = jnp.stack(jnp.meshgrid(*coordinates, indexing='ij'), axis=-1).reshape(-1, 3)
        kvec = _kvec(layout, ix, iy)
        potential = kernels.invlaplace(cellsize=np.float32(cellsize))(_rfft3(delta, layout), kvec)
        del delta
        velocities = jnp.zeros_like(positions)
        for axis in range(3):
            component = _irfft3(kernels.gradient(axis, cellsize=np.float32(cellsize))(-potential, kvec), layout).astype(dtype)
            velocities = velocities.at[:, axis].set(component.ravel())
        return positions[None, None], velocities[None, None]

    specs = P('x', 'y')
    state = jax.jit(jax.shard_map(local, mesh=sharding_mesh, in_specs=(specs,), out_specs=(specs, specs), check_vma=False))(delta)
    jax.block_until_ready(state)
    # Donation would not free delta, the outputs having other shapes: 4 bytes a particle held for the whole run
    delta.delete()
    return state


def make_delta_blocks(layout, sharding_mesh, get_block, dtype='f4'):
    """
    Return the linear density as (P_x, P_y, n_x, n_y, N), each device's block built on its own process by
    ``get_block(ix, iy)``, which returns a numpy array (n_x, n_y, N).
    """
    px, py = layout.devices
    shape = (px, py, layout.nx, layout.ny, layout.meshsize)
    sharding = NamedSharding(sharding_mesh, P('x', 'y'))
    arrays = []
    for device, index in sharding.addressable_devices_indices_map(shape).items():
        ix, iy = index[0].start or 0, index[1].start or 0
        arrays.append(jax.device_put(np.asarray(get_block(ix, iy), dtype=dtype)[None, None], device))
    return jax.make_array_from_single_device_arrays(shape, sharding, arrays)


def tiled_block_getter(value, layout):
    """Return ``get_block`` for :func:`make_delta_blocks`, tiling a periodic (m, m, m) linear density ``value``, the mesh size being a multiple of m."""
    size = value.shape[0]
    assert layout.meshsize % size == 0

    def get_block(ix, iy):
        index_x = (ix * layout.nx + np.arange(layout.nx)) % size
        index_y = (iy * layout.ny + np.arange(layout.ny)) % size
        index_z = np.arange(layout.meshsize) % size
        return value[np.ix_(index_x, index_y, index_z)]

    return get_block


def check_overflow(overflow):
    """Raise an error if particles left the halo of their block, or if ghost particles did not fit their buffer (``overflow`` of :func:`step`)."""
    overflow = np.atleast_1d(np.asarray(overflow, dtype='f8'))
    if overflow[0] > 0.:
        raise RuntimeError('particles left the halo of their block by {:.2f} cells: raise Layout.halo'.format(overflow[0]))
    if overflow.size > 1 and overflow[1] > 0.:
        raise RuntimeError('P3M: {:.0f} ghost particles did not fit their buffer: raise Layout.pp_capacity'.format(overflow[1]))


def resort(state, permutation, layout, sharding_mesh):
    """
    Sort the particles of each device by cell.

    Parameters
    ----------
    state : tuple
        Arrays (positions first) of shape (P_x, P_y, n, ...), donated.
    permutation : jax.Array
        Permutation from the Lagrangian order to the current one, or ``None`` for the Lagrangian order.

    Returns
    -------
    state : tuple
    permutation : jax.Array
        Permutation from the Lagrangian order to the sorted one.
    """
    order = sort_by_cell(state[0], layout, sharding_mesh)
    state = tuple(_take(value, order, sharding_mesh) for value in state)
    permutation = order if permutation is None else _take(permutation, order, sharding_mesh)
    return state, permutation


def nbody(delta, layout, sharding_mesh, background, a=1., nsteps=5, solver='bullfrog', sort_every=4, callback=None, timings=None, keep=None,
          pp_from=0., sync_every_step=True):
    r"""
    Run a particle-mesh simulation from a = 0, as :func:`jaxsim.nbody.nbody` with ``backend='cuda'`` and ``scan=False``, on the distributed ``layout``.

    Parameters
    ----------
    delta : jax.Array
        Linear density contrast at a = 1, of shape (P_x, P_y, n_x, n_y, N), see :func:`make_delta_blocks`. It is deleted.
    layout : Layout
        Distributed mesh.
    sharding_mesh : jax.sharding.Mesh
        Device mesh, see :func:`create_sharding_mesh`.
    background : Background
        Background cosmology.
    a : float, list, default=1.
        Output scale factor(s).
    nsteps : int, list, default=5
        Number of steps per output.
    solver : str, default='bullfrog'
        'bullfrog' or 'fastpm'.
    sort_every : int, default=4
        Number of steps between two sorts of the particles by cell.
    callback : callable, default=None
        If not ``None``, ``callback(isnapshot, positions, velocities)`` is called at each output, with the particles in each device's
        Lagrangian order (arrays (P_x, P_y, n, 3)), instead of returning them (the state is then not copied).
    timings : list, default=None
        If not ``None``, the (step index, seconds) of each step, the sort included, are appended to it (blocking after each step).
    keep : list, default=None
        Indices of the outputs to return (or to pass to ``callback``); default all. The others are not copied.
    pp_from : float, default=0.
        With ``layout.pp``, the scale factor from which the steps are P3M, plain PM before (see :class:`~jaxsim.PPAttrs`).
    sync_every_step : bool, default=True
        If ``True``, check the halo overflow (a device-to-host copy) and time each step after every step.
        If ``False``, the overflows stay on the devices and are checked once at the end of each output segment, without per-step timing,
        so that consecutive steps are dispatched without waiting for the host.

    Returns
    -------
    outputs : list
        (positions, velocities) of each output, empty with ``callback``; a single tuple if ``a`` is a scalar.
    """
    alpha_fun = _alphas[solver]
    scalar = np.ndim(a) == 0
    a = np.atleast_1d(a)
    nsteps = _distribute_steps(nsteps, len(a))
    state = initial_conditions(delta, layout, sharding_mesh)
    layout_pm = replace(layout, pp=False)
    growth_pp = float(background.growth_factor(_redshift(pp_from))) if layout.pp and pp_from > 0. else 0.
    growth = float(background.growth_factor(_redshift(0.)))
    permutation, istep_total, outputs = None, 0, []
    for isnapshot, (anext, nstep) in enumerate(zip(a, nsteps)):
        growth_next = float(background.growth_factor(_redshift(anext)))
        dgrowth = (growth_next - growth) / nstep
        overflows = []
        for istep in range(nstep):
            growth_step = growth + dgrowth * istep
            alpha = float(alpha_fun(background, growth_step, dgrowth))
            factor = (1. - alpha) / (growth_step + dgrowth / 2.)
            coefficients = jnp.asarray([dgrowth / 2., alpha, factor], dtype=state[0].dtype)
            t0 = time.time()
            if permutation is None or istep_total % sort_every == 0:
                state, permutation = resort(state, permutation, layout, sharding_mesh)
            is_pp = layout.pp and growth_step >= growth_pp * (1. - 1e-9)
            positions, velocities, overflow = step(*state, coefficients, layout if is_pp else layout_pm, sharding_mesh)
            state = (positions, velocities)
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
        values = [unpermute(value if last else jnp.copy(value), permutation, sharding_mesh) for value in state]
        if last:
            state = permutation = None
        if callback is not None:
            callback(isnapshot, *values)
        else:
            outputs.append(tuple(values))
    if scalar and callback is None:
        return outputs[0]
    return outputs
