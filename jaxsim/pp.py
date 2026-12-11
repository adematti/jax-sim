r"""
Short-range particle-particle force of a particle-particle / particle-mesh (P3M) split, following Gadget's TreePM
(`Springel 2005 <https://arxiv.org/abs/astro-ph/0505010>`_, Eqs. 4--6).

The particle mesh solves the potential multiplied by :math:`e^{-k^{2} r_{s}^{2}}` (:func:`longrange_kernel`), and the
particles sum the complementary short-range force over the pairs closer than :math:`r_\mathrm{cut}`,

.. math::

    F_{i} = \frac{w}{4 \pi} \sum_{j} (x_{j} - x_{i}) \frac{S(r)}{r^{3}}, \quad
    S(r) = \mathrm{erfc}\left(\frac{r}{2 r_{s}}\right) + \frac{r}{r_{s} \sqrt{\pi}} e^{-r^{2} / 4 r_{s}^{2}},

with :math:`w = V / N` the volume carried by a particle (:math:`\nabla^{2} \phi = \delta`, :math:`F = -\nabla \phi`),
and :math:`1 / r^{3}` softened by Gadget's spline kernel below :math:`2.8 \epsilon`.
"""

import math

import numpy as np
import jax
from jax import numpy as jnp

from . import kernels


def shortrange_factor(r, rsplit: float, softening: float=0.):
    r"""
    Return the factor :math:`K(r) = S(r) f(r)` of the short-range force :math:`(x_{j} - x_{i}) K(r)` of a pair, up to
    the normalization :math:`w / 4 \pi`, with :math:`f(r) = 1 / r^{3}` softened below :math:`2.8 \epsilon`.

    Parameters
    ----------
    r : array
        Pair separations.
    rsplit : float
        Split scale :math:`r_{s}`.
    softening : float, default=0.
        Plummer-equivalent softening length :math:`\epsilon`.

    Returns
    -------
    factor : jax.Array
    """
    r = jnp.asarray(r)
    u = r / (2. * rsplit)
    shortrange = jax.scipy.special.erfc(u) + 2. / np.sqrt(np.pi) * u * jnp.exp(-u**2)
    spline_radius = 2.8 * softening
    newton = 1. / r**3
    if spline_radius > 0.:
        # Gadget-2's spline kernel, inside and outside half the spline radius
        q = r / spline_radius
        inner = (10.666666666667 + q**2 * (32. * q - 38.4)) / spline_radius**3
        outer = (21.333333333333 - 48. * q + 38.4 * q**2 - 10.666666666667 * q**3 - 0.066666666667 / q**3) / spline_radius**3
        newton = jnp.where(r >= spline_radius, newton, jnp.where(q < 0.5, inner, outer))
    return shortrange * newton


def pair_table(rsplit: float, rcut: float, softening: float=0., size: int=4096):
    r"""
    Return the table the GPU kernel interpolates in place of :func:`shortrange_factor`, :math:`g(r) = K(r) r^{3}` at
    ``size + 1`` separations evenly spaced over :math:`[0, r_\mathrm{cut}]`, in single precision.

    Parameters
    ----------
    rsplit : float
        Split scale :math:`r_{s}`.
    rcut : float
        Range of the pair force.
    softening : float, default=0.
        Plummer-equivalent softening length :math:`\epsilon`.
    size : int, default=4096
        Number of intervals; 0 for no table, returned as an array of one zero.

    Returns
    -------
    table : np.ndarray
    """
    if not size:
        return np.zeros(1, dtype='f4')
    # numpy, as the table is an input of the kernel, built outside any trace
    from scipy.special import erfc
    r = rcut * np.arange(size + 1, dtype='f8') / size
    u = r / (2. * rsplit)
    table = erfc(u) + 2. / np.sqrt(np.pi) * u * np.exp(-u**2)
    spline_radius = 2.8 * softening
    if spline_radius > 0.:
        # the spline kernel of shortrange_factor, times r^3
        q = r / spline_radius
        with np.errstate(divide='ignore', invalid='ignore'):
            inner = (10.666666666667 + q**2 * (32. * q - 38.4)) * q**3
            outer = (21.333333333333 - 48. * q + 38.4 * q**2 - 10.666666666667 * q**3) * q**3 - 0.066666666667
        table = table * np.where(r >= spline_radius, 1., np.where(q < 0.5, inner, outer))
    return table.astype('f4')


def longrange_kernel(rsplit: float, cellsize):
    r"""
    Return the Fourier kernel :math:`e^{-k^{2} r_{s}^{2}}` that leaves the long-range part of the potential to the mesh.

    Parameters
    ----------
    rsplit : float
        Split scale :math:`r_{s}`, in physical units.
    cellsize : float, array
        Cell size of the mesh the kernel is applied to.

    Returns
    -------
    kernel : callable
    """
    # kernels.gaussian is exp(-k^2 R^2 / 2)
    return kernels.gaussian(radius=np.sqrt(2.) * rsplit, cellsize=cellsize)


def get_scales(simattrs):
    """
    Return the split scale, the range and the softening of the pair force in physical units, from the settings
    ``simattrs.pp``, given in cells of the (cubic) force mesh ``simattrs.mattrs``.

    Returns
    -------
    rsplit, rcut, softening : float
    """
    # from boxsize and meshsize, which stay concrete under jit (mattrs.cellsize does not)
    cellsize = np.asarray(simattrs.mattrs.boxsize, dtype='f8') / np.asarray(simattrs.mattrs.meshsize)
    if not np.allclose(cellsize, cellsize[0], rtol=1e-6):
        raise ValueError('the force split needs cubic cells, got cell sizes {}'.format(cellsize))
    # a Python float, weakly typed: a numpy float64 would promote single-precision meshes under x64
    cellsize = float(cellsize[0])
    rsplit = simattrs.pp.rsplit * cellsize
    return rsplit, simattrs.pp.rcut * rsplit, simattrs.pp.softening * cellsize


def compute_shortrange_forces(positions, boxsize, boxcenter=0., rsplit: float=1., rcut: float=4.5,
                              softening: float=0., backend: str='cuda', weight: float=None, subdiv: int=2, park=None,
                              table: int=0):
    r"""
    Return the short-range force on each particle.

    Parameters
    ----------
    positions : jax.Array
        Positions, of shape ``(N, 3)``, in a periodic box. They do not need to be wrapped into it.
    boxsize : float, array
        Box size.
    boxcenter : float, array, default=0.
        Box center.
    rsplit : float, default=1.
        Split scale :math:`r_{s}`, in physical units.
    rcut : float, default=4.5
        Range of the pair force, in physical units.
    softening : float, default=0.
        Plummer-equivalent softening length :math:`\epsilon`, in physical units.
    backend : str, default='cuda'
        'cuda' for the GPU kernel on one device, 'direct' for the sum over all pairs, :math:`O(N^{2})`, for tests.
    weight : float, default=None
        Volume :math:`w` carried by a particle. Defaults to the box volume over the number of particles.
    subdiv : int, default=2
        Each particle visits the :math:`(2 \mathrm{subdiv} + 1)^{3}` neighbour cells of side ``rcut / subdiv``
        around its own, from 1 to 4.
    park : array, default=None
        A point at least ``2 rcut`` away from every particle that matters. The particles of its neighbour cell
        (unused buffer slots placed there) neither feel nor exert any force, and their force is returned as 0.
    table : int, default=0
        Number of intervals of the table (:func:`pair_table`) from which the float32 kernel interpolates the pair
        factor; 0 to evaluate it exactly. The table is slightly faster, with errors near the softening length.

    Returns
    -------
    forces : jax.Array
        Forces, of the same shape and dtype as ``positions``.
    """
    positions = jnp.asarray(positions)
    size = positions.shape[0]
    boxsize = np.broadcast_to(np.asarray(boxsize, dtype='f8'), (3,))
    boxcenter = np.broadcast_to(np.asarray(boxcenter, dtype='f8'), (3,))
    if weight is None:
        weight = float(np.prod(boxsize)) / size  # weakly typed, as in get_scales
    norm = weight / (4. * np.pi)
    dtype = positions.dtype

    if backend == 'direct':
        # all pairs, minimum image, by chunks of 256 particles
        chunksize = 256
        nchunks = math.ceil(size / chunksize)
        padded = jnp.concatenate([positions, jnp.zeros((nchunks * chunksize - size, 3), dtype=dtype)], axis=0)
        boxsize_array = jnp.asarray(boxsize, dtype=dtype)

        def chunk_forces(chunk):
            separations = positions[None, :, :] - chunk[:, None, :]
            separations = separations - boxsize_array * jnp.round(separations / boxsize_array)
            r2 = jnp.sum(separations**2, axis=-1)
            mask = (r2 < rcut**2) & (r2 > 0.)
            factor = jnp.where(mask, shortrange_factor(jnp.sqrt(jnp.where(mask, r2, 1.)), rsplit, softening), 0.)
            return jnp.sum(separations * factor[..., None], axis=1)

        forces = jax.lax.map(chunk_forces, padded.reshape(nchunks, chunksize, 3)).reshape(-1, 3)[:size]
        return (norm * forces).astype(dtype)
    if backend != 'cuda':
        raise ValueError('unknown backend {}, choose from [\'cuda\', \'direct\']'.format(backend))

    from jaxpower.mesh import get_sharding_mesh
    from . import _cuda
    if _cuda is None:
        raise RuntimeError('jaxsim was installed without its CUDA extension: use backend=\'direct\'')
    if get_sharding_mesh().axis_names:
        raise NotImplementedError('the short-range force runs on one device: shard with jaxsim.distributed instead')
    if dtype not in [np.dtype('f4'), np.dtype('f8')]:
        raise ValueError('positions must be float32 or float64, got {}'.format(dtype))
    # the neighbour cells, of side rcut / subdiv
    nchain = np.floor(boxsize / (rcut / subdiv)).astype('i8')
    if np.any(nchain < 2 * subdiv + 1):
        raise ValueError('rcut = {} is too large for the box {}: the chaining mesh must be {:d} cells wide at least'.format(rcut, boxsize, 2 * subdiv + 1))
    if np.prod(nchain) >= 2**31:
        raise ValueError('the chaining mesh {} is too large'.format(nchain))
    # particles wrapped into the box (the kernel finds the periodic image of a cell by shifting it by the box size)
    offset = jnp.asarray(boxcenter - boxsize / 2., dtype=dtype)
    boxsize_array = jnp.asarray(boxsize, dtype=dtype)
    wrapped = jnp.mod(positions - offset, boxsize_array)
    wrapped = jnp.where(wrapped >= boxsize_array, wrapped - boxsize_array, wrapped)  # mod may round up to the box size
    # sorted by cell, with the first particle and the number of particles of each cell; int32 throughout, as the
    # kernel reads them (numpy's int64 nchain would promote them under x64)
    index = jnp.floor(wrapped * jnp.asarray(nchain / boxsize, dtype=dtype)).astype('i4')
    index = jnp.clip(index, 0, jnp.asarray(nchain - 1, dtype='i4'))
    nchain32 = nchain.astype('i4')
    cells = (index[:, 0] * nchain32[1] + index[:, 1]) * nchain32[2] + index[:, 2]
    cells, order = jax.lax.sort((cells, jnp.arange(size, dtype='i4')), num_keys=1, is_stable=False)
    count = jnp.bincount(cells, length=np.prod(nchain)).astype('i4')
    start = (jnp.cumsum(count) - count).astype('i4')
    skip_cell = -1
    if park is not None:  # the cell of the parking point, computed as above
        wrapped_park = np.mod(np.asarray(park, dtype='f8') - (boxcenter - boxsize / 2.), boxsize)
        park_index = np.clip(np.floor(wrapped_park * nchain / boxsize).astype('i8'), 0, nchain - 1)
        skip_cell = (park_index[0] * nchain[1] + park_index[1]) * nchain[2] + park_index[2]
    single = dtype == np.dtype('f4')
    call = jax.ffi.ffi_call('jaxsim_pp_force_' + ('f32' if single else 'f64'), jax.ShapeDtypeStruct(positions.shape, dtype))
    forces = call(wrapped[order], cells, start, count, jnp.asarray(pair_table(rsplit, rcut, softening, table if single else 0)),
                  nchain0=nchain[0], nchain1=nchain[1], nchain2=nchain[2],
                  boxsize0=boxsize[0], boxsize1=boxsize[1], boxsize2=boxsize[2],
                  rsplit=np.float64(rsplit), rcut=np.float64(rcut), softening=np.float64(softening), subdiv=np.int64(subdiv),
                  skip_cell=np.int64(skip_cell))
    # back to the order the particles came in
    return jnp.zeros_like(forces).at[order].set(jnp.asarray(norm, dtype=dtype) * forces, unique_indices=True)


def compute_pp_forces(positions, simattrs, backend: str='cuda'):
    """
    Return the short-range force on each particle, with the settings ``simattrs.pp`` on the force mesh
    ``simattrs.mattrs``, the complement of the long-range force of that mesh. See :func:`compute_shortrange_forces`.
    """
    rsplit, rcut, softening = get_scales(simattrs)
    mattrs = simattrs.mattrs
    return compute_shortrange_forces(positions, mattrs.boxsize, mattrs.boxcenter, rsplit=rsplit, rcut=rcut,
                                     softening=softening, backend=backend)
