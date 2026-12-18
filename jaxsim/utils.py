"""Utilities: particle grids, and conversions between the internal and physical velocity units."""

import math
from functools import partial

import numpy as np
import jax
from jax import numpy as jnp

from jax.sharding import PartitionSpec as P

from jaxpower import MeshAttrs, ParticleField


# Sharding mesh without axes. The code that runs on the block of one device, inside jax.shard_map, enters it, so that jaxpower transforms
# that block on its device rather than with the pencil transform over the current sharding mesh
local_sharding_mesh = jax.sharding.Mesh(np.empty((), dtype=object), ())


def get_block_attrs(mattrs: MeshAttrs, sharding_mesh, halo: int=0):
    """
    Return the attributes of the mesh of the current device, inside :func:`jax.shard_map` over ``sharding_mesh``: its block of ``mattrs``,
    with ``halo`` cells on each side along the axes sharded over several devices.

    Parameters
    ----------
    mattrs : MeshAttrs
        Attributes of the whole mesh.
    sharding_mesh : jax.sharding.Mesh
        Device mesh.
    halo : int, default=0
        Number of halo cells.

    Returns
    -------
    mattrs : MeshAttrs
    """
    ndim = len(mattrs.meshsize)
    ndevices = np.array(sharding_mesh.devices.shape + (1,) * (ndim - sharding_mesh.devices.ndim))
    meshsize = np.asarray(mattrs.meshsize)
    block = meshsize // ndevices
    # the box size and center may be traced (attributes of a mesh passed through jit), the mesh size is static
    cellsize = jnp.asarray(mattrs.boxsize, dtype=float) / meshsize
    index = jnp.stack([jax.lax.axis_index(name) for name in sharding_mesh.axis_names] + [0] * (ndim - sharding_mesh.devices.ndim))
    size = block + 2 * halo * (ndevices > 1)
    # the block and its halo have the same center
    boxcenter = jnp.asarray(mattrs.boxcenter, dtype=float) + (index * block + (block - meshsize) / 2.) * cellsize
    return mattrs.clone(meshsize=size, boxsize=size * cellsize, boxcenter=boxcenter)


def unravel_grid(mattrs: MeshAttrs, value, meshsize=None):
    r"""
    Take a per-particle array back to the Lagrangian grid its particles were generated on.

    ``(nparticles,) + trailing`` becomes ``tuple(meshsize) + trailing``, so that the positions of
    :func:`~jaxsim.nbody.nbody` --- or their velocities, or any weight carried alongside --- can be
    indexed by the mesh node each particle started from:

    .. code-block:: python

        positions, velocities = nbody(mesh, background=background, a=1., nsteps=5)
        positions = unravel_grid(mattrs, positions)   # (nx, ny, nz, 3)
        displacement = positions - unravel_grid(mattrs, generate_grid_positions(mattrs))

    Only meaningful for particles still in the order :func:`generate_grid_positions` made them, which
    the solvers preserve: they move particles, never reorder them.

    A plain ``reshape`` is right on one device and wrong on several. The particles are sharded the
    way the mesh is --- each device holds the block it owns, which under a pencil decomposition is
    not a contiguous range of the flat index --- so the reshape has to happen *within* each device.
    That is what this does, leaving every element where it already was.

    Parameters
    ----------
    mattrs : MeshAttrs
        Mesh attributes, providing ``meshsize`` --- first, as in :func:`generate_grid_positions`,
        whose flattening this undoes. The two are read together, so they read the same way round.
    value : jax.Array
        Per-particle array, of shape ``(nparticles,) + trailing``.
    meshsize : int, array, default=None
        Number of particles per dimension, if not that of ``mattrs``. A scalar is broadcast to
        every dimension.

    Returns
    -------
    value : jax.Array
    """
    # a scalar meshsize is broadcast to every dimension, MeshAttrs knowing how many there are
    meshsize = mattrs.meshsize if meshsize is None else mattrs.clone(meshsize=meshsize).meshsize
    meshsize = tuple(int(size) for size in np.atleast_1d(meshsize))
    value = jnp.asarray(getattr(value, 'value', value))
    shape = meshsize + value.shape[1:]
    # `math.prod`, not `np.prod`: the latter multiplies in the dtype it infers, which wraps around
    # at 2^31 on the sizes this is for --- 1152^3 particles of 3 coordinates is already 4.6e9
    assert math.prod(shape) == value.size, \
        'cannot lay {:d} particles out on a {} grid'.format(value.shape[0], 'x'.join(map(str, meshsize)))
    sharding_mesh = mattrs.sharding_mesh
    names = sharding_mesh.axis_names
    if not names:
        return jnp.reshape(value, shape)
    # Each device reshapes its own share: the mesh is split along its leading axes, so a device holds that many fewer nodes along each.
    # The flat axis carries the blocks of every sharded mesh axis at once, the grid axes carry one each
    local_shape = tuple(size // sharding_mesh.shape[name] for name, size in zip(names, shape)) + tuple(shape[len(names):])
    # Jitted: eagerly, shard_map holds two more copies of the array
    return jax.jit(jax.shard_map(lambda value: jnp.reshape(value, local_shape), mesh=sharding_mesh, in_specs=P(names), out_specs=P(*names)))(value)


def ravel_grid(mattrs: MeshAttrs, value):
    """
    Take an array on the Lagrangian grid to a per-particle array, the inverse of :func:`unravel_grid`:
    ``tuple(mattrs.meshsize) + trailing`` becomes ``(nparticles,) + trailing``, in the order of :func:`generate_grid_positions`.

    Parameters
    ----------
    mattrs : MeshAttrs
        Mesh attributes.
    value : jax.Array
        Array on the grid.

    Returns
    -------
    value : jax.Array
    """
    sharding_mesh = mattrs.sharding_mesh

    def ravel(value):
        return jnp.reshape(value, (-1,) + value.shape[mattrs.ndim:])

    if not sharding_mesh.axis_names:
        return ravel(value)
    # Flatten within each device: a global reshape would reorder the array across devices, a device's block not being
    # a contiguous range of the flat index under a pencil decomposition
    return jax.jit(jax.shard_map(ravel, mesh=sharding_mesh, in_specs=P(*sharding_mesh.axis_names), out_specs=P(sharding_mesh.axis_names)))(value)


def generate_grid_positions(mattrs: MeshAttrs, meshsize=None):
    """
    Return positions on a regular grid filling the box, of shape ``(meshsize.prod(), ndim)``.

    Positions are the mesh nodes themselves (when ``meshsize`` is that of ``mattrs``), such that
    painting or reading with any resampler is exact. Under sharding each device ends up with the
    particles of the mesh block it owns, so painting and reading only ever exchange a halo.

    Parameters
    ----------
    mattrs : MeshAttrs
        Mesh attributes, providing ``boxsize`` and ``boxcenter``.
    meshsize : int, array, default=None
        Number of particles per dimension. Defaults to ``mattrs.meshsize``.

    Returns
    -------
    positions : jax.Array
    """
    if meshsize is not None:
        mattrs = mattrs.clone(meshsize=meshsize)

    # Jitted: eagerly every broadcast is materialised, and a grid of 12 bytes a particle peaks at 76 to build,
    # the largest transient of a whole run
    @jax.jit
    def build():
        # `rcoords` is sharding aware: each device already gets the coordinates of its own block
        coordinates = mattrs.rcoords(kind='position', sparse=False)
        return jnp.column_stack([ravel_grid(mattrs, coordinate) for coordinate in coordinates])

    return build()


def paint(positions, attrs: MeshAttrs, weights=None, normalize: bool=False,
          resampler: str='cic', compensate: bool=False, **kwargs):
    r"""
    Paint positions of shape ``(N, ndim)`` to a mesh.

    With ``normalize``, divide by the mean number of particles per cell, so that what comes out is
    :math:`1 + \delta` --- which is what every density source wants.

    ``compensate`` deconvolves the painting window, as in :mod:`jaxpower`. A field that is read back
    at the very positions it was painted from carries the reading window too, and the solvers
    deconvolve that second one where they read it, see :func:`~jaxsim.lpt.compute_potential`.
    ``interlacing`` (in ``kwargs``) paints to that many grids, shifted by ``i / interlacing`` cell, see :func:`read`.
    """
    toret = ParticleField(positions, weights, attrs=attrs).paint(resampler=resampler, compensate=compensate, **kwargs)
    if normalize:
        size = math.prod(positions.shape[:-1])  # exact: an int dtype would wrap at 2^31
        toret = toret * jnp.asarray(attrs.meshsize.prod(dtype=float) / size, dtype=attrs.rdtype)
    return toret


def read(mesh, positions, **kwargs):
    """
    Read a mesh, in configuration or in Fourier space, at positions of shape ``(N, ndim)``.
    Keyword arguments, such as ``interlacing`` (the transpose of the interlaced painting of :func:`paint`), go to
    :meth:`jaxpower.RealMeshField.read`; a mesh in Fourier space is shifted to the interlaced grids before it is transformed back.
    """
    return mesh.read(positions, **kwargs)


def rsd_positions(positions, velocities, attrs: MeshAttrs=None, background=None, a: float=1., los='z'):
    r"""
    Return positions displaced by redshift-space distortions.

    Velocities are stored in growth units, :math:`v = dx / dD_{1}`, hence the redshift-space
    displacement simply reads :math:`\Delta x = D_{1} f_{1} (v \cdot \hat{n}) \hat{n}`.

    Parameters
    ----------
    positions, velocities : jax.Array
        Particle positions and velocities, as returned by :func:`~jaxsim.lpt.lpt` or :func:`~jaxsim.nbody.nbody`.
    attrs : MeshAttrs, default=None
        Mesh attributes, required for a local line-of-sight, which is measured from ``boxcenter``.
    background : Background
        Background cosmology.
    a : float, default=1.
        Scale factor of the snapshot.
    los : str, array, default='z'
        Line-of-sight: 'x', 'y', 'z', 'local' (radial, from ``boxcenter``), or a vector.

    Returns
    -------
    positions : jax.Array
    """
    z = 1. / a - 1.  # the background follows cosmoprimo and takes redshift
    factor = background.growth_factor(z) * background.growth_rate(z)  # D_1 f_1
    if isinstance(los, str) and los == 'local':
        assert attrs is not None, 'provide the mesh attributes, attrs=..., for a local line-of-sight'
        vlos = positions - attrs.boxcenter
        vlos = vlos / jnp.sqrt(jnp.sum(vlos**2, axis=-1))[..., None]
    else:
        if isinstance(los, str):
            vlos = np.zeros(positions.shape[-1], dtype='f8')
            vlos['xyz'.index(los)] = 1.
        else:
            vlos = np.asarray(los, dtype='f8')
            vlos = vlos / np.sqrt(np.sum(vlos**2))
    return positions + factor * jnp.sum(velocities * vlos, axis=-1)[..., None] * vlos


def velocity_to_peculiar(velocities, background=None, a: float=1.):
    r"""
    Convert growth-time velocities :math:`v = dx / dD_{1}` to peculiar velocities in :math:`\mathrm{km} / \mathrm{s}`,
    :math:`v_\mathrm{pec} = a H(a) D_{1}(a) f_{1}(a) v`.
    """
    z = 1. / a - 1.  # the background follows cosmoprimo and takes redshift
    return a * background.hubble_function(z) * background.growth_factor(z) * background.growth_rate(z) * velocities
