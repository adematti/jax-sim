r"""
Initial conditions.

The usual way to lay down a Gaussian field of given power spectrum --- white noise in real space,
transformed, multiplied by :math:`\sqrt{P(k)}` --- costs one forward transform. Drawing the modes
*directly in Fourier space* costs none, and hands back the field in the very form the LPT sources
want, which matters when the whole point of the solver is to avoid transforming the fine mesh
(see :mod:`~jaxsim.pyramid`). The modes are not free of each other though --- the field is real, so
:math:`\delta_{-k} = \delta_{k}^{*}` --- and :func:`_hermitian_from_real` remaps a mesh of
independent Gaussians onto exactly the degrees of freedom they make.
"""

import jax
from jax import random
from jax import numpy as jnp
from jax.sharding import PartitionSpec as P

from jaxpower import MeshAttrs, ComplexMeshField, create_sharded_random


def _mirror(value, axes=None):
    """Return ``value`` at :math:`-k`: on an ``fftfreq``-ordered axis, index i maps to (n - i) % n."""
    if axes is None:
        axes = tuple(range(value.ndim))
    for axis in axes:
        value = jnp.roll(jnp.flip(value, axis=axis), 1, axis=axis)
    return value


def _pair_masks(shape):
    r"""
    Sort the cells of a mesh into the two families hermitian symmetry makes of them.

    :math:`q` and :math:`-q` are one degree of freedom, not two, so of each pair one cell is picked as
    the representative --- by the sign, along the first axis that distinguishes them --- and the other
    is its conjugate. Cells with :math:`q = -q` (every coordinate 0 or Nyquist) are their own pair, and
    carry a real degree of freedom alone.

    The masks are returned as broadcast expressions of one-dimensional index arrays, never assembled:
    fused into the selection they index, they cost nothing, whereas a mesh-sized array of them would
    cost as much as the field.

    Returns
    -------
    selected, own : bool arrays, the representatives, and the self-conjugate cells.
    """
    selected, undecided = False, True
    for axis, size in enumerate(shape):
        index = jnp.arange(size).reshape((size,) + (1,) * (len(shape) - axis - 1))
        own = (2 * index) % size == 0  # i is its own mirror: i = 0, or i = size / 2
        selected = selected | (undecided & (~own) & (2 * index < size))
        undecided = undecided & own
    return selected, undecided


@jax.jit
def _pack_hermitian(value):
    r"""
    Remap a real Gaussian mesh onto complex modes obeying :math:`\delta_{-k} = \delta_{k}^{*}`.

    One real Gaussian per cell in, one hermitian mode mesh of the same shape out: of each
    :math:`(q, -q)` pair, the representative takes its real part from :math:`q` and its imaginary part
    from :math:`-q`, and the other cell is the conjugate; the self-conjugate cells are real, and take
    :math:`\sqrt{2}` times their entry, which is the variance those modes must have.
    """
    selected, own = _pair_masks(value.shape)
    mirrored = _mirror(value)
    pair = jnp.where(selected, value + 1j * mirrored, mirrored - 1j * value)
    return jnp.where(own, jnp.sqrt(2.).astype(value.dtype) * value, pair)


@jax.jit
def _hermitian_from_real(value):
    r"""
    Remap a real Gaussian mesh onto the *half* complex mesh it has exactly the modes for.

    A real field of :math:`N` cells has :math:`N` degrees of freedom, and so does its half-complex
    transform: the :math:`N (n / 2 + 1)` complex cells are not free, the first and Nyquist planes of
    the last axis being their own mirror. Rather than drawing :math:`2 \times` that many numbers and
    projecting onto the hermitian subspace --- which throws away what it just drew --- this *permutes*
    a mesh of :math:`N` real Gaussians into the modes, one number per degree of freedom:

    - a plane :math:`k` that is not its own mirror is free, and takes its real part from the slab
      :math:`k` of the input and its imaginary part from the slab :math:`-k`, neither of which is used
      anywhere else;
    - the two planes that are their own mirror take the one slab each has left, hermitian within
      themselves, see :func:`_pack_hermitian`.

    The result is therefore distributed exactly as the real transform of a white noise field, but is
    also a *bijection* of it --- a permutation and a reweighting, no arithmetic on the modes --- so the
    field stays parameterized by as many independent Gaussians as it has degrees of freedom. This
    follows ``rg2cgh`` of `montecosmo <https://github.com/hsimonfroy/montecosmo>`_ (H. Simon-Onfroy),
    written here for a mesh of any dimension and any (odd included) size.
    """
    size = value.shape[-1]
    nyquist = size // 2
    # planes 1 .. nfree are free: -k is not stored, so nothing constrains them
    nfree = nyquist - 1 + size % 2
    # their imaginary parts come from the slabs of -k, in reverse
    free = value[..., 1:nfree + 1] + 1j * value[..., size - nfree:][..., ::-1]
    planes = [_pack_hermitian(value[..., 0])[..., None], free]
    if size % 2 == 0:
        planes.append(_pack_hermitian(value[..., nyquist])[..., None])
    return jnp.concatenate(planes, axis=-1)


def generate_gaussian_mesh(mattrs: MeshAttrs, power=lambda kvec: 1., seed: int=42,
                           unitary_amplitude: bool=False, kind: str='complex'):
    r"""
    Generate a Gaussian field of given power spectrum, drawing its Fourier modes directly.

    The real and imaginary parts of each mode carry variance :math:`P(k) / (2 V_\mathrm{cell})`, so
    that :math:`\langle |\delta_k|^2 \rangle = P(k)`, with the convention of :mod:`jaxpower`. Modes
    that are their own conjugate (the corners of the Fourier box) are real, with twice that variance.
    They come from a mesh of independent real Gaussians, remapped one for one onto the degrees of
    freedom a real field has, see :func:`_hermitian_from_real`.

    Parameters
    ----------
    mattrs : MeshAttrs
        Mesh attributes.
    power : Callable
        Power spectrum, called on the wavevector.
    seed : int
        Random seed.
    unitary_amplitude : bool, default=False
        If ``True``, fix the amplitude of each mode to :math:`\sqrt{P(k)}` and keep only its phase random.
    kind : str, default='complex'
        'complex' to return the field in Fourier space --- what this is for --- or 'real' to
        transform it back, which costs the one transform the direct drawing avoids.

    Returns
    -------
    mesh : ComplexMeshField, RealMeshField
    """
    out_specs = P(*mattrs.sharding_mesh.axis_names)
    if mattrs.is_real:
        # exactly as many real Gaussians as the field has degrees of freedom, remapped onto the modes
        sample = lambda key, shape: random.normal(key, shape, dtype=mattrs.rdtype)
        shape = tuple(int(size) for size in mattrs.meshsize)
        value = create_sharded_random(sample, seed, shape=shape, out_specs=out_specs)
        # jaxdecomp has no real transform, so there the mesh stores every mode, and the symmetry
        # relates the two halves of it rather than living inside a plane of it
        value = _hermitian_from_real(value) if mattrs.is_hermitian else _pack_hermitian(value)
    else:  # a genuinely complex field: nothing constrains its modes

        def sample(key, shape):
            keys = random.split(key)
            return (random.normal(keys[0], shape, dtype=mattrs.rdtype)
                    + 1j * random.normal(keys[1], shape, dtype=mattrs.rdtype))

        value = create_sharded_random(sample, seed, shape=mattrs.create(kind='complex').shape, out_specs=out_specs)
    mesh = ComplexMeshField(value, attrs=mattrs)

    def kernel(value, kvec):
        # jaxpower transforms without normalization, so a field of power spectrum P(k) has
        # <|delta_k|^2> = N^2 P(k) / V, with N the number of cells and V the volume: that is what
        # white noise of unit variance, transformed and multiplied by sqrt(P / V_cell), gives.
        # Each of the real and imaginary parts thus carries half of it.
        norm = mesh.meshsize.prod(dtype=float) * jnp.sqrt(power(kvec) / mesh.boxsize.prod() / 2.)
        if unitary_amplitude:
            norm = norm * jnp.sqrt(2.) / jnp.where(jnp.abs(value) == 0., 1., jnp.abs(value))
        # the zero mode is the mean density, not a fluctuation: it is zero whatever the power
        # spectrum says there --- and a P(k = 0) that is infinite, or the nan a log-log interpolator
        # returns, would otherwise take the whole field with it
        return jnp.where(sum(kk**2 for kk in kvec) == 0., 0., value * norm)

    mesh = mesh.apply(kernel, kind='wavenumber')
    if kind == 'real':
        return mesh.c2r()
    return mesh
