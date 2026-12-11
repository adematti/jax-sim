r"""
Gaussian initial conditions, drawn directly in Fourier space, one real Gaussian per degree of freedom of the real field,
following ``rg2cgh`` of `montecosmo <https://github.com/hsimonfroy/montecosmo>`_ (H. Simon-Onfroy).
"""

# Drawing the modes in Fourier space costs no transform, and hands the field over in the form the LPT sources want.

import jax
from jax import random
from jax import numpy as jnp
from jax.sharding import PartitionSpec as P

from jaxpower import MeshAttrs, ComplexMeshField, create_sharded_random


@jax.jit
def _pack_hermitian(value):
    r"""
    Remap a real Gaussian mesh onto complex modes of the same shape obeying :math:`\delta_{-k} = \delta_{k}^{*}`.

    Of each :math:`(q, -q)` pair, the representative takes its real part from :math:`q` and its imaginary part
    from :math:`-q`, and the other cell is the conjugate; the self-conjugate cells are real, and take
    :math:`\sqrt{2}` times their entry, which is the variance those modes must have.
    """
    # The representative of each pair is picked by the sign, along the first axis that distinguishes q from -q;
    # cells with q = -q (every coordinate 0 or Nyquist) are self-conjugate. The masks stay broadcast expressions
    # of one-dimensional index arrays, fused into the selection, never mesh-sized arrays
    selected, self_conjugate = False, True
    for axis, size in enumerate(value.shape):
        index = jnp.arange(size).reshape((size,) + (1,) * (value.ndim - axis - 1))
        own_mirror = (2 * index) % size == 0  # i is its own mirror: i = 0, or i = size / 2
        selected = selected | (self_conjugate & (~own_mirror) & (2 * index < size))
        self_conjugate = self_conjugate & own_mirror
    # The value at -k: on an fftfreq-ordered axis, index i maps to (n - i) % n
    mirrored = value
    for axis in range(value.ndim):
        mirrored = jnp.roll(jnp.flip(mirrored, axis=axis), 1, axis=axis)
    pair = jnp.where(selected, value + 1j * mirrored, mirrored - 1j * value)
    return jnp.where(self_conjugate, jnp.sqrt(2.).astype(value.dtype) * value, pair)


@jax.jit
def _hermitian_from_real(value):
    r"""
    Remap a real Gaussian mesh of :math:`N` cells onto the *half* complex mesh, which has exactly :math:`N` degrees of freedom.

    A plane :math:`k` of the last axis that is not its own mirror takes its real part from the slab :math:`k` of the input
    and its imaginary part from the slab :math:`-k`; the first and Nyquist planes, their own mirrors, take the slab each
    has left, hermitian within themselves (:func:`_pack_hermitian`). The result is distributed as the real transform of
    white noise, and is a bijection of the input (a permutation and a reweighting), for any dimension and size.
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
        return jnp.where(sum(kaxis**2 for kaxis in kvec) == 0., 0., value * norm)

    mesh = mesh.apply(kernel, kind='wavenumber')
    if kind == 'real':
        return mesh.c2r()
    return mesh
