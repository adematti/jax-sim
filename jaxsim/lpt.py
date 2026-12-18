r"""
Lagrangian perturbation theory to first (Zel'dovich), second and third order, and the mesh force.

Particles start on a regular grid of Lagrangian positions :math:`q` and are displaced to

.. math:: x = q + D_{1}(a) \Psi^{(1)}(q) + D_{2}(a) \Psi^{(2)}(q) + \sum_{i \in \{a, b, c\}} D_{3i}(a) \Psi^{(3i)}(q),

with :math:`\nabla \cdot \Psi^{(1)} = -\delta_\mathrm{lin}`, :math:`\nabla \cdot \Psi^{(2)} = \delta^{(2)}`,
:math:`\delta^{(2)} = \sum_{i < j} \left( \phi_{,ii} \phi_{,jj} - \phi_{,ij}^{2} \right)`,
:math:`\nabla^{2} \phi = \delta_\mathrm{lin}`, and :math:`D_{2} \simeq -3/7 D_{1}^{2}`
(see e.g. Eq. 3.5 and 3.7 of `Rampf, List & Hahn 2024 <https://arxiv.org/abs/2409.19049>`_,
or Eq. 2 and 3 of `Jenkins 2010 <https://arxiv.org/abs/0910.0258>`_).

With :math:`\nabla^{2} \phi^{(2)} = \delta^{(2)}`, the third order has two longitudinal terms,
:math:`\nabla \cdot \Psi^{(3a,b)} = -\delta^{(3a,b)}`, and a transverse one, :math:`\Psi^{(3c)} = -\nabla \times \nabla^{-2} T`:

.. math::

    \delta^{(3a)} &= \det \phi_{,ij}, \\
    \delta^{(3b)} &= \sum_{i < j} \left[ \frac{1}{2} \left( \phi_{,ii} \phi^{(2)}_{,jj} + \phi^{(2)}_{,ii} \phi_{,jj} \right)
                      - \phi_{,ij} \phi^{(2)}_{,ij} \right], \\
    T_{i} &= \epsilon_{ijk} \phi_{,jl} \phi^{(2)}_{,lk}.

Velocities are the derivative of the position with respect to the growth factor,
:math:`v = dx / dD_{1}`, which is the natural time variable of the solvers in :mod:`~jaxsim.nbody`.
"""

from functools import partial

import numpy as np
import jax
from jax import numpy as jnp

from jaxpower import RealMeshField, ComplexMeshField, iter_gradient
from jaxpower.resamplers import get_resampler

from . import kernels
from . import utils
from . import SimAttrs
from .utils import generate_grid_positions


def compute_potential(mesh, simattrs=None, **kwargs):
    r"""
    Return the (rescaled) gravitational potential :math:`\phi`, such that :math:`\nabla^{2} \phi = \delta`.

    Parameters
    ----------
    mesh : RealMeshField, ComplexMeshField, jax.Array
        Density contrast, or particle positions, which are then painted, see :func:`~jaxsim.utils.paint`.
    simattrs : SimAttrs, dict, default=None
        Numerical scheme, see :class:`~jaxsim.SimAttrs`; ``laplace_order`` and ``smoothing``
        are what matter here, on top of the painting settings.

    Returns
    -------
    potential : ComplexMeshField
    """
    simattrs = SimAttrs(simattrs, **kwargs)
    if not isinstance(mesh, (RealMeshField, ComplexMeshField)):  # positions
        assert simattrs.mattrs is not None, 'provide the mesh attributes, attrs=..., to paint input positions'
        # normalized to 1 + delta: the zero mode is removed by the inverse Laplace kernel anyway
        mesh = utils.paint(mesh, simattrs.mattrs, normalize=True, out='complex', resampler=simattrs.resampler,
                           compensate=simattrs.compensate, interlacing=simattrs.interlacing, halo_add=simattrs.halo_add)
        if simattrs.compensate:
            # the painting window is deconvolved by `paint`; the force is read back at the very
            # positions it was painted from, so the reading window is there to deconvolve as well
            mesh = mesh.apply(get_resampler(simattrs.resampler).compensate)
    elif isinstance(mesh, RealMeshField):
        mesh = mesh.r2c()
    toret = mesh.apply(kernels.invlaplace(mesh.attrs, order=simattrs.laplace_order))
    if simattrs.smoothing:
        toret = toret.apply(kernels.gaussian(radius=simattrs.smoothing))
    return toret


def iter_forces(mesh, positions=None, simattrs=None, filters=(), **kwargs):
    r"""
    Yield the components of :math:`-\nabla \nabla^{-2} \delta`, read at input positions, one at a time.

    Consuming them one by one, rather than through :func:`compute_forces`, avoids holding
    all components at once --- which matters for large particle numbers.
    See :func:`compute_forces` for parameters.
    """
    simattrs = SimAttrs(simattrs, **kwargs)
    painted = not isinstance(mesh, (RealMeshField, ComplexMeshField))
    if positions is None:  # the mesh is then the positions themselves
        assert painted, 'provide positions where to read the force'
        positions = mesh
    potential = compute_potential(mesh, simattrs)
    for kernel in filters:
        potential = potential.apply(kernel)
    gradient_kernel = partial(kernels.gradient, potential.attrs, order=simattrs.gradient_order)
    # a force painted from positions is read back on the same interlaced grids; a mesh given as input was painted by no one
    interlacing = simattrs.interlacing if painted else 1
    if interlacing > 1:  # the interlaced read shifts the force in Fourier space
        gradients = (potential.apply(gradient_kernel(axis)) for axis in range(potential.attrs.ndim))
    else:
        gradients = iter_gradient(potential, gradient_kernel)
    for gradient in gradients:
        yield utils.read(-gradient, positions, resampler=simattrs.resampler, interlacing=interlacing, halo_add=simattrs.halo_add)


def compute_forces(mesh, positions=None, simattrs=None, filters=(), **kwargs):
    r"""
    Return :math:`-\nabla \nabla^{-2} \delta`, read at input positions.

    This is the gravitational force (in units where the equation of motion in growth time is
    :math:`d^{2} x / dD_{1}^{2} \propto -\nabla \phi`), and, applied to the linear density contrast,
    the first order LPT displacement :math:`\Psi^{(1)}`.

    Parameters
    ----------
    mesh : RealMeshField, ComplexMeshField, jax.Array
        Density contrast, or particle positions, which are then painted, see :func:`~jaxsim.utils.paint`.
    positions : jax.Array, default=None
        Positions where to read the force. Defaults to input positions, if that is what the mesh is.
    simattrs : SimAttrs, dict, default=None
        Numerical scheme, see :class:`~jaxsim.SimAttrs`. Keyword arguments update it, so that
        ``compute_forces(mesh, positions, resampler='pcs')`` says all it needs to.
    filters : list, default=()
        Fourier kernels applied to the potential, such as the long-range kernel of a force split (:func:`jaxsim.pp.longrange_kernel`).

    Returns
    -------
    forces : jax.Array
        Array of shape ``(len(positions), ndim)``.
    """
    return jnp.stack(list(iter_forces(mesh, positions, simattrs, filters=filters, **kwargs)), axis=-1)


def lpt(mesh, positions=None, background=None, a: float=1., order: int=2, with_velocity: bool=True, simattrs=None, **kwargs):
    r"""
    Displace particles from their Lagrangian positions with LPT.

    Parameters
    ----------
    mesh : RealMeshField, ComplexMeshField
        Linear density contrast, linearly extrapolated to :math:`a = 1`
        (i.e. generated with the linear power spectrum at :math:`a = 1`).
    positions : jax.Array, default=None
        Lagrangian positions. Defaults to the regular grid of the mesh, see :func:`~jaxsim.utils.generate_grid_positions`.
    background : Background
        Background cosmology, providing the growth factors.
    a : float, default=1.
        Scale factor at which to evaluate the displacement.
    order : int, default=2
        LPT order, 1 (Zel'dovich), 2 or 3.
    with_velocity : bool, default=True
        Whether to compute velocities. Skipping them saves three FFTs and one particle-sized array.
    simattrs : SimAttrs, dict, default=None
        Numerical scheme, see :class:`~jaxsim.SimAttrs`. Keyword arguments update it, e.g.
        ``resampler='pcs'``.

    Returns
    -------
    positions, velocities : jax.Array
        Displaced positions, and velocities :math:`v = dx / dD_{1}` (``None`` if not requested).
    """
    if order not in (1, 2, 3):
        raise ValueError(f'LPT orders 1, 2 and 3 are implemented, got {order}')
    simattrs = SimAttrs(simattrs, **kwargs)
    delta = mesh.r2c() if isinstance(mesh, RealMeshField) else mesh
    mattrs = delta.attrs
    # All growth factors vanish at a = 0, and so do their derivatives beyond first order: the particles stay in place, with the first order velocity.
    # The higher orders, by far the most expensive part, are then not computed. The value of a is unknown if it is traced
    at_rest = not isinstance(a, jax.core.Tracer) and float(a) == 0.
    if at_rest: order = 1

    # Sources S of the displacements -grad nabla^-2 S beyond first order: (order of the growth factor, sign, source)
    sources, curl = [], None
    if order >= 2:
        potential = compute_potential(delta, simattrs)
        components = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]  # the independent components of a symmetric tensor

        def get_hessian(potential, axis1, axis2):
            return potential.apply(kernels.hessian(mattrs, axis1, axis2, order=simattrs.gradient_order)).c2r().value

    if order == 2:

        def accumulate(carry, pair):
            # The products of diagonal terms, phi_11 phi_00 + phi_22 (phi_00 + phi_11), minus the squared off-diagonal ones
            source, trace = carry
            component, diagonal = get_hessian(potential, *pair), pair[0] == pair[1]
            return (source + jnp.where(diagonal, component * trace, -component**2), trace + jnp.where(diagonal, component, 0.)), None

        # A scan holds a single component of the Hessian at a time. The carry is built through jaxpower, so that it is sharded as the Hessian is
        zero = mattrs.create(kind='real', fill=0.).value
        source2 = jax.lax.scan(accumulate, (zero, zero), xs=np.array(components))[0][0]
        sources.append((2, -1., RealMeshField(source2, attrs=mattrs).r2c()))
        del potential, zero, source2

    if order == 3:
        # Here the six components of the Hessian of the potential, then of that of the second order potential, are all needed at once
        hessian1, hessian2 = {}, {}
        for axis1, axis2 in components:
            hessian1[axis1, axis2] = hessian1[axis2, axis1] = get_hessian(potential, axis1, axis2)
        pairs = [(0, 1), (0, 2), (1, 2)]
        source2 = sum(hessian1[i, i] * hessian1[j, j] - hessian1[i, j]**2 for i, j in pairs)
        source2 = RealMeshField(source2, attrs=mattrs).r2c()
        potential = compute_potential(source2, simattrs)
        for axis1, axis2 in components:
            hessian2[axis1, axis2] = hessian2[axis2, axis1] = get_hessian(potential, axis1, axis2)
        del potential
        cyclic = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
        # 3a is the determinant of the first Hessian, 3b the mixed invariant of the two. The factor 1/2 is that of monofonIC and DISCO-DJ,
        # whose growth factors are used
        source3a = sum(hessian1[0, i] * (hessian1[1, j] * hessian1[2, k] - hessian1[1, k] * hessian1[2, j]) for i, j, k in cyclic)
        source3b = sum(0.5 * (hessian1[i, i] * hessian2[j, j] + hessian2[i, i] * hessian1[j, j]) - hessian1[i, j] * hessian2[i, j] for i, j in pairs)
        # 3c is transverse: its displacement is the curl of the vector potential nabla^-2 T, with T the antisymmetric part of the product of the two Hessians
        vector = [sum(hessian1[j, axis] * hessian2[axis, k] - hessian1[k, axis] * hessian2[axis, j] for axis in range(3)) for i, j, k in cyclic]
        del hessian1, hessian2
        # The third order enters with the opposite sign to the second order, as the recursion alternates
        sources += [(2, -1., source2), ('3a', 1., RealMeshField(source3a, attrs=mattrs).r2c()), ('3b', 1., RealMeshField(source3b, attrs=mattrs).r2c())]
        del source2, source3a, source3b
        invlaplace = kernels.invlaplace(mattrs, order=simattrs.laplace_order)
        vector = [RealMeshField(value, attrs=mattrs).r2c().apply(invlaplace) for value in vector]
        gradients = [kernels.gradient(mattrs, axis, order=simattrs.gradient_order) for axis in range(3)]
        curl = [(vector[j].apply(gradients[k]) - vector[k].apply(gradients[j])).c2r() for i, j, k in cyclic]
        del vector

    # Sources of the displacement and of the velocity. The growth factors are computed in double precision, and would promote the meshes
    redshift = 1. / jnp.asarray(a) - 1.  # infinite at a = 0
    displacement = None if at_rest else jnp.asarray(background.growth_factor(redshift), dtype=mattrs.rdtype) * delta
    velocity = delta if with_velocity else None
    for label, sign, source in sources:
        displacement = displacement + jnp.asarray(sign * background.growth_factor(redshift, order=label), dtype=mattrs.rdtype) * source
        if with_velocity:
            velocity = velocity + jnp.asarray(sign * background.dgrowth_dgrowth(redshift, order=label), dtype=mattrs.rdtype) * source
    del delta, sources

    if positions is None:  # created after the sources: it is the largest array around
        positions = generate_grid_positions(mattrs)
    # Not jitted here: on one device a jit saves one particle array (in-place updates), but sharded it costs more
    # (7.57 against 7.01 GB a device at 512^3 over four GPUs), and sharded is where memory binds

    def iter_displacements(source, growth_function):
        # The components -grad nabla^-2 S at the Lagrangian positions, one at a time, plus those of the transverse displacement
        for axis, value in enumerate(iter_forces(source, positions, simattrs)):
            if curl is not None:
                transverse = utils.read(curl[axis], positions, resampler=simattrs.resampler, halo_add=simattrs.halo_add)
                value = value - jnp.asarray(growth_function(redshift, order='3c'), dtype=mattrs.rdtype) * transverse
            yield value

    displacements = [] if at_rest else list(iter_displacements(displacement, background.growth_factor))
    del displacement
    velocities = None
    if with_velocity:
        velocities = jnp.zeros_like(positions)
        for axis, value in enumerate(iter_displacements(velocity, background.dgrowth_dgrowth)):
            velocities = velocities.at[..., axis].set(value)
    for axis, value in enumerate(displacements):  # the positions are not read any more, and can be updated in place
        positions = positions.at[..., axis].add(value)
    return positions, velocities
