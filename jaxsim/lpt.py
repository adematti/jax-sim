r"""
Lagrangian perturbation theory: first (Zel'dovich) and second order displacements.

Particles start on a regular grid of Lagrangian positions :math:`q` and are displaced to

.. math:: x = q + D_{1}(a) \Psi^{(1)}(q) + D_{2}(a) \Psi^{(2)}(q),

with :math:`\nabla \cdot \Psi^{(1)} = -\delta_\mathrm{lin}`, :math:`\nabla \cdot \Psi^{(2)} = \delta^{(2)}`,
:math:`\delta^{(2)} = \sum_{i < j} \left( \phi_{,ii} \phi_{,jj} - \phi_{,ij}^{2} \right)`,
:math:`\nabla^{2} \phi = \delta_\mathrm{lin}`, and :math:`D_{2} \simeq -3/7 D_{1}^{2}`
(see e.g. Eq. 3.5 and 3.7 of `Rampf, List & Hahn 2024 <https://arxiv.org/abs/2409.19049>`_,
or Eq. 2 and 3 of `Jenkins 2010 <https://arxiv.org/abs/0910.0258>`_).

Velocities are the derivative of the position with respect to the growth factor,
:math:`v = dx / dD_{1}`, which is the natural time variable of the solvers in :mod:`~jaxsim.nbody`.
"""

from functools import lru_cache, partial
from typing import Callable

import numpy as np
import jax
from jax import numpy as jnp

from jaxpower import RealMeshField, ComplexMeshField

from . import kernels
from . import utils
from . import SimAttrs
from .utils import generate_grid_positions


def _redshift(a):
    """The background follows cosmoprimo and takes a redshift; ``a = 0`` is infinite redshift, where
    the growth factors vanish --- and where a particle mesh run starts."""
    return 1. / jnp.asarray(a) - 1.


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
            from jaxpower.resamplers import get_resampler
            mesh = mesh.apply(get_resampler(simattrs.resampler).compensate)
    elif isinstance(mesh, RealMeshField):
        mesh = mesh.r2c()
    cellsize = mesh.attrs.cellsize
    toret = mesh.apply(kernels.invlaplace(order=simattrs.laplace_order, cellsize=cellsize))
    if simattrs.smoothing:
        toret = toret.apply(kernels.gaussian(radius=simattrs.smoothing, cellsize=cellsize))
    return toret


def iter_forces(mesh, positions=None, simattrs=None, **kwargs):
    r"""
    Yield the components of :math:`-\nabla \nabla^{-2} \delta`, read at input positions, one at a time.

    Consuming them one by one, rather than through :func:`compute_forces`, avoids holding
    all components at once --- which matters for large particle numbers.
    See :func:`compute_forces` for parameters.
    """
    simattrs = SimAttrs(simattrs, **kwargs)
    if simattrs.pyramid:  # long range on a coarser mesh, short range here, see :mod:`~jaxsim.pyramid`
        from .pyramid import iter_pyramid_forces
        yield from iter_pyramid_forces(mesh, positions, simattrs)
        return
    if positions is None:  # the mesh is then the positions themselves
        assert not isinstance(mesh, (RealMeshField, ComplexMeshField)), 'provide positions where to read the force'
        positions = mesh
    potential = compute_potential(mesh, simattrs)
    cellsize = potential.attrs.cellsize
    for axis in range(len(potential.attrs.meshsize)):
        force = -potential.apply(kernels.gradient(axis, order=simattrs.gradient_order, cellsize=cellsize)).c2r()
        yield utils.read(force, positions, resampler=simattrs.resampler, halo_add=simattrs.halo_add)


def compute_forces(mesh, positions=None, simattrs=None, **kwargs):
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

    Returns
    -------
    forces : jax.Array
        Array of shape ``(len(positions), ndim)``.
    """
    return jnp.stack(list(iter_forces(mesh, positions, simattrs, **kwargs)), axis=-1)


def _hessian(potential, gradient_order: int | None=None):
    r"""
    Return ``(i, j) -> \phi_{,ij}``, in real space, for axes that may be *traced*.

    The kernels select the axis without indexing their coordinate list, see
    :func:`~jaxsim.kernels._select_axis`, so that a loop over the components can be a
    :func:`jax.lax.scan`: one Hessian is then traced instead of six, and one is alive at a time.
    """
    cellsize = potential.attrs.cellsize

    def fn(i, j):
        return potential.apply(kernels.hessian(i, j, order=gradient_order, cellsize=cellsize)).c2r().value

    return fn


def compute_lpt2_source(mesh, simattrs=None, **kwargs):
    r"""
    Return the second order LPT source term
    :math:`\delta^{(2)} = \sum_{i < j} \left( \phi_{,ii} \phi_{,jj} - \phi_{,ij}^{2} \right)`,
    with :math:`\nabla^{2} \phi = \delta`.

    Parameters
    ----------
    mesh : RealMeshField, ComplexMeshField, jax.Array
        Linear density contrast.
    simattrs : SimAttrs, dict, default=None
        Numerical scheme, see :class:`~jaxsim.SimAttrs`.

    Returns
    -------
    mesh : RealMeshField
    """
    simattrs = SimAttrs(simattrs, **kwargs)
    potential = compute_potential(mesh, simattrs)
    attrs = potential.attrs
    ndim = len(attrs.meshsize)
    # the upper triangle: the independent components of a symmetric tensor
    pairs = np.array([(i, j) for i in range(ndim) for j in range(i, ndim)])
    hessian = _hessian(potential, gradient_order=simattrs.gradient_order)

    def accumulate(carry, ij):
        source, trace = carry
        hess = hessian(ij[0], ij[1])
        diagonal = ij[0] == ij[1]
        # products of diagonal terms, 0 + phi_11 phi_00 + phi_22 (phi_00 + phi_11) + ..., against
        # minus the squared off-diagonal ones
        return (source + jnp.where(diagonal, hess * trace, -hess**2), trace + jnp.where(diagonal, hess, 0.)), None

    # scanned rather than unrolled: one Hessian is traced, not six, and only one is ever alive.
    # the carry is built through jaxpower, so that it is sharded the way the Hessians are
    zero = attrs.create(kind='real', fill=0.).value
    source = jax.lax.scan(accumulate, (zero, zero), xs=pairs)[0][0]
    return RealMeshField(source, attrs=attrs)


def compute_lpt3_sources(mesh, simattrs=None, **kwargs):
    r"""
    Return the three third order LPT sources.

    With :math:`\nabla^{2} \phi = \delta` and :math:`\nabla^{2} \phi^{(2)} = \delta^{(2)}` the second order
    potential of :func:`compute_lpt2_source`, they are the two longitudinal invariants

    .. math::

        \delta^{(3a)} &= \det \phi_{,ij}, \\
        \delta^{(3b)} &= \sum_{i < j} \left[ \frac{1}{2} \left( \phi_{,ii} \phi^{(2)}_{,jj} + \phi^{(2)}_{,ii} \phi_{,jj} \right)
                          - \phi_{,ij} \phi^{(2)}_{,ij} \right],

    and the transverse (curl) source, the antisymmetric part of the product of the two Hessians,

    .. math:: T_{i} = \epsilon_{ijk} \phi_{,jl} \phi^{(2)}_{,lk},

    whose displacement :math:`\Psi^{(3c)} = \nabla^{-2} T` is divergence free --- which
    ``tests/test_lpt3.py`` checks, since it is the sharpest test of the algebra.

    Returns
    -------
    source3a, source3b : RealMeshField
    source3c : list of RealMeshField
        The three components of the transverse source :math:`T`.
    """
    simattrs = SimAttrs(simattrs, **kwargs)

    potential = compute_potential(mesh, simattrs)
    attrs = potential.attrs
    ndim = len(attrs.meshsize)
    pairs = np.array([(i, j) for i in range(ndim) for j in range(i, ndim)])
    # where each (i, j) sits in `pairs`, both orders pointing at the same component
    index = {(i, j): n for n, (i, j) in enumerate(map(tuple, pairs))}
    index.update({(j, i): n for (i, j), n in list(index.items())})

    def components(potential):
        """
        The six independent components of a Hessian.

        Unrolled, where :func:`compute_lpt2_source` scans: a scan *stacks* what its body returns, so
        the six would be built, then sliced back out --- twice the six meshes a Hessian costs, which
        at :math:`864^{3}` is where the memory goes.
        """
        hessian = _hessian(potential, gradient_order=simattrs.gradient_order)
        return [hessian(i, j) for i, j in pairs]

    comp1 = components(potential)
    del potential
    hess1 = lambda i, j: comp1[index[i, j]]

    # second order source and potential, from the first order Hessian we already hold
    source2, trace = 0., 0.
    for i in range(ndim):
        source2 = source2 + hess1(i, i) * trace
        trace = trace + hess1(i, i)
        for j in range(i + 1, ndim):
            source2 = source2 - hess1(i, j)**2
    del trace
    potential2 = compute_potential(RealMeshField(source2, attrs=attrs), simattrs)
    del source2
    comp2 = components(potential2)
    del potential2
    hess2 = lambda i, j: comp2[index[i, j]]

    # 3a: the determinant of the first order Hessian
    source3a = 0.
    for i in range(ndim):
        j, k = (i + 1) % ndim, (i + 2) % ndim
        source3a = source3a + hess1(0, i) * (hess1(1, j) * hess1(2, k) - hess1(1, k) * hess1(2, j))

    # 3b: the mixed invariant of the two Hessians
    source3b = 0.
    for i in range(ndim):
        for j in range(i + 1, ndim):
            # the halves are those of monofonIC and DISCO-DJ, whose growth factors we use
            source3b = source3b + 0.5 * (hess1(i, i) * hess2(j, j) + hess2(i, i) * hess1(j, j)) - hess1(i, j) * hess2(i, j)

    # 3c: the antisymmetric part of the product of the two Hessians
    source3c = []
    for i in range(ndim):
        j, k = (i + 1) % ndim, (i + 2) % ndim
        term = 0.
        for l in range(ndim):
            term = term + hess1(j, l) * hess2(l, k) - hess1(k, l) * hess2(l, j)
        source3c.append(RealMeshField(term, attrs=attrs))
    return RealMeshField(source3a, attrs=attrs), RealMeshField(source3b, attrs=attrs), source3c


def compute_lpt_displacements(mesh, positions, order: int=2, simattrs=None, **kwargs):
    r"""
    Return the first and second order LPT displacements :math:`\Psi^{(1)}, \Psi^{(2)}`, read at input positions.

    Parameters
    ----------
    mesh : RealMeshField, ComplexMeshField
        Linear density contrast, linearly extrapolated to :math:`a = 1`.
    positions : jax.Array
        Lagrangian positions.
    order : int, default=2
        LPT order, 1 or 2. If 1, the returned second order displacement is ``None``.
    simattrs : SimAttrs, dict, default=None
        Numerical scheme, see :class:`~jaxsim.SimAttrs`.

    Returns
    -------
    psi1, psi2 : jax.Array
        Arrays of shape ``(len(positions), ndim)``.
    """
    assert order in (1, 2, 3), 'LPT orders 1, 2 and 3 are implemented, got {}'.format(order)
    simattrs = SimAttrs(simattrs, **kwargs)
    # transform the input mesh once for all
    if isinstance(mesh, RealMeshField): mesh = mesh.r2c()
    psi1 = compute_forces(mesh, positions, simattrs)
    psi2 = None
    if order >= 2:
        # nabla . forces = -delta, while nabla . psi2 = +delta2, hence the minus sign
        psi2 = -compute_forces(compute_lpt2_source(mesh, simattrs), positions, simattrs)
    return psi1, psi2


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
        LPT order, 1 (Zel'dovich) or 2.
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
    simattrs = SimAttrs(simattrs, **kwargs)
    attrs = mesh.attrs
    sources = compute_lpt_sources(mesh, background=background, a=a, order=order, with_velocity=with_velocity, simattrs=simattrs)
    donate = positions is None
    if donate:  # created after the sources: it is the largest array around
        positions = generate_grid_positions(attrs)
    return _jitted_displace(with_velocity=with_velocity, donate=donate, simattrs=simattrs)(sources, positions)


@lru_cache(maxsize=32)
def _jitted_displace(with_velocity: bool=True, donate: bool=False, simattrs=None):
    """
    Return the jitted :func:`_displace`, cached on its (static) options.

    Jitted for the memory: the displacement updates one component of the particle array at a time,
    and under a jit XLA reuses the input buffer instead of allocating a copy per component. With
    ``donate``, the caller's positions are donated too, and must not be used afterwards.
    """
    fun = partial(_displace, with_velocity=with_velocity, simattrs=simattrs)
    return jax.jit(fun, donate_argnums=(1,) if donate else ())


def _displace(sources, positions, with_velocity: bool=True, simattrs=None):
    """
    Displace input positions by the forces of input sources, one component at a time.

    Forces are read at the *input* positions, so the displacement is only applied once all
    components have been read. A ``None`` displacement source leaves positions untouched
    (which is the case of initial conditions at :math:`D_{1} = 0`).

    Returns the displaced positions and, if ``with_velocity``, the velocities.
    """
    displacement_source, velocity_source = sources[:2]
    # third order carries a transverse displacement, which is a vector field rather than the gradient
    # of a potential: it is read component by component and added to what the sources give
    transverse = sources[2] if len(sources) > 2 else (None, None)
    iters = []
    if displacement_source is not None:
        iters.append(iter_forces(displacement_source, positions, simattrs))
    if with_velocity and velocity_source is not None:
        iters.append(iter_forces(velocity_source, positions, simattrs))
    ndim = positions.shape[-1]
    displacements, velocities = [], None
    read = lambda mesh: utils.read(mesh, positions, resampler=simattrs.resampler, halo_add=simattrs.halo_add)
    for axis in range(ndim):
        if displacement_source is not None:
            value = next(iters[0])
            if transverse[0] is not None:
                value = value + read(transverse[0][axis])
            displacements.append(value)
        if len(iters) == 2 or displacement_source is None and iters:
            if velocities is None:
                velocities = jnp.zeros_like(positions)
            value = next(iters[-1])
            if transverse[1] is not None:
                value = value + read(transverse[1][axis])
            velocities = velocities.at[..., axis].set(value)
    for axis, displacement in enumerate(displacements):
        # the reads are done: positions can be updated in place
        positions = positions.at[..., axis].add(displacement)
    return positions, velocities


def _vanishes(value):
    """Whether a growth factor is exactly zero, hence whether what it multiplies need not be computed.

    A traced scale factor decides nothing, and the answer is then ``False``: better to compute.
    """
    try:
        return bool(np.all(np.asarray(value) == 0.))
    except Exception:
        return False


def compute_lpt_sources(mesh, background=None, a: float=1., order: int=2, with_velocity: bool=True, simattrs=None, **kwargs):
    r"""
    Return the LPT displacement and velocity sources.

    All displacements read :math:`\Psi = -\nabla \nabla^{-2} S`; for LPT the source is
    :math:`S = D_{1} \delta_\mathrm{L} - D_{2} \delta^{(2)}`, and the velocity
    :math:`v = dx / dD_{1}` derives from :math:`dS / dD_{1}`.

    Parameters
    ----------
    mesh : RealMeshField, ComplexMeshField
        Linear density contrast, linearly extrapolated to :math:`a = 1`.
    background : Background
        Background cosmology.
    a : float, default=1.
        Scale factor.
    order : int, default=2
        LPT order, 1 (Zel'dovich) or 2.
    **kwargs : dict
        Optional arguments for :func:`compute_lpt2_source`.

    Returns
    -------
    displacement, velocity : ComplexMeshField
    """
    assert order in (1, 2, 3), 'LPT orders 1, 2 and 3 are implemented, got {}'.format(order)
    simattrs = SimAttrs(simattrs, **kwargs)
    delta = mesh.r2c() if isinstance(mesh, RealMeshField) else mesh
    # growth factors are computed in double precision: cast them, else the mesh would be promoted
    rdtype = delta.attrs.rdtype
    z = _redshift(a)
    growth1 = background.growth_factor(z)
    # at D1 = 0 the displacement vanishes identically: return no source at all rather than a mesh of
    # zeros, which the caller would only read and discard. The velocity is delta itself, not a copy.
    displacement = None if _vanishes(growth1) else jnp.asarray(growth1, dtype=rdtype) * delta
    velocity = delta if with_velocity else None
    transverse = None
    if order >= 3:
        # the two longitudinal invariants join the scalar source; the transverse one is a vector and
        # cannot, so it is carried alongside and added to the displacement directly
        source3a, source3b, source3c = compute_lpt3_sources(delta, simattrs)
        growth3 = [background.growth_factor(z, order='3' + kind) for kind in 'abc']
        dgrowth3 = [background.dgrowth_dgrowth(z, order='3' + kind) for kind in 'abc']
        # the third order block enters with the opposite sign to the second order one, as the
        # recursion alternates; measured against a converged particle mesh, see tests/fit_lpt3.py
        for isource, source in enumerate([source3a, source3b]):
            source = source.r2c()
            displacement = (displacement if displacement is not None else 0.) + jnp.asarray(growth3[isource], dtype=rdtype) * source
            if with_velocity:
                velocity = velocity + jnp.asarray(dgrowth3[isource], dtype=rdtype) * source
        cellsize = delta.attrs.cellsize
        laplace = kernels.invlaplace(order=simattrs.laplace_order, cellsize=cellsize)
        # the transverse displacement is the curl of the vector potential A = inverse-laplacian T,
        # as in monofonIC and DISCO-DJ --- not A itself, which is not even transverse
        vector = [source.r2c().apply(laplace) for source in source3c]
        gradient = lambda mesh, axis: mesh.apply(kernels.gradient(axis, order=simattrs.gradient_order, cellsize=cellsize))
        ndim = len(vector)
        curl = []
        for i in range(ndim):
            j, k = (i + 1) % ndim, (i + 2) % ndim
            curl.append((gradient(vector[j], k) - gradient(vector[k], j)).c2r())
        del vector
        transverse = ([-jnp.asarray(growth3[2], dtype=rdtype) * mesh for mesh in curl],
                      [-jnp.asarray(dgrowth3[2], dtype=rdtype) * mesh for mesh in curl] if with_velocity else None)
        del source3a, source3b, source3c, curl
    if order >= 2:
        growth2, dgrowth2 = background.growth_factor(z, order=2), background.dgrowth_dgrowth(z, order=2)
        # at D1 = 0 both vanish (D2 goes as D1^2), so the second order source would be multiplied by
        # zero --- and it is by far the most expensive piece of the setup, six Hessian components at
        # once. This is the default of :func:`~jaxsim.nbody.nbody`, whose solvers start at D1 = 0.
        if not (_vanishes(growth2) and (not with_velocity or _vanishes(dgrowth2))):
            source2 = compute_lpt2_source(delta, simattrs).r2c()
            term = jnp.asarray(growth2, dtype=rdtype) * source2
            displacement = -term if displacement is None else displacement - term
            if with_velocity:
                velocity = velocity - jnp.asarray(dgrowth2, dtype=rdtype) * source2
    return (displacement, velocity) if transverse is None else (displacement, velocity, transverse)


def compute_sc_delta(delta, derivative: bool=False, regularize=True):
    r"""
    Return the spherical collapse source :math:`\delta_\mathrm{SC} = -\nabla \cdot \Psi_\mathrm{SC}`,
    or its derivative with respect to the linear density :math:`\delta_\mathrm{L}`.

    The divergence of the spherical collapse displacement is
    :math:`\nabla \cdot \Psi_\mathrm{SC} = 3 \left( \sqrt{1 - \frac{2}{3} \delta_\mathrm{L}} - 1 \right)`
    (`Bernardeau 1994 <https://arxiv.org/abs/astro-ph/9311066>`_, `Mohayaee et al. 2006
    <https://arxiv.org/abs/astro-ph/0501217>`_), which is :math:`-\delta_\mathrm{L}` at linear order.
    It saturates at collapse, :math:`\delta_\mathrm{L} = 3/2`, beyond which the source is held at 3.

    Parameters
    ----------
    delta : RealMeshField
        Linear density contrast :math:`\delta_\mathrm{L}`, at the requested time.
    derivative : bool, default=False
        If ``True``, return the derivative with respect to :math:`\delta_\mathrm{L}`,
        :math:`(1 - \frac{2}{3} \delta_\mathrm{L})^{-1/2}`.
    regularize : bool, float, default=True
        MUSCLE-like regularization: cells whose *smoothed* linear density is above the collapse
        threshold are held at the collapsed value, which avoids isolated spurious cells.
        Provide the smoothing radius, or ``True`` for twice the cell size.

    Returns
    -------
    mesh : RealMeshField
    """
    arg = 1. - 2. / 3. * delta.value
    collapsed = arg <= 0.
    root = jnp.sqrt(jnp.where(collapsed, 1., arg))
    if regularize:  # cells that have collapsed once smoothed are collapsed as well
        radius = 2. * delta.attrs.cellsize.min() if regularize is True else regularize
        smoothed = delta.r2c().apply(kernels.gaussian(radius=radius, cellsize=delta.attrs.cellsize)).c2r()
        collapsed = collapsed | (1. - 2. / 3. * smoothed.value <= 0.)
    if derivative:
        return delta.clone(value=jnp.where(collapsed, 0., 1. / root))
    return delta.clone(value=jnp.where(collapsed, 3., 3. * (1. - root)))


def compute_alpt_sources(mesh, background=None, a: float=1., order: int=2, smoothing: float=4., regularize=True, with_velocity: bool=True, simattrs=None, **kwargs):
    r"""
    Return the ALPT displacement and velocity sources.

    The ALPT displacement is the large-scale 2LPT displacement stitched to the small-scale
    spherical collapse one, `Kitaura & He\ss{} 2013 <https://arxiv.org/abs/1212.3514>`_,

    .. math:: \Psi_\mathrm{ALPT} = K_\mathrm{G} \ast \Psi_\mathrm{2LPT} + (1 - K_\mathrm{G}) \ast \Psi_\mathrm{SC},

    with :math:`K_\mathrm{G}` a Gaussian filter of radius ``smoothing``. All displacements being
    :math:`\Psi = -\nabla \nabla^{-2} S` for some source :math:`S`, and the filter diagonal in Fourier
    space, the stitching is applied to the sources, see :func:`compute_lpt_sources` and :func:`compute_sc_delta`.

    Parameters
    ----------
    mesh : RealMeshField, ComplexMeshField
        Linear density contrast, linearly extrapolated to :math:`a = 1`.
    background : Background
        Background cosmology.
    a : float, default=1.
        Scale factor.
    order : int, default=2
        LPT order of the large-scale displacement, 1 (Zel'dovich) or 2.
    smoothing : float, default=4.
        Gaussian smoothing radius in :math:`\mathrm{Mpc}/h`, above which 2LPT is used,
        and below which spherical collapse is.
    regularize : bool, float, default=True
        Regularization of the spherical collapse source, see :func:`compute_sc_delta`.
    **kwargs : dict
        Optional arguments for :func:`compute_lpt2_source`.

    Returns
    -------
    displacement, velocity : ComplexMeshField
        Sources of the displacement and of its derivative with respect to :math:`D_{1}`.
    """
    simattrs = SimAttrs(simattrs, **kwargs)
    delta = mesh.r2c() if isinstance(mesh, RealMeshField) else mesh
    lpt_sources = compute_lpt_sources(delta, background=background, a=a, order=order, with_velocity=with_velocity, simattrs=simattrs)

    D1 = jnp.asarray(background.growth_factor(_redshift(a)), dtype=delta.attrs.rdtype)
    delta = delta.c2r()  # linear density at a = 1, in real space
    sc_displacement = compute_sc_delta(D1 * delta, regularize=regularize).r2c()
    sc_velocity = None
    if with_velocity:
        # d delta_SC / d D1 = (d delta_SC / d delta_L) delta_L(a = 1)
        sc_velocity = (compute_sc_delta(D1 * delta, derivative=True, regularize=regularize) * delta).r2c()

    kernel = kernels.gaussian(radius=smoothing, cellsize=delta.attrs.cellsize)
    stitch = lambda large, small: None if large is None else large.apply(kernel) + small - small.apply(kernel)
    return tuple(stitch(large, small) for large, small in zip(lpt_sources, [sc_displacement, sc_velocity]))


def alpt(mesh, positions=None, background=None, a: float=1., order: int=2, smoothing: float=4., regularize=True, with_velocity: bool=True, simattrs=None, **kwargs):
    r"""
    Displace particles from their Lagrangian positions with augmented LPT.

    Parameters
    ----------
    mesh : RealMeshField, ComplexMeshField
        Linear density contrast, linearly extrapolated to :math:`a = 1`.
    positions : jax.Array, default=None
        Lagrangian positions. Defaults to the regular grid of the mesh.
    background : Background
        Background cosmology.
    a : float, default=1.
        Scale factor at which to evaluate the displacement.
    order : int, default=2
        LPT order of the large-scale displacement, 1 (Zel'dovich) or 2.
    smoothing : float, default=4.
        Gaussian smoothing radius in :math:`\mathrm{Mpc}/h`, see :func:`compute_alpt_sources`.
    regularize : bool, float, default=True
        Regularization of the spherical collapse source, see :func:`compute_sc_delta`.
    with_velocity : bool, default=True
        Whether to compute velocities. Skipping them saves three FFTs and one particle-sized array.
    **kwargs : dict
        Optional arguments for :func:`compute_forces`.

    Returns
    -------
    positions, velocities : jax.Array
        Displaced positions, and velocities :math:`v = dx / dD_{1}` (``None`` if not requested).
    """
    attrs = mesh.attrs
    sources = compute_alpt_sources(mesh, background=background, a=a, order=order, smoothing=smoothing,
                                   regularize=regularize, with_velocity=with_velocity, simattrs=simattrs)
    donate = positions is None
    if donate:  # created after the sources: it is the largest array around
        positions = generate_grid_positions(attrs)
    return _jitted_displace(with_velocity=with_velocity, donate=donate, simattrs=simattrs)(sources, positions)
