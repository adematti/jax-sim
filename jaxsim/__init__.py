r"""
jaxsim: JAX-powered particle-mesh cosmological simulations, built on jaxpower.

:class:`SimAttrs` gathers the settings of the numerical scheme --- painting, the potential solve,
the force reading --- as :class:`jaxpower.MeshAttrs` gathers those of the mesh. Every solver takes
one, so that a setting is named once, a misspelled one is an error rather than a silently ignored
keyword, and the scheme of a run is a single object to hold on to, print, or clone with a change.
"""

from dataclasses import dataclass, fields
from typing import Callable

from jaxpower import MeshAttrs


class _Attrs(object):
    """Frozen settings, built from an instance, a dict, or nothing, and updated by keyword."""

    def __init__(self, attrs=None, **kwargs):
        if isinstance(attrs, self.__class__):
            attrs = {field.name: getattr(attrs, field.name) for field in fields(self)}
        elif attrs is None:
            attrs = {}
        elif not isinstance(attrs, dict):
            raise ValueError('{} takes an instance, a dict, or nothing, not {}'.format(self.__class__.__name__, attrs))
        names = [field.name for field in fields(self)]
        values = dict(attrs, **kwargs)
        unknown = [name for name in values if name not in names]
        if unknown:
            raise ValueError('unknown setting(s) {}, choose from {}'.format(unknown, names))
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def clone(self, **kwargs):
        """Return a copy of these settings, with the input ones updated."""
        return self.__class__(self, **kwargs)

    # settings are the key of the caches that keep the solvers from recompiling, so they must hash
    # and compare --- which the mesh attributes they carry do not, holding arrays as they do
    def __hash__(self):
        return hash(repr(self))

    def __eq__(self, other):
        return isinstance(other, self.__class__) and repr(self) == repr(other)


@dataclass(frozen=True, init=False, eq=False)
class PyramidAttrs(_Attrs):
    """
    Settings of the multi-scale force solve, see :mod:`~jaxsim.pyramid`.

    Parameters
    ----------
    levels : int, default=0
        Number of halvings of the resolution for the long range solve, 0 for a single global solve
        (2, i.e. a four times coarser mesh, is FlowPM's default).
    halo : int, default=16
        Halo in cells of the local short range solve.
    order : int, default=6
        B-spline order of the reduction between levels.
    antialias : int, default=2
        Anti-aliasing order of that reduction.
    local : bool, default=None
        Whether to solve the short range on each device separately. Defaults to ``True``
        when the mesh is sharded, which is the point of the scheme.
    rsplit : float, default=1.25
        For :mod:`~jaxsim.distributed`, which splits the force with a Gaussian, as :class:`PPAttrs`, and uses ``levels``, ``rsplit``
        and ``rcut`` only: scale of the split, in cells of the coarse mesh.
    rcut : float, default=4.5
        For :mod:`~jaxsim.distributed`, reach of the short-range force, in units of ``rsplit``.
    """
    levels: int = 0
    halo: int = 16
    order: int = 6
    antialias: int = 2
    local: bool | None = None
    rsplit: float = 1.25
    rcut: float = 4.5

    def __init__(self, attrs=None, **kwargs):
        # a bare number is the number of levels, which is all most callers have to say
        if isinstance(attrs, (int, bool)):
            attrs = {'levels': int(attrs)}
        super().__init__(attrs, **kwargs)

    def __bool__(self):
        """Whether the pyramid is used at all."""
        return self.levels > 0


@dataclass(frozen=True, init=False, eq=False)
class PPAttrs(_Attrs):
    r"""
    Settings of the short-range particle-particle force, see :mod:`~jaxsim.pp`. Lengths are in
    units of the cell of the force mesh --- one mean interparticle spacing when the force mesh is
    the particle grid.

    Parameters
    ----------
    rsplit : float, default=0.75
        Scale :math:`r_{s}` of the force split. The mesh solves the potential filtered by
        :math:`e^{-k^{2} r_{s}^{2}}`, and the particles sum the rest. Gadget's TreePM default is 1.25,
        which gives the same clustering at about twice the cost.
    rcut : float, default=4.5
        Range of the particle-particle force, in units of ``rsplit``.
    softening : float, default=0.04
        Plummer-equivalent softening length :math:`\epsilon`, the force being Newtonian beyond
        :math:`2.8 \epsilon`. The default is 1/25 of the cell.
    a_start : float, default=0.2
        Scale factor from which the short-range force is turned on. Steps starting earlier are
        plain particle-mesh steps, on the unfiltered potential. Starting the pair force at a = 0
        loses power on intermediate scales (6-8% at k = 0.3 h/Mpc against AbacusSummit).
    capacity : float, default=1.3
        For :mod:`~jaxsim.distributed`, size of the buffers of particles received from the neighbouring devices, relative to their
        number in a uniform distribution.
    """
    rsplit: float = 0.75
    rcut: float = 4.5
    softening: float = 0.04
    a_start: float = 0.2
    capacity: float = 1.3


@dataclass(frozen=True, init=False, eq=False)
class SimAttrs(_Attrs):
    r"""
    Settings of the numerical scheme, shared by the LPT and particle-mesh solvers.

    Parameters
    ----------
    mattrs : MeshAttrs, default=None
        Mesh the particles are painted to --- for :func:`~jaxsim.nbody.nbody`, the one the forces
        are solved on, which may be coarser or finer than the grid the particles came from.
        Required only when what is passed around is positions rather than a mesh, which already
        carries its own.
    resampler : str, callable, default='cic'
        Resampler, used both to paint the particles and to read the forces back,
        one of ['ngp', 'cic', 'tsc', 'pcs'].
    compensate : bool, default=False
        Whether to deconvolve the painting *and* reading windows, see :func:`~jaxsim.utils.paint`.

        This and ``resampler`` are what the accuracy of a particle mesh force rests on, hence the
        defaults :func:`~jaxsim.nbody.nbody` fills in for itself, 'tsc' and ``True``: without
        compensation the force is damped and the large-scale power drops by several percent, while
        with 'cic' deconvolution amplifies aliasing instead. 'tsc' or 'pcs' with ``compensate``
        preserve the linear power to better than a percent, whatever the number of steps.
        Turn it off when ``mattrs`` is finer than the grid the particles came from: the painted
        density is then shot noise dominated, which deconvolution amplifies into spurious forces
        (288^3 particles on a 576^3 force mesh give sigma(delta) = 6.8 instead of 1.1).
    interlacing : int, default=1
        Number of interlaced grids the particles are painted to, 1 meaning none.
    halo_add : int, default=0
        Extra halo cells when painting a sharded mesh, on top of the resampler's own:
        it must cover the distance particles have moved out of the slab they are stored in.
    gradient_order : int, default=None
        Order of the finite-difference gradient (and Hessian) kernels, ``None`` for the spectral ones.
    laplace_order : int, default=None
        Order of the finite-difference Laplace kernel, ``None`` for the spectral one.
    smoothing : float, default=0.
        Gaussian smoothing radius applied to the potential.
    pyramid : PyramidAttrs, int, dict, default=None
        Multi-scale force solve, see :class:`PyramidAttrs`. A bare number is its number of levels.
    pp : PPAttrs, bool, dict, default=None
        Short-range particle-particle force of :func:`~jaxsim.nbody.nbody`, see :class:`PPAttrs`:
        ``None`` (or ``False``) for a pure particle-mesh run, ``True`` for the default P3M settings.
    backend : str, default='jax'
        Painting and reading of the particle-mesh force of :func:`~jaxsim.nbody.nbody`. With 'jax' they are
        jaxpower's ``paint`` and ``read``, which run jaxpower's CUDA kernels on the GPU (when its extension is built;
        differentiable once, in reverse mode) and JAX otherwise. With 'cuda' they are the same kernels driven by
        :mod:`~jaxsim.resample`, on particles kept sorted by cell, the force read and kicked into the velocities in
        place: the same force, forward only, on one device, without interlacing or smoothing.
    low_memory : bool, default=False
        With ``backend='cuda'``, and in :mod:`~jaxsim.distributed`, solve the force one component at a time, which takes less memory and more time.
    """
    mattrs: MeshAttrs = None
    resampler: str | Callable = 'cic'
    compensate: bool = False
    interlacing: int = 1
    halo_add: int = 0
    gradient_order: int | None = None
    laplace_order: int | None = None
    smoothing: float = 0.
    pyramid: PyramidAttrs = PyramidAttrs()
    pp: PPAttrs | None = None
    backend: str = 'jax'
    low_memory: bool = False

    def __init__(self, attrs=None, **kwargs):
        super().__init__(attrs, **kwargs)
        object.__setattr__(self, 'pyramid', PyramidAttrs(self.pyramid))
        # None or False for no pair force, True for the default settings
        pp = None if self.pp is None or self.pp is False else PPAttrs() if self.pp is True else PPAttrs(self.pp)
        object.__setattr__(self, 'pp', pp)


# The CUDA kernel of the pair force, registered with XLA once for all. A build without a CUDA compiler has no extension,
# and then the pair force is unavailable. Painting and reading run jaxpower's CUDA kernels, registered by jaxpower.
try:
    from . import _cuda
except ImportError:
    _cuda = None
else:
    import jax
    for name, capsule in _cuda.registrations().items():
        jax.ffi.register_ffi_target(name, capsule, platform='CUDA')
    del jax, name, capsule

from .background import Background
from .lpt import lpt, compute_forces, compute_potential
from .nbody import nbody, make_step, alpha_bullfrog, alpha_fastpm
from .utils import generate_grid_positions, ravel_grid, unravel_grid, rsd_positions, velocity_to_peculiar, paint, read
from .pyramid import reduce_mesh, expand_mesh, iter_pyramid_forces
from .ic import generate_gaussian_mesh
from .lensing import compute_convergence
from . import kernels, pp

__version__ = '0.0.1'
