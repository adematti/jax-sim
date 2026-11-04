r"""
Stage 0: the dark matter fields that condition the tracer models.

A 20-step BullFrog particle-mesh run from the AbacusSummit initial conditions (576^3 particles in 2 Gpc/h) is painted
with NGP to its 576^3 grid, giving particle counts and velocity sums. Everything else is derived from these two grids,
on three nested grids:

- the fine 576^3 grid, of spacing :math:`\Delta = L / 576`, whose nodes sit at :math:`-L/2 + j \Delta`;
- the sub-cell 288^3 grid, of 2^3 fine cells;
- the coarse 144^3 grid of the cells the galaxies are placed in, of 4^3 fine cells: cell :math:`i` covers
  :math:`[-L/2 - \Delta/2 + i L/144, -L/2 - \Delta/2 + (i + 1) L/144)`.

Fields are stored as grids (:class:`DarkMatterFields`); the per-cell stencils the models take --- the 3^3 neighbouring
cells, the 4^3 fine cells or the 2^3 (or 4^3, padded) sub-cells of a cell --- are gathered from them for the cells of a
batch only (:meth:`DarkMatterFields.cell_fields`).
"""

import math
import itertools

import numpy as np
import jax
from jax import numpy as jnp


boxsize, meshsize, ncells = 2000., 576, 144
default_biasfieldnames = ('d', 'd2', 'dk2', 's2', 'd3', 'dk4', 's2d', 's3')
extended_biasfieldnames = default_biasfieldnames + ('dklat2', 'dklat4', 'dk2tsc', 'dk4tsc', 's2klat2', 'd_edges', 'd_corners')
public_dir = '/dvs_ro/cfs/cdirs/desi/public/cosmosim/AbacusSummit'


def get_background(cosmo: int=0):
    """Growth of cold dark matter and baryons: AbacusSummit treats massive neutrinos as smooth."""
    from cosmoprimo.fiducial import AbacusSummit
    from jaxsim import Background
    return Background(AbacusSummit(cosmo), mass='cb')


def read_initial_conditions(seed: int, cosmo: int=0, kfilter: float=2. / 3.):
    r"""
    AbacusSummit initial density at :math:`576^{3}`, linearly extrapolated to :math:`a = 1`, with modes beyond
    ``kfilter`` times the Nyquist frequency removed along *any* axis (a cube in Fourier space).
    """
    import asdf
    from jaxpower import MeshAttrs, RealMeshField
    fn = '{}/ic/AbacusSummit_base_c{:03d}_ph{:03d}/ic_dens_N{:d}.asdf'.format(public_dir, cosmo, seed, meshsize)
    with asdf.open(fn, lazy_load=True) as af:
        growth = float(af['header']['GrowthTable'][0.0])  # D(z = 0) / D(z = 99)
        delta = np.asarray(af['data']['density'], dtype='f4')
    delta = jnp.asarray(delta) * np.float32(growth)
    kmax = kfilter * np.pi / (boxsize / meshsize)
    k = [2. * np.pi * np.fft.fftfreq(meshsize, d=boxsize / meshsize)] * 2 + [2. * np.pi * np.fft.rfftfreq(meshsize, d=boxsize / meshsize)]
    keep = [jnp.asarray(np.abs(kk) < kmax) for kk in k]
    deltak = jnp.fft.rfftn(delta) * (keep[0][:, None, None] & keep[1][None, :, None] & keep[2][None, None, :])
    delta = jnp.fft.irfftn(deltak, s=delta.shape).astype('f4')
    attrs = MeshAttrs(meshsize=meshsize, boxsize=boxsize, boxcenter=0., dtype='f4')
    return RealMeshField(delta, attrs=attrs)


def run_nbody(z: float, seed: int, cosmo: int=0, nsteps: int=20):
    """
    Return the particle positions and velocities (redshift-space displacements, Mpc/h) of a BullFrog run, in the order
    of their Lagrangian grid. Positions are not wrapped into the box.

    The run is made with ``jax_enable_x64`` on (meshes and particles stay single precision): importing cosmoprimo turns it on,
    and the same run with it turned off again, on one A100 at 576^3, took 590 s instead of 45 s and returned NaN positions.
    """
    from jaxsim import SimAttrs, nbody
    x64 = jax.config.read('jax_enable_x64')
    jax.config.update('jax_enable_x64', True)
    try:
        mesh = read_initial_conditions(seed, cosmo=cosmo)
        background = get_background(cosmo)
        positions, velocities = nbody(mesh, background=background, a=1. / (1. + z), a_init=0., nsteps=nsteps, solver='bullfrog',
                                      simattrs=SimAttrs(resampler='pcs', compensate=True))
        # growth-time velocities dx / dD1 to the redshift-space displacement D1 f1 dx / dD1
        factor = np.float32(background.growth_factor(z) * background.growth_rate(z))
        positions, velocities = jax.block_until_ready((positions, velocities * factor))
    finally:
        jax.config.update('jax_enable_x64', x64)
    return positions, velocities


def paint_counts(positions, velocities):
    """NGP counts and velocity sums of the particles on the fine grid: ``(576,) * 3`` and ``(576,) * 3 + (3,)``."""
    from jaxpower import MeshAttrs
    from jaxsim import paint
    attrs = MeshAttrs(meshsize=meshsize, boxsize=boxsize, boxcenter=0., dtype='f4')
    count = paint(positions, attrs, resampler='ngp').value
    vcount = jnp.stack([paint(positions, attrs, weights=velocities[:, i], resampler='ngp').value for i in range(3)], axis=-1)
    return count, vcount


def _kvec(n, cellsize, real=True):
    k = [2. * np.pi * np.fft.fftfreq(n, d=cellsize)] * 2 + [2. * np.pi * (np.fft.rfftfreq(n, d=cellsize) if real else np.fft.fftfreq(n, d=cellsize))]
    return [jnp.asarray(kk.reshape([-1 if i == j else 1 for j in range(3)]), dtype='f4') for i, kk in enumerate(k)]


def _coarsen(grid, factor):
    n = grid.shape[0] // factor
    shape = (n, factor, n, factor, n, factor) + grid.shape[3:]
    return grid.reshape(shape).sum(axis=(1, 3, 5))


def _tidal(deltak, k, traceless=True):
    """Tidal tensor components ``(i, j)``, ``i <= j``, of the Fourier field ``deltak``."""
    k2 = sum(kk**2 for kk in k)
    k2 = jnp.where(k2 == 0., 1., k2)
    shape = deltak.shape
    toret = {}
    for i, j in itertools.combinations_with_replacement(range(3), 2):
        kernel = k[i] * k[j] / k2 - (1. / 3. if traceless and i == j else 0.)
        toret[i, j] = jnp.fft.irfftn(deltak * kernel, s=(shape[0],) * 3)
    return toret


def _contract2(s):
    return sum((1. if i == j else 2.) * s[i, j]**2 for i, j in s)


def _contract3(s):
    full = lambda i, j: s[min(i, j), max(i, j)]
    return sum(full(i, j) * full(j, k) * full(k, i) for i in range(3) for j in range(3) for k in range(3))


def bias_operators(delta, names=default_biasfieldnames):
    r"""
    Bias operators of the coarse density contrast ``delta`` (``(144,) * 3``), stacked on the last axis in the order of
    ``names``, each with its numerical factor (1/2 for quadratic operators and :math:`k^{2}`, 1/6 for cubic ones, 1/8 for
    :math:`k^{4}`). :math:`k` is in h/Mpc, ``dk2`` is :math:`+k^{2}\delta/2`, the tidal tensor of ``s2``, ``s3``, ``s2d`` is traceless.
    """
    n = delta.shape[0]
    cellsize = boxsize / n

    def mean(x):
        # anotherpipe centres with NumPy's (pairwise, accurate) float32 means; XLA's float32 sums on CPU are not accurate
        return np.float32(np.mean(np.asarray(x, dtype='f8')))

    k = _kvec(n, cellsize)
    deltak = jnp.fft.rfftn(delta)
    k2 = sum(kk**2 for kk in k)
    ifft = lambda fk: jnp.fft.irfftn(fk, s=delta.shape)
    s = _tidal(deltak, k)
    ss = _contract2(s)
    S2 = ss - mean(ss)
    lat2 = sum(2. / cellsize**2 * (1. - jnp.cos(kk * cellsize)) for kk in k)
    f = [np.fft.fftfreq(n), np.fft.fftfreq(n), np.fft.rfftfreq(n)]
    wtsc = 1.
    for i, ff in enumerate(f):
        wtsc = wtsc * jnp.asarray(np.sinc(ff)**3).reshape([-1 if i == j else 1 for j in range(3)])

    def neighbours(norm2):
        offsets = [o for o in itertools.product([-1, 0, 1], repeat=3) if sum(oo**2 for oo in o) == norm2]
        return sum(jnp.roll(delta, o, axis=(0, 1, 2)) for o in offsets) / len(offsets) - delta

    d2 = delta**2
    sixth = np.float32(1. / 6.)  # anotherpipe multiplies by its numerical factors, in single precision
    ops = {'d': lambda: delta,
           'd2': lambda: 0.5 * (d2 - mean(d2)),
           'dk2': lambda: 0.5 * ifft(k2 * deltak),
           's2': lambda: 0.5 * S2,
           'd3': lambda: (lambda x: (x - mean(x)) * sixth)(delta**3 - 3. * mean(d2) * delta),
           'dk4': lambda: ifft(k2**2 * deltak) / 8.,
           's2d': lambda: 0.5 * (S2 * delta - mean(S2 * delta)),
           's3': lambda: (lambda x: (x - mean(x)) * sixth)(_contract3(s)),
           'dklat2': lambda: 0.5 * ifft(lat2 * deltak),
           'dklat4': lambda: ifft(lat2**2 * deltak) / 8.,
           'dk2tsc': lambda: 0.5 * ifft(k2 * wtsc * deltak),
           'dk4tsc': lambda: ifft(k2**2 * wtsc * deltak) / 8.,
           's2klat2': lambda: 0.5 * ifft(lat2 * jnp.fft.rfftn(S2)),
           'd_edges': lambda: neighbours(2),
           'd_corners': lambda: neighbours(3)}
    return jnp.stack([ops[name]().astype('f4') for name in names], axis=-1)


def _fine_derivatives(ldfine):
    r"""
    Gradient :math:`-\partial_{i}\delta`, Hessian :math:`\partial_{i}\partial_{j}\delta` and (not traceless) tidal tensor
    :math:`\partial_{i}\partial_{j}\nabla^{-2}\delta` of the fine contrast, each averaged over the 2^3 fine cells of each sub-cell.
    Returns ``(288,) * 3 + (3,)``, ``(288,) * 3 + (6,)``, ``(288,) * 3 + (6,)`` arrays, components ``[xx, xy, xz, yy, yz, zz]``.
    """
    n = ldfine.shape[0]
    k = _kvec(n, boxsize / n)
    fk = jnp.fft.rfftn(ldfine)
    ifft = lambda kernel: _coarsen(jnp.fft.irfftn(fk * kernel, s=ldfine.shape), 2) / 8.
    k2 = sum(kk**2 for kk in k)
    k2 = jnp.where(k2 == 0., 1., k2)
    pairs = list(itertools.combinations_with_replacement(range(3), 2))
    kid = jnp.stack([ifft(-1j * k[i]) for i in range(3)], axis=-1)
    kikjd = jnp.stack([ifft(-k[i] * k[j]) for i, j in pairs], axis=-1)
    sij = jnp.stack([ifft(k[i] * k[j] / k2) for i, j in pairs], axis=-1)
    return kid, kikjd, sij


class DarkMatterFields(object):
    """
    Grids of the dark matter fields of one box, and the per-cell stencils gathered from them.

    Attributes
    ----------
    ldfine : (576,) * 3
        Fine density contrast, ``count - 1``.
    delta : (144,) * 3
        Coarse density contrast.
    biasfields : (144,) * 3 + (nops,)
        Bias operators of the Stage 2 model (:data:`default_biasfieldnames`).
    biasfields1 : (144,) * 3 + (nops1,)
        Bias operators of the Stage 1 model (:data:`extended_biasfieldnames`).
    massvels : (144,) * 3 + (3,)
        Mean particle velocity of each cell, in cell units.
    subvels : (288,) * 3 + (3,)
        Mean particle velocity of each sub-cell (with a pseudo-count of 1e-3 particle at the cell velocity), in cell units.
    kid, kikjd, sij : (288,) * 3 + (3 or 6,)
        Derivatives of the fine contrast, averaged over sub-cells, see :func:`_fine_derivatives`.
    """

    def __init__(self, count, vcount):
        count = jnp.asarray(count, dtype='f4')
        vcount = jnp.asarray(vcount, dtype='f4')
        cellsize = boxsize / ncells
        # accurate means (XLA's float32 sums on CPU are not; anotherpipe's on GPU are)
        mean = lambda x: np.float32(np.mean(np.asarray(x, dtype='f8')))
        self.ldfine = count / mean(count) - 1.
        coarse = _coarsen(count, meshsize // ncells)
        self.delta = coarse / mean(coarse) - 1.
        self.biasfields = bias_operators(self.delta, default_biasfieldnames)
        self.biasfields1 = bias_operators(self.delta, extended_biasfieldnames)
        coarse_v = _coarsen(vcount, meshsize // ncells)
        self.massvels = coarse_v / (coarse[..., None] + 1e-10) / cellsize
        sub, sub_v = _coarsen(count, 2), _coarsen(vcount, 2)
        cell_v = jnp.repeat(jnp.repeat(jnp.repeat(self.massvels, 2, axis=0), 2, axis=1), 2, axis=2) * cellsize
        self.subvels = (sub_v + 1e-3 * cell_v) / (sub[..., None] + 1e-3) / cellsize
        self.kid, self.kikjd, self.sij = _fine_derivatives(self.ldfine)

    def bias_model(self, coefficients, mean, extended=False):
        """
        Linear prediction of the mean galaxy count of each cell, ``(1 + biasfields @ coefficients) * mean``, per species,
        ``(144,) * 3 + (M,)``; with the operators of Stage 1 if ``extended``.
        """
        biasfields = self.biasfields1 if extended else self.biasfields
        # full float32 precision: on GPUs the default matrix product may round its inputs to TF32 (10-bit mantissa), which
        # the large, nearly cancelling coefficients of the Stage 1 fit (condition number 1e12) turn into percent errors;
        # anotherpipe's matrix-vector product runs in float32
        return (1. + jnp.einsum('...k,km->...m', biasfields, coefficients, precision=jax.lax.Precision.HIGHEST)) * mean

    def grids(self):
        """The grids :func:`cell_stencils` reads, as a dict (a pytree, to be passed to jitted functions)."""
        return {name: getattr(self, name) for name in ('ldfine', 'biasfields', 'biasfields1', 'kid', 'kikjd', 'sij', 'subvels', 'massvels')}

    def cell_fields(self, xyz, dgm=None):
        """Per-cell stencils of the cells of integer coordinates ``xyz``, see :func:`cell_stencils`."""
        return cell_stencils(self.grids(), jnp.asarray(xyz, dtype='i4'), dgm=dgm)


def cell_stencils(grids, xyz, dgm=None):
    r"""
    Per-cell stencils of the cells of integer coordinates ``xyz`` (``(B, 3)``), from the ``grids`` of :meth:`DarkMatterFields.grids`:
    ``finedgm`` ``(B, 4, 4, 4)``, ``kid`` ``(B, 2, 2, 2, 3)``, ``kikjd``, ``sij`` ``(B, 2, 2, 2, 6)``,
    ``massvels`` ``(B, 3, 3, 3, 3)`` (3^3 neighbouring cells), ``finemassvels`` ``(B, 2, 2, 2, 3)``,
    ``finemassvels_pad`` ``(B, 4, 4, 4, 3)`` (the sub-cells of the cell and the adjacent ones),
    ``biasfields`` ``(B, nops)``, ``biasfields1``, and ``dgmfeatures`` ``(B, 3, 3, 3, M)`` from the predicted mean count ``dgm``.
    """
    cell = tuple(xyz[:, i] for i in range(3))
    toret = {'biasfields': grids['biasfields'][cell], 'biasfields1': grids['biasfields1'][cell]}
    toret['finedgm'] = _stencil(grids['ldfine'], 4 * xyz, range(4))
    for name in ('kid', 'kikjd', 'sij'):
        toret[name] = _stencil(grids[name], 2 * xyz, range(2))
    toret['finemassvels'] = _stencil(grids['subvels'], 2 * xyz, range(2))
    toret['finemassvels_pad'] = _stencil(grids['subvels'], 2 * xyz, range(-1, 3))
    toret['massvels'] = _stencil(grids['massvels'], xyz, range(-1, 2))
    if dgm is not None:
        toret['dgmfeatures'] = _stencil(dgm, xyz, range(-1, 2))
    return toret


def _stencil(grid, corner, offsets):
    """``grid[corner + (a, b, c)]`` for ``a, b, c`` in ``offsets`` (periodic), shape ``(B, n, n, n) + grid.shape[3:]``."""
    offsets = jnp.asarray(list(offsets), dtype='i4')
    n = grid.shape[0]
    ix = (corner[:, 0, None] + offsets) % n
    iy = (corner[:, 1, None] + offsets) % n
    iz = (corner[:, 2, None] + offsets) % n
    return grid[ix[:, :, None, None], iy[:, None, :, None], iz[:, None, None, :]]


def fit_bias_model(fields, ns, extended=False):
    r"""
    Least-squares fit of :math:`N_{\mathrm{g}} / \bar{N} - 1` on the bias operators (no intercept, the operators having
    zero mean), per species. ``ns`` has shape ``(144,) * 3 + (M,)``; ``fields`` and ``ns`` may be lists of boxes, fitted
    jointly (anotherpipe fits phases 0 and 1).
    Returns ``(coefficients, mean)``, of shapes ``(nops, M)`` and ``(M,)``.
    """
    if not isinstance(fields, (list, tuple)):
        fields, ns = [fields], [ns]
    X = np.concatenate([np.asarray(f.biasfields1 if extended else f.biasfields, dtype='f8').reshape(-1, f.biasfields1.shape[-1] if extended else f.biasfields.shape[-1]) for f in fields])
    ns = np.concatenate([np.asarray(n, dtype='f8').reshape(-1, np.shape(n)[-1]) for n in ns])
    mean = ns.mean(axis=0)
    y = ns / mean - 1.
    coefficients = np.linalg.solve(X.T @ X + 1e-10 * np.eye(X.shape[1]), X.T @ y)
    return jnp.asarray(coefficients, dtype='f4'), jnp.asarray(mean, dtype='f4')


def neighbour_counts(ns, xyz):
    """
    Counts of the cells of the 3^3 stencil but its first offset ``(-1, -1, -1)`` (anotherpipe's ``Nsclose``,
    ``makeCall(Ns)[..., 1:]``: the cell itself included), ``(B, 26 * M)``, species slowest, offsets in
    :func:`itertools.product` order.
    """
    from .conventions import fixed
    offsets = list(itertools.product([-1, 0, 1], repeat=3))
    # fixed: the 26 neighbours; anotherpipe: all but the first, the cell itself included
    offsets = [o for o in offsets if o != (0, 0, 0)] if fixed('nsclose') else offsets[1:]
    n = ns.shape[0]
    toret = [ns[(xyz[:, 0] + o[0]) % n, (xyz[:, 1] + o[1]) % n, (xyz[:, 2] + o[2]) % n] for o in offsets]  # (B, M) each
    return jnp.stack(toret, axis=1).transpose(0, 2, 1).reshape(xyz.shape[0], -1)