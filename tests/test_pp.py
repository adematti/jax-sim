"""
Tests of the short-range particle-particle force, :mod:`jaxsim.pp`.

The CUDA tests need a GPU and the compiled extension ``jaxsim._cuda``; they are skipped otherwise.
"""

import time

import numpy as np
import pytest
import jax
from jax import config
config.update('jax_enable_x64', True)
from jax import numpy as jnp

from jaxpower import MeshAttrs

from jaxsim import SimAttrs, PPAttrs, compute_potential, kernels, utils
from jaxsim import pp
import jaxsim


def has_cuda():
    try:
        return jax.devices()[0].platform == 'gpu' and jaxsim._cuda is not None
    except RuntimeError:
        return False


requires_cuda = pytest.mark.skipif(not has_cuda(), reason='needs a GPU and the CUDA extension')


def clustered_positions(size=20000, boxsize=100., nclumps=20, fraction=0.5, scale=1., seed=42):
    """Uniform particles, and clumps of particles a few ``scale`` wide: cells of very unequal occupancy."""
    rng = np.random.RandomState(seed=seed)
    nclumped = int(fraction * size)
    uniform = rng.uniform(-boxsize / 2., boxsize / 2., size=(size - nclumped, 3))
    centers = rng.uniform(-boxsize / 2., boxsize / 2., size=(nclumps, 3))
    clumped = centers[rng.randint(nclumps, size=nclumped)] + scale * rng.standard_t(3, size=(nclumped, 3))
    # some outside the box, which the force must wrap
    return np.concatenate([uniform, clumped], axis=0)


def test_factor():
    """The short-range factor: Newton at small r, the softened kernel continuous, the cut where it is small."""
    rsplit, softening = 1.25, 0.04
    h = 2.8 * softening
    # continuity of the spline at q = 0.5 and q = 1
    for r in [0.5 * h, h]:
        lo, hi = pp.shortrange_factor(r * (1. - 1e-9), rsplit, softening), pp.shortrange_factor(r * (1. + 1e-9), rsplit, softening)
        assert np.allclose(lo, hi, rtol=1e-6)
    # S(r) -> 1: Newtonian below the split scale, beyond the softening
    r = 0.15  # S = 1 - 4 u^3 / 3 sqrt(pi) + ..., u = r / 2 r_s
    assert np.allclose(pp.shortrange_factor(r, rsplit, softening) * r**3, 1., atol=1e-3)
    # finite at r = 0 with softening: the force is linear there
    assert np.isfinite(pp.shortrange_factor(1e-6, rsplit, softening))
    # Gadget's cut, 4.5 r_s: 1.7% of Newton
    r = 4.5 * rsplit
    print('S(r_cut) = {:.4f}'.format(float(pp.shortrange_factor(r, rsplit, 0.) * r**3)))
    assert 0.015 < pp.shortrange_factor(r, rsplit, 0.) * r**3 < 0.02


def test_attrs():
    assert SimAttrs().pp is None
    assert SimAttrs(pp=False).pp is None
    assert SimAttrs(pp=True).pp == PPAttrs()
    simattrs = SimAttrs(pp=dict(rsplit=1.5))
    assert simattrs.pp.rsplit == 1.5 and simattrs.pp.rcut == 4.5
    assert simattrs.clone(pp=None).pp is None
    assert hash(SimAttrs(pp=True)) == hash(SimAttrs(pp=PPAttrs()))
    with pytest.raises(ValueError):
        PPAttrs(rsplitt=1.)


@requires_cuda
@pytest.mark.parametrize('dtype', ['f8', 'f4'])
def test_kernel_vs_direct(dtype):
    """The chaining-mesh kernel against the plain sum over all pairs."""
    boxsize, rsplit, softening = 100., 2., 0.05
    rcut = 4.5 * rsplit
    positions = jnp.asarray(clustered_positions(boxsize=boxsize), dtype=dtype)
    kwargs = dict(boxsize=boxsize, boxcenter=0., rsplit=rsplit, rcut=rcut, softening=softening)
    ref = pp.compute_shortrange_forces(positions.astype('f8'), backend='direct', **kwargs)
    forces = pp.compute_shortrange_forces(positions, backend='cuda', **kwargs)
    assert forces.dtype == positions.dtype and forces.shape == positions.shape
    scale = np.sqrt(np.mean(np.asarray(ref)**2))
    diff = np.abs(np.asarray(forces, dtype='f8') - np.asarray(ref))
    print(dtype, 'max |diff| / rms = {:.3g}, rms |F| = {:.3g}'.format(diff.max() / scale, scale))
    assert diff.max() / scale < (1e-10 if dtype == 'f8' else 1e-3)
    # box not centered on 0: shifting both the particles and the box changes nothing
    shifted = pp.compute_shortrange_forces(positions + 30., backend='cuda', **(kwargs | dict(boxcenter=30.)))
    assert np.allclose(shifted, forces, atol=(1e-10 if dtype == 'f8' else 1e-3) * scale)
    # momentum conservation: the pair forces cancel
    total = np.abs(np.asarray(forces, dtype='f8').sum(axis=0)) / (scale * positions.shape[0])
    assert np.all(total < (1e-12 if dtype == 'f8' else 1e-5))


@requires_cuda
def test_kernel_jit_and_rebox():
    """Under jit, and with a non-cubic box (the chaining mesh then has different sizes along each axis)."""
    boxsize = np.array([100., 60., 80.])
    rng = np.random.RandomState(seed=3)
    positions = jnp.asarray(rng.uniform(0., 1., size=(5000, 3)) * boxsize)
    kwargs = dict(boxsize=boxsize, boxcenter=boxsize / 2., rsplit=1.5, rcut=6.75, softening=0.)
    ref = pp.compute_shortrange_forces(positions, backend='direct', **kwargs)
    forces = jax.jit(lambda positions: pp.compute_shortrange_forces(positions, **kwargs))(positions)
    assert np.allclose(forces, ref, rtol=0., atol=1e-10 * np.abs(ref).max())


def ewald_forces(separations, boxsize, nreal=3, nfourier=8):
    r"""
    Exact periodic force of a unit point source with a neutralizing background,
    :math:`\nabla^{2} \phi = \delta_{D} - 1 / V`, :math:`F = -\nabla \phi`, at ``separations`` from it.
    """
    alpha = 2. / boxsize
    volume = boxsize**3
    forces = np.zeros_like(separations)
    shifts = np.arange(-nreal, nreal + 1)
    for n in np.array(np.meshgrid(shifts, shifts, shifts, indexing='ij')).reshape(3, -1).T:
        s = separations + n * boxsize
        d = np.sqrt(np.sum(s**2, axis=-1))[:, None]
        forces -= s / (4. * np.pi) * (_erfc(alpha * d) / d**3 + 2. * alpha / np.sqrt(np.pi) * np.exp(-alpha**2 * d**2) / d**2)
    modes = np.arange(-nfourier, nfourier + 1)
    for n in np.array(np.meshgrid(modes, modes, modes, indexing='ij')).reshape(3, -1).T:
        if not np.any(n):
            continue
        k = 2. * np.pi * n / boxsize
        k2 = np.sum(k**2)
        forces -= k / volume * np.exp(-k2 / (4. * alpha**2)) / k2 * np.sin(separations @ k)[:, None]
    return forces


def _erfc(x):
    from scipy.special import erfc
    return erfc(x)


def split_forces(meshsize=64, boxsize=128., rsplit=1.25, ntest=2000, seed=7, **kwargs):
    """
    Long-range mesh force (as nbody computes it) plus the analytic short-range force of one particle,
    at test points around it; with ``rsplit = None``, the plain particle mesh force.
    Returns the separations, the forces and the Ewald forces, per unit volume carried by the source.
    """
    rng = np.random.RandomState(seed=seed)
    mattrs = MeshAttrs(meshsize=meshsize, boxsize=boxsize, boxcenter=0.)
    simattrs = SimAttrs(mattrs=mattrs, resampler='tsc', compensate=True, **kwargs)
    cellsize = boxsize / meshsize
    source = rng.uniform(-0.5, 0.5, size=(1, 3)) * cellsize  # off the mesh nodes
    r = cellsize * np.logspace(-1.5, np.log10(meshsize / 4.), ntest)
    directions = rng.standard_normal(size=(ntest, 3))
    separations = r[:, None] * directions / np.linalg.norm(directions, axis=-1)[:, None]
    # one particle carries the whole volume V: paint(normalize=True) gives 1 + delta = V delta_D
    potential = compute_potential(jnp.asarray(source), simattrs)
    if rsplit is not None:
        potential = potential.apply(pp.longrange_kernel(rsplit * cellsize, cellsize=potential.attrs.cellsize))
    positions = jnp.asarray(source + separations)
    forces = []
    for axis in range(3):
        force = -potential.apply(kernels.gradient(axis, cellsize=potential.attrs.cellsize)).c2r()
        forces.append(utils.read(force, positions, resampler=simattrs.resampler))
    forces = np.stack(forces, axis=-1) / boxsize**3
    if rsplit is not None:
        factor = pp.shortrange_factor(r, rsplit * cellsize, 0.)
        forces = forces - separations * np.asarray(factor)[:, None] / (4. * np.pi)
    # 2 Mpc/h cells: a kernel given in cell units rather than physical ones does not pass
    return r / cellsize, separations, forces, ewald_forces(separations, boxsize)


def test_ewald():
    """The Ewald sum against Newton at small separations (the background term r / 3V included)."""
    boxsize = 64.
    rng = np.random.RandomState(seed=1)
    separations = rng.uniform(-1., 1., size=(10, 3))
    r = np.linalg.norm(separations, axis=-1)[:, None]
    newton = -separations / (4. * np.pi * r**3) + separations / (3. * boxsize**3)
    assert np.allclose(ewald_forces(separations, boxsize), newton, rtol=1e-5)


def test_force_split():
    """
    Long-range mesh force plus short-range pair force against the exact periodic force: the split
    must add up to Newton at all separations, where the plain mesh force is off below a few cells.
    """
    stats = {}
    for name, rsplit in [('pm', None), ('p3m', 1.25)]:
        r, separations, forces, ref = split_forces(rsplit=rsplit)
        rhat = separations / np.linalg.norm(separations, axis=-1)[:, None]
        radial = np.sum(forces * rhat, axis=-1) / np.sum(ref * rhat, axis=-1) - 1.
        tangential = np.linalg.norm(forces - np.sum(forces * rhat, axis=-1)[:, None] * rhat, axis=-1) / np.linalg.norm(ref, axis=-1)
        for rmin, rmax in [(0., 0.5), (0.5, 2.), (2., 5.), (5., 16.)]:
            mask = (r >= rmin) & (r < rmax)
            stats[name, rmin] = (np.sqrt(np.mean(radial[mask]**2)), np.abs(radial[mask]).max(), np.sqrt(np.mean(tangential[mask]**2)))
            print('{:4s} {:4.1f} < r / cell < {:4.1f}: radial error rms {:.4f} max {:.4f}, tangential rms {:.4f}'.format(name, rmin, rmax, *stats[name, rmin]))
    # P3M: Newton at all separations (measured: rms 0.11%, max 0.4% at 2-5 cells)
    for rmin in [0., 0.5, 2., 5.]:
        assert stats['p3m', rmin][0] < 0.003 and stats['p3m', rmin][1] < 0.01
    # the plain mesh force of an isolated particle is off by order unity within a cell --- and,
    # compensated and unfiltered, it rings well beyond
    assert stats['pm', 0.][0] > 0.3


@requires_cuda
def test_nbody_p3m():
    """A small P3M run: it runs, with or without a PM start, scanned or not, and clusters more than PM."""
    from jaxpower import BinMesh2SpectrumPoles, compute_mesh2_spectrum
    from jaxsim import nbody, paint
    from test_lpt import get_setup

    mattrs, mesh, background = get_setup(meshsize=64, boxsize=64.)
    bin = BinMesh2SpectrumPoles(mattrs, edges={'step': 2 * float(mattrs.kfun[0])}, ells=0)
    spectra = {}
    for name, kwargs in [('pm', dict()), ('p3m', dict(pp=True)), ('p3m_late', dict(pp=dict(a_start=0.5)))]:
        simattrs = SimAttrs(mattrs=mattrs, resampler='tsc', compensate=True, **kwargs)
        t0 = time.time()
        # the short range needs steps after it starts (a_start = 0.2 by default); the late start runs
        # unscanned, through the other branch of nbody
        a_split = simattrs.pp.a_start if simattrs.pp else 0.2
        out = nbody(mesh, background=background, a=[a_split, 1.], nsteps=[5, 40], simattrs=simattrs, scan=(name != 'p3m_late'))
        positions, velocities = out[-1]
        positions.block_until_ready()
        assert np.all(np.isfinite(positions)) and np.all(np.isfinite(velocities))
        painted = paint(positions, mattrs, resampler='tsc', interlacing=3, compensate=True)
        painted = painted / painted.mean() - 1.
        spectra[name] = compute_mesh2_spectrum(painted, bin=bin, los='x').get(0)
        print(name, 'in {:.1f} s'.format(time.time() - t0))
    k = spectra['pm'].coords('k')
    for name in ['p3m', 'p3m_late']:
        ratio = spectra[name].value() / spectra['pm'].value()
        print(name, '/ pm at k =', np.round(k[::4], 3), ':', np.round(ratio[::4], 3))
        # same large scales; more power at the cell scale (at k = 2: 1.096, 1.104, 1.101 for r_s = 0.75, 1, 1.25 cells)
        assert np.allclose(ratio[k < 0.2], 1., rtol=0.03)
        assert ratio[np.argmin(np.abs(k - 2.))] > 1.05
