"""CUDA paint / read (jaxsim.resample, on jaxpower's kernels) against jaxpower's JAX implementation, to round-off. Needs a GPU and jaxpower's extension."""

import numpy as np
import pytest
import jax
from jax import config
config.update('jax_enable_x64', True)
from jax import numpy as jnp

from jaxpower import MeshAttrs, ParticleField, resamplers
from jaxsim import resample


def has_cuda():
    try:
        return jax.devices()[0].platform == 'gpu' and resamplers._cuda is not None
    except RuntimeError:
        return False


pytestmark = pytest.mark.skipif(not has_cuda(), reason='needs a GPU and the CUDA extension of jaxpower')


@pytest.mark.parametrize('resampler', ['cic', 'tsc', 'pcs'])
@pytest.mark.parametrize('dtype', ['f8', 'f4'])
def test_paint_read(resampler, dtype):
    mattrs = MeshAttrs(meshsize=(32, 40, 48), boxsize=(64., 80., 96.), boxcenter=(1., -2., 3.), dtype=dtype)
    rng = np.random.RandomState(seed=7)
    size = 200000
    # some particles outside the box: both wrap them periodically
    positions = jnp.asarray(rng.uniform(-0.6, 0.6, size=(size, 3)) * np.asarray(mattrs.boxsize) + np.asarray(mattrs.boxcenter), dtype=dtype)
    weights = jnp.asarray(rng.uniform(0.5, 1.5, size=size), dtype=dtype)
    tol = 1e-12 if dtype == 'f8' else 2e-5
    for w in [None, weights]:
        # the reference is jaxpower's JAX implementation: its default, backend='auto', runs the same CUDA kernel on the GPU
        ref = ParticleField(positions, w, attrs=mattrs).paint(resampler=resampler, interlacing=1, compensate=False, backend='jax').value
        for runs in [False, True]:
            value = resample.paint(positions, mattrs, weights=w, resampler=resampler, runs=runs).value
            assert value.dtype == ref.dtype
            assert np.abs(np.asarray(value) - np.asarray(ref)).max() < tol * np.abs(np.asarray(ref)).max()
        # sorted by cell, runs: what compute_forces does
        order, xs = resample.sort_by_cell(positions, mattrs, resampler=resampler)
        value = resample.paint(xs, mattrs, weights=None if w is None else w[order], resampler=resampler, runs=True).value
        assert np.abs(np.asarray(value) - np.asarray(ref)).max() < tol * np.abs(np.asarray(ref)).max()
    meshes = [mattrs.create(kind='real', fill=jnp.asarray(rng.standard_normal(tuple(mattrs.meshsize)), dtype=dtype)) for _ in range(3)]
    values = resample.read(meshes, positions, resampler=resampler)
    for k, mesh in enumerate(meshes):
        ref = mesh.read(positions, resampler=resampler, backend='jax')
        assert np.abs(np.asarray(values[:, k]) - np.asarray(ref)).max() < tol * np.abs(np.asarray(ref)).max()
    single = resample.read(meshes[0], positions, resampler=resampler)
    assert single.shape == (size,) and np.allclose(single, values[:, 0])


def test_traced_attrs():
    """Meshes passed through a jit carry traced box attributes: the geometry must be an operand, not an attribute."""
    mattrs = MeshAttrs(meshsize=32, boxsize=64., boxcenter=0., dtype='f8')
    rng = np.random.RandomState(seed=3)
    positions = jnp.asarray(rng.uniform(-32., 32., size=(10000, 3)))
    meshes = [mattrs.create(kind='real', fill=jnp.asarray(rng.standard_normal((32,) * 3))) for _ in range(3)]
    values = jax.jit(lambda ms, x: resample.read(ms, x))(meshes, positions)
    assert np.allclose(values, resample.read(meshes, positions), rtol=0., atol=1e-12)
    painted = jax.jit(lambda m, x: resample.paint(x, m.attrs).value)(meshes[0], positions)
    assert np.allclose(painted, resample.paint(positions, mattrs).value)


def test_compute_forces():
    from jaxsim import SimAttrs, compute_forces
    mattrs = MeshAttrs(meshsize=32, boxsize=64., boxcenter=0., dtype='f8')
    rng = np.random.RandomState(seed=9)
    positions = jnp.asarray(rng.uniform(-32., 32., size=(50000, 3)))
    ref = compute_forces(positions, simattrs=SimAttrs(mattrs=mattrs, resampler='tsc', compensate=True))
    for method in ['atomic', 'sorted']:
        value = jax.jit(lambda x: resample.compute_forces(x, mattrs, method=method))(positions)
        assert np.allclose(value, ref, rtol=0., atol=1e-10 * np.abs(ref).max())


def test_nbody_backend():
    """nbody with backend='cuda': the same run as with jaxpower's paint / read, to round-off."""
    from jaxsim import nbody
    from test_lpt import get_setup
    mattrs, mesh, background = get_setup(meshsize=32, boxsize=64.)
    ref = nbody(mesh, background=background, a=1., nsteps=5, scan=False)
    value = nbody(mesh, background=background, a=1., nsteps=5, scan=False, backend='cuda')
    assert np.allclose(value[0], ref[0], rtol=0., atol=1e-8) and np.allclose(value[1], ref[1], rtol=0., atol=1e-8 * np.abs(ref[1]).max())


def test_fd_and_presorted():
    """gradient_order 2, 4 by real-space differences = jaxsim's kernels of that order; 'presorted' = 'sorted' on sorted particles."""
    from jaxsim import SimAttrs, compute_forces, nbody
    from test_lpt import get_setup
    mattrs = MeshAttrs(meshsize=32, boxsize=64., boxcenter=0., dtype='f8')
    rng = np.random.RandomState(seed=10)
    positions = jnp.asarray(rng.uniform(-32., 32., size=(50000, 3)))
    for order in [2, 4]:
        ref = compute_forces(positions, simattrs=SimAttrs(mattrs=mattrs, resampler='tsc', compensate=True, gradient_order=order))
        value = resample.compute_forces(positions, mattrs, gradient_order=order)
        assert np.allclose(value, ref, rtol=0., atol=1e-10 * np.abs(ref).max())
    order, xs = resample.sort_by_cell(positions, mattrs)
    assert np.allclose(resample.compute_forces(xs, mattrs, method='presorted'), resample.compute_forces(positions, mattrs)[order], rtol=0., atol=1e-10)
    # nbody, the state kept sorted (re-sorted every 2 steps) and put back in order, with fd4: as the jax backend
    mattrs, mesh, background = get_setup(meshsize=32, boxsize=64.)
    for kwargs in [dict(), dict(gradient_order=4)]:
        simattrs = SimAttrs(mattrs=mattrs, resampler='tsc', compensate=True, **kwargs)
        ref = nbody(mesh, background=background, a=[0.5, 1.], nsteps=[3, 4], scan=False, simattrs=simattrs)
        value = nbody(mesh, background=background, a=[0.5, 1.], nsteps=[3, 4], scan=False, sort_every=2, simattrs=simattrs.clone(backend='cuda'))
        for r, v in zip(ref, value):
            assert np.allclose(v[0], r[0], rtol=0., atol=1e-8) and np.allclose(v[1], r[1], rtol=0., atol=1e-8 * np.abs(r[1]).max())


def test_kick():
    """The fused read-and-kick: alpha v + factor F, as the force read separately."""
    mattrs = MeshAttrs(meshsize=32, boxsize=64., boxcenter=0., dtype='f8', fft_backend='jax')
    rng = np.random.RandomState(seed=11)
    positions = jnp.asarray(rng.uniform(-32., 32., size=(50000, 3)))
    velocities = jnp.asarray(rng.standard_normal((50000, 3)))
    forces = resample.compute_forces(positions, mattrs, method='presorted')
    value = jax.jit(lambda x, v: resample.compute_forces(x, mattrs, method='presorted', kick=(v, 0.7, 1.3)), donate_argnums=(1,))(positions, jnp.copy(velocities))
    assert np.allclose(value, 0.7 * velocities + 1.3 * forces, rtol=0., atol=1e-10 * np.abs(forces).max())


def test_low_memory():
    """low_memory: one component at a time; and the grid-velocity setup: the same run."""
    from jaxsim import SimAttrs, nbody
    from test_lpt import get_setup
    mattrs = MeshAttrs(meshsize=32, boxsize=64., boxcenter=0., dtype='f8', fft_backend='jax')
    rng = np.random.RandomState(seed=12)
    positions = jnp.asarray(rng.uniform(-32., 32., size=(50000, 3)))
    velocities = jnp.asarray(rng.standard_normal((50000, 3)))
    ref = resample.compute_forces(positions, mattrs, method='presorted', kick=(velocities, 0.7, 1.3))
    value = resample.compute_forces(positions, mattrs, method='presorted', kick=(velocities, 0.7, 1.3), low_memory=True)
    assert np.allclose(value, ref, rtol=0., atol=1e-12 * np.abs(ref).max())
    mattrs, mesh, background = get_setup(meshsize=32, boxsize=64.)
    ref = nbody(mesh, background=background, a=1., nsteps=5, scan=False)
    for low_memory in [False, True]:
        value = nbody(mesh, background=background, a=1., nsteps=5, scan=False, backend='cuda', low_memory=low_memory)
        assert np.allclose(value[0], ref[0], rtol=0., atol=1e-8) and np.allclose(value[1], ref[1], rtol=0., atol=1e-8 * np.abs(ref[1]).max())


def test_nbody_p3m_backend():
    """P3M with backend='cuda' (long-range mesh force by the CUDA kernels, pair sum added to the kick): the same run as
    with jaxpower's mesh force, sorted state or not, low_memory or not."""
    from jaxsim import nbody
    from test_lpt import get_setup
    mattrs, mesh, background = get_setup(meshsize=32, boxsize=64.)
    kw = dict(background=background, a=[0.4, 1.], nsteps=[3, 5], pp=dict(a_start=0.4), resampler='tsc', compensate=True)
    ref = nbody(mesh, scan=False, **kw)[-1]
    pm = nbody(mesh, scan=False, **{**kw, 'pp': None})[-1]
    assert np.abs(ref[0] - pm[0]).max() > 1e-3  # the pair force does something
    for options in [dict(scan=False), dict(scan=False, low_memory=True), dict(scan=True)]:
        value = nbody(mesh, backend='cuda', **options, **kw)[-1]
        assert np.allclose(value[0], ref[0], rtol=0., atol=1e-8), options
        assert np.allclose(value[1], ref[1], rtol=0., atol=1e-8 * np.abs(ref[1]).max()), options
