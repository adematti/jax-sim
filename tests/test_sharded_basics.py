import os
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.9'
import numpy as np
import jax
from jax import config
config.update('jax_enable_x64', True)
from jax import numpy as jnp
if int(os.getenv('SLURM_NTASKS', '1')) > 1:
    jax.distributed.initialize()
from jaxpower import MeshAttrs, create_sharding_mesh
from jaxsim import generate_grid_positions, generate_gaussian_mesh
from jaxsim.utils import paint, read

def check(sharded=True):
    mattrs = MeshAttrs(meshsize=128, boxsize=1000., dtype='f8', fft_backend='jaxdecomp' if sharded else 'jax')
    positions = generate_grid_positions(mattrs)
    if jax.process_index() == 0:
        print('positions shape', positions.shape, 'sharding', positions.sharding if hasattr(positions, 'sharding') else None, flush=True)
    # 1) painting the undisplaced grid must give a perfectly uniform field
    mesh = paint(positions, mattrs, resampler='tsc', interlacing=3, compensate=True)
    delta = mesh / mesh.mean() - 1.
    std = float(delta.std())  # a collective: every process must take part, so never inside a rank guard
    if jax.process_index() == 0:
        print('uniform grid: sigma(delta) = {:.3e} (expect ~0)'.format(std), flush=True)
    # 2) reading a mesh at the grid positions must give back the mesh values
    value = jnp.asarray(np.arange(np.prod(mattrs.meshsize), dtype='f8').reshape(tuple(mattrs.meshsize)) % 977)
    from jaxpower import RealMeshField
    ref = mattrs.create(kind='real', fill=0.) + 0.
    ref = ref.clone(value=jnp.asarray(value, dtype='f8') if not sharded else ref.value)
    if sharded:  # build the same field from coordinates, sharding-safe
        x = mattrs.rcoords(kind='index', sparse=True)
        ref = ref.clone(value=((x[0] * mattrs.meshsize[1] + x[1]) * mattrs.meshsize[2] + x[2]) % 977.)
    else:
        x = mattrs.rcoords(kind='index', sparse=True)
        ref = ref.clone(value=((x[0] * mattrs.meshsize[1] + x[1]) * mattrs.meshsize[2] + x[2]) % 977.)
    got = read(ref, positions, resampler='ngp')
    stats = [float(got.mean()), float(got.std()), float(ref.value.mean()), float(ref.value.std())]
    if jax.process_index() == 0:
        print('read at grid: mean {:.4f} std {:.4f} (mesh mean {:.4f} std {:.4f})'.format(*stats), flush=True)

def check_ic(sharded=True):
    """Initial conditions drawn in Fourier space must be the modes of a *real* field, sharded or not."""
    mattrs = MeshAttrs(meshsize=128, boxsize=1000., dtype='f8', fft_backend='jaxdecomp' if sharded else 'jax')
    mesh = generate_gaussian_mesh(mattrs, lambda kvec: 1e4 * jnp.ones_like(sum(kk**2 for kk in kvec)), seed=42)
    # jaxdecomp has no real transform, so there the modes are all stored, and c2r would silently take
    # the real part of a field that is not one: the symmetry must be imposed on the draw
    diff = float(jnp.max(jnp.abs(mesh.c2r().r2c().value - mesh.value)) / jnp.std(jnp.abs(mesh.value)))
    var = float(jnp.mean(mesh.c2r().value**2)) * mattrs.boxsize.prod() / mattrs.meshsize.prod() / 1e4
    if jax.process_index() == 0:
        print('gaussian mesh: |r2c(c2r) - delta| = {:.2e}, <delta^2> V / (N P) = {:.4f} (expect ~1)'.format(diff, var), flush=True)
    assert diff < 1e-10, 'the drawn modes are not those of a real field'
    assert abs(var - 1.) < 0.05, 'the drawn field has the wrong power'


if int(os.getenv('SLURM_NTASKS', '1')) > 1:
    with create_sharding_mesh() as sharding_mesh:
        check(sharded=True)
        check_ic(sharded=True)
else:
    check(sharded=False)
    check_ic(sharded=False)
