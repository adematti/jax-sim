"""
Pyramid force splitting with the short range solved *locally* on each device, against the
single-mesh distributed force.

Run with: srun -N 1 -n 4 --gpus-per-node=4 python -u test_pyramid_sharded.py
"""
import os

os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.9'

import numpy as np
import jax
from jax import config
config.update('jax_enable_x64', bool(int(os.getenv('JAX_ENABLE_X64', '1'))))
from jax import numpy as jnp

if int(os.getenv('SLURM_NTASKS', '1')) > 1:
    jax.distributed.initialize()

from jaxpower import (MeshAttrs, RealMeshField, BinMesh2SpectrumPoles, compute_mesh2_spectrum,
                      generate_gaussian_mesh, create_sharding_mesh)

from jaxsim import generate_grid_positions, compute_forces


def pk(k):
    kp = 0.05
    return 2.4e4 * (k / kp)**0.96 / (1. + (k / kp)**2)**2


def test_sharded_pyramid(meshsize=256, boxsize=1000., levels=2, halo=16, dtype='f8'):
    mattrs = MeshAttrs(meshsize=meshsize, boxsize=boxsize, dtype=dtype)
    mesh = generate_gaussian_mesh(mattrs, lambda kvec: pk(jnp.sqrt(sum(kk**2 for kk in kvec))), seed=42)
    positions = generate_grid_positions(mattrs)

    ref = compute_forces(mesh, positions, resampler='ngp')
    value = compute_forces(mesh, positions, resampler='ngp', pyramid=dict(levels=levels, halo=halo))
    # every process takes part in these reductions
    rms = float(jnp.std(value - ref) / jnp.std(ref))
    rmax = float(jnp.max(jnp.abs(value - ref)) / jnp.std(ref))

    # and the force fields, in Fourier space
    bin = BinMesh2SpectrumPoles(mattrs, edges={'step': 0.02}, ells=0)
    k = np.asarray(bin.xavg)
    transfer, cross = [], []
    for axis in range(3):
        a = RealMeshField(value[..., axis].reshape(tuple(mattrs.meshsize)), attrs=mattrs).r2c()
        b = RealMeshField(ref[..., axis].reshape(tuple(mattrs.meshsize)), attrs=mattrs).r2c()
        pa = np.asarray(compute_mesh2_spectrum(a, bin=bin, los='z').get(0).value().real)
        pb = np.asarray(compute_mesh2_spectrum(b, bin=bin, los='z').get(0).value().real)
        px = np.asarray(compute_mesh2_spectrum(a, b, bin=bin, los='z').get(0).value().real)
        transfer.append(np.sqrt(pa / pb))
        cross.append(px / np.sqrt(pa * pb))
    transfer, cross = np.mean(transfer, axis=0), np.mean(cross, axis=0)
    low = k < mattrs.knyq.min() / 2.

    if jax.process_index() == 0:
        print('{:d} devices, {:d}^3, levels {:d}, halo {:d}:'.format(jax.device_count(), meshsize, levels, halo), flush=True)
        print('   force difference: rms {:.2e}, max {:.2e} (in units of the rms force)'.format(rms, rmax), flush=True)
        print('   1 - transfer: {:.2e} to {:.2e} for k < k_nyq / 2'.format(
              np.abs(1. - transfer[low]).min(), np.abs(1. - transfer[low]).max()), flush=True)
        print('   1 - r       : {:.2e} to {:.2e}'.format(
              np.abs(1. - cross[low]).min(), np.abs(1. - cross[low]).max()), flush=True)
    return transfer, cross, low


if __name__ == '__main__':

    if int(os.getenv('SLURM_NTASKS', '1')) > 1:
        with create_sharding_mesh() as sharding_mesh:
            transfer, cross, low = test_sharded_pyramid()
    else:
        transfer, cross, low = test_sharded_pyramid()
    assert np.allclose(transfer[low], 1., atol=1e-3), 'transfer function off by more than 0.1%'
    assert np.allclose(cross[low], 1., atol=1e-4), 'decorrelation larger than 1e-4'
    if jax.process_index() == 0:
        print('sharded pyramid test passed')
