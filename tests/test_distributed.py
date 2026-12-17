"""
jaxsim.distributed against the one-device CUDA path, one process per GPU:

    salloc -N 1 -C "gpu&hbm80g" -q interactive -A desi_g -t 00:30:00
    srun -n 4 --chdir=$PWD bash -lc "source cosmodesi_environment.sh main; python tests/test_distributed.py"   # (2, 2) devices
    srun -n 1 ... python tests/test_distributed.py                                                             # (1, 1)

Optional argument: the device grid, e.g. ``1x4``.
"""
import os
import sys
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
if int(os.getenv('SLURM_NTASKS', '1')) > 1:
    jax.distributed.initialize()
from jax import numpy as jnp
from jax.experimental import multihost_utils
from jaxpower import MeshAttrs, create_sharding_mesh

from jaxsim import distributed, SimAttrs, Background, unravel_grid
from jaxsim import resample as _resample


def log(*args):
    if jax.process_index() == 0:
        print(*args, flush=True)


def gather(array):
    return np.asarray(multihost_utils.process_allgather(array, tiled=True))


def main():
    n, boxsize = 96, 300.  # 2 x 2 blocks of 48 cells: wider than twice the P3M reach (16 + 3.4 cells)
    attrs = MeshAttrs(meshsize=n, boxsize=boxsize, dtype='f4')
    sharding_mesh = create_sharding_mesh([int(size) for size in sys.argv[1].split('x')] if len(sys.argv) > 1 else None, meshsize=n)
    simattrs = SimAttrs(mattrs=attrs, resampler='tsc', compensate=True, halo_add=16, low_memory=True)
    cellsize = boxsize / n
    delta = np.random.RandomState(42).normal(size=(n,) * 3).astype('f4')

    def gather_grid(value):
        """Particles of all devices on the Lagrangian grid, flattened: the order of the one-device solvers."""
        with sharding_mesh:
            return gather(unravel_grid(attrs, value)).reshape(-1, 3)

    # 1) the force at displaced particles against the one-device CUDA force
    positions, velocities = distributed.initial_conditions(distributed.distribute_mesh(delta, attrs, sharding_mesh), sharding_mesh)
    displaced = positions + 2. * velocities / gather(velocities).std() * cellsize  # rms 2 cells, max ~10 < halo_add 16
    forces = gather_grid(distributed.compute_forces(displaced, simattrs, sharding_mesh))
    flat_positions = gather_grid(displaced)
    with jax.default_device(jax.local_devices()[0]):
        ref = np.asarray(_resample.compute_forces(jnp.asarray(flat_positions), attrs, resampler='tsc', compensate=True, method='sorted'))
    error = np.max(np.abs(forces - ref)) / np.std(ref)
    log('distributed force against one device: max |diff| / std = {:.2e}'.format(error))
    assert error < 1e-4

    # 1b) the two-mesh split force (long range on a coarser mesh, short range local): close to the single mesh, not equal
    for levels in [1, 2]:
        fsplit = gather_grid(distributed.compute_forces(displaced, simattrs.clone(pyramid=levels), sharding_mesh))
        diff = np.sqrt(np.sum((fsplit - forces)**2, axis=-1))
        norm = np.sqrt(np.sum(forces**2, axis=-1))
        log('split levels {:d}: |dF| / rms|F|: rms {:.2e}, 99% {:.2e}, max {:.2e}'.format(levels, np.sqrt(np.mean(diff**2)) / np.sqrt(np.mean(norm**2)),
            np.percentile(diff, 99) / np.sqrt(np.mean(norm**2)), diff.max() / np.sqrt(np.mean(norm**2))))
        assert np.sqrt(np.mean(diff**2)) < 0.02 * np.sqrt(np.mean(norm**2))

    # 1c) P3M: the mesh long range + the pair sum with ghost particles, against jaxsim's one-device P3M (as nbody's kick)
    from jaxsim import pp as _pp, utils, kernels
    from jaxsim.lpt import compute_potential
    simattrs_pp = simattrs.clone(pp=True)
    fp3m = gather_grid(distributed.compute_forces(displaced, simattrs_pp, sharding_mesh))
    with jax.default_device(jax.local_devices()[0]):
        rsplit, rcut, softening = _pp.get_scales(simattrs_pp)
        flat = jnp.asarray(flat_positions)
        potential = compute_potential(flat, simattrs_pp).apply(_pp.longrange_kernel(rsplit))
        ref3 = np.stack([np.asarray(utils.read(-potential.apply(kernels.gradient(attrs, axis)).c2r(), flat, resampler='tsc'))
                         for axis in range(3)], axis=-1) + np.asarray(_pp.compute_pp_forces(flat, simattrs_pp))
    diff = np.abs(fp3m - ref3) / np.std(ref3)
    error = np.percentile(diff, 99.9)
    worst = np.argmax(diff.max(axis=-1))
    log('distributed P3M force against one device (jaxsim nbody kick): |diff| / std: rms {:.1e}, 99.9% {:.1e}, max {:.1e}; '
        'worst: |F| / std = {:.1f}, nearest neighbour {:.3f} cell'.format(np.sqrt(np.mean(diff**2)), error, diff.max(),
        np.abs(ref3[worst]).max() / np.std(ref3), np.sort(np.sqrt(np.sum(((flat_positions - flat_positions[worst] + boxsize / 2.) % boxsize - boxsize / 2.)**2, axis=-1)))[1] / cellsize))
    assert np.sqrt(np.mean(diff**2)) < 1e-4 and error < 2e-3  # float32 rounding of very close pairs, in another frame

    # 2) a short run against jaxsim.nbody (cuda backend, one device)
    from cosmoprimo.fiducial import AbacusSummit
    background = Background(AbacusSummit(0, engine='class'), mass='cb')
    a = [0.3, 0.5]
    from jaxpower import RealMeshField
    from jaxsim import nbody
    with sharding_mesh:
        out = nbody(distributed.distribute_mesh(delta * 0.3, attrs, sharding_mesh), background=background, a=a, nsteps=[3, 3], simattrs=simattrs)
    with jax.default_device(jax.local_devices()[0]):
        mesh = RealMeshField(jnp.asarray(delta * 0.3), attrs=attrs)
        ref = nbody(mesh, background=background, a=a, nsteps=[3, 3], scan=False, simattrs=SimAttrs(mattrs=attrs, resampler='tsc', compensate=True, backend='cuda'))
    for (pos, vel), (rpos, rvel) in zip(out, ref):
        pos, vel, rpos, rvel = gather_grid(pos), gather_grid(vel), np.asarray(rpos), np.asarray(rvel)
        dpos = np.abs((pos - rpos + boxsize / 2.) % boxsize - boxsize / 2.)
        log('nbody: max |dx| = {:.2e} Mpc/h (cell {:.2f}), max |dv| / std(v) = {:.2e}'.format(dpos.max(), cellsize, np.max(np.abs(vel - rvel)) / rvel.std()))
        assert dpos.max() < 1e-2 * cellsize
    log('all good, devices {}'.format(sharding_mesh.devices.shape))


if __name__ == '__main__':
    main()
