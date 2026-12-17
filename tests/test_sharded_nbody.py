"""
The forces and the N-body run on a mesh sharded over several GPUs, against the same functions on one device, one process per GPU:

    salloc -N 1 -C "gpu&hbm80g" -q interactive -A desi_g -t 00:30:00
    srun -n 4 --chdir=$PWD bash -lc "source cosmodesi_environment.sh main; python tests/test_sharded_nbody.py"   # (2, 2) devices
    srun -n 1 ... python tests/test_sharded_nbody.py                                                             # (1, 1)

Optional argument: the device grid, e.g. ``1x4``. The mesh has non-cubic cells.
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
from jaxpower import MeshAttrs, RealMeshField, create_sharding_mesh
from jaxpower.mesh import scatter_array

from jaxsim import SimAttrs, Background, generate_grid_positions, unravel_grid, nbody
from jaxsim import resample, pp, pyramid


def log(*args):
    if jax.process_index() == 0:
        print(*args, flush=True)


def gather(array):
    return np.asarray(multihost_utils.process_allgather(array, tiled=True))


def compute_forces(positions, simattrs):
    """The force of the nbody kick: one mesh, two meshes or P3M."""
    kwargs = dict(resampler=simattrs.resampler, compensate=simattrs.compensate, halo_add=simattrs.halo_add)
    if simattrs.pyramid:
        return pyramid.compute_pyramid_forces(positions, simattrs)
    if simattrs.pp:
        forces = resample.compute_forces(positions, simattrs.mattrs, filters=[pp.longrange_kernel(pp.get_scales(simattrs)[0])], **kwargs)
        return forces + pp.compute_pp_forces(positions, simattrs)
    return resample.compute_forces(positions, simattrs.mattrs, **kwargs)


def main():
    # 2 x 2 blocks of 48 cells: wider than twice the P3M reach (16 + 3.4 cells)
    meshsize, boxsize = (96, 96, 80), (300., 330., 260.)
    attrs = MeshAttrs(meshsize=meshsize, boxsize=boxsize, dtype='f4')
    sharding_mesh = create_sharding_mesh([int(size) for size in sys.argv[1].split('x')] if len(sys.argv) > 1 else None, meshsize=meshsize)
    simattrs = SimAttrs(mattrs=attrs, resampler='tsc', compensate=True, halo_add=16, low_memory=True, backend='cuda')
    cellsize = np.array(boxsize) / np.array(meshsize)
    delta = np.random.RandomState(42).normal(size=meshsize).astype('f4')
    first_device = jax.local_devices()[0]

    def gather_grid(value):
        """Particles of all devices on the Lagrangian grid, flattened: the order of the one-device solvers."""
        with sharding_mesh:
            return gather(unravel_grid(attrs, value)).reshape(-1, 3)

    def on_one_device(function, *args):
        """Run ``function`` on the first local device, outside the sharding mesh."""
        with jax.default_device(first_device):
            return np.asarray(function(*(jnp.asarray(arg) for arg in args)))

    # particles displaced by the force at the grid nodes: rms 2 cells, max ~10 < halo_add 16
    with sharding_mesh:
        positions = generate_grid_positions(attrs)
        displacements = resample.compute_forces(positions, attrs, resampler='cic', compensate=False, halo_add=simattrs.halo_add)
        flat_displacements = gather_grid(displacements)
        displaced = positions + displacements * jnp.asarray(2. / flat_displacements.std() * cellsize.mean(), dtype='f4')
    flat_positions = gather_grid(displaced)

    # 1) the particle-mesh force against one device, as returned, and kicked into the velocities one component at a time
    with sharding_mesh:
        forces = gather_grid(compute_forces(displaced, simattrs))
        kicked = gather_grid(resample.compute_forces(displaced, attrs, resampler='tsc', compensate=True, method='atomic', halo_add=simattrs.halo_add,
                                                     low_memory=True, kick=(jnp.zeros_like(displaced), 0., 1.)))
    reference = on_one_device(lambda positions: compute_forces(positions, simattrs), flat_positions)
    for name, value in [('force', forces), ('kick', kicked)]:
        error = np.max(np.abs(value - reference)) / np.std(reference)
        log(f'sharded {name} against one device: max |diff| / std = {error:.2e}')
        assert error < 1e-4

    # 2) the two-mesh split: the sharded one (local short range) against the one-device one (periodic short range), and close to the single mesh
    norm = np.sqrt(np.mean(np.sum(reference**2, axis=-1)))
    for levels in [1, 2]:
        simattrs_split = simattrs.clone(pyramid=levels)
        with sharding_mesh:
            try:
                pyramid.get_shortrange_halo(simattrs_split)
            except ValueError as exception:
                log(f'split levels {levels:d} skipped: {exception}')
                continue
            split = gather_grid(compute_forces(displaced, simattrs_split))
        split_reference = on_one_device(lambda positions: compute_forces(positions, simattrs_split), flat_positions)
        local = np.sqrt(np.mean(np.sum((split - split_reference)**2, axis=-1))) / norm
        single = np.sqrt(np.sum((split - reference)**2, axis=-1)) / norm
        log(f'split levels {levels:d}: rms |dF| / rms |F| against one device {local:.2e}; against the single mesh: rms {np.sqrt(np.mean(single**2)):.2e}, '
            f'99% {np.percentile(single, 99):.2e}, max {single.max():.2e}')
        assert local < 1e-3 and np.sqrt(np.mean(single**2)) < 0.02

    # 3) P3M: the mesh long range + the pair sum with ghost particles, against one device
    simattrs_pp = simattrs.clone(pp=True)
    with sharding_mesh:
        p3m = gather_grid(compute_forces(displaced, simattrs_pp))
    p3m_reference = on_one_device(lambda positions: compute_forces(positions, simattrs_pp), flat_positions)
    difference = np.abs(p3m - p3m_reference) / np.std(p3m_reference)
    error = np.percentile(difference, 99.9)
    log(f'sharded P3M force against one device: |diff| / std: rms {np.sqrt(np.mean(difference**2)):.1e}, 99.9% {error:.1e}, max {difference.max():.1e}')
    # float32 rounding of very close pairs, in another frame
    assert np.sqrt(np.mean(difference**2)) < 1e-4 and error < 2e-3

    # 4) a short run, with each scheme, against nbody on one device
    from cosmoprimo.fiducial import AbacusSummit
    background = Background(AbacusSummit(0, engine='class'), mass='cb')
    a = [0.3, 0.5]
    for name, run_simattrs in [('PM', simattrs), ('split', simattrs.clone(pyramid=1)), ('P3M', simattrs.clone(pp=dict(a_start=0.3)))]:
        if name == 'split':
            with sharding_mesh:
                try:
                    pyramid.get_shortrange_halo(run_simattrs)
                except ValueError:
                    continue
        with sharding_mesh:
            output = nbody(RealMeshField(scatter_array(delta * 0.3), attrs=attrs), background=background, a=a, nsteps=[3, 3], simattrs=run_simattrs)
        with jax.default_device(first_device):
            mesh = RealMeshField(jnp.asarray(delta * 0.3), attrs=attrs)
            reference = nbody(mesh, background=background, a=a, nsteps=[3, 3], scan=False, simattrs=run_simattrs.clone(halo_add=0, low_memory=False))
        for (positions, velocities), (reference_positions, reference_velocities) in zip(output, reference):
            positions, velocities = gather_grid(positions), gather_grid(velocities)
            reference_positions, reference_velocities = np.asarray(reference_positions), np.asarray(reference_velocities)
            box = np.array(boxsize)
            position_difference = np.abs((positions - reference_positions + box / 2.) % box - box / 2.)
            log(f'nbody {name}: max |dx| = {position_difference.max():.2e} Mpc/h (cell {cellsize.min():.2f}), '
                f'max |dv| / std(v) = {np.max(np.abs(velocities - reference_velocities)) / reference_velocities.std():.2e}')
            assert position_difference.max() < (5e-2 if name == 'split' else 1e-2) * cellsize.min()
    log(f'all good, devices {sharding_mesh.devices.shape}')


if __name__ == '__main__':
    main()
