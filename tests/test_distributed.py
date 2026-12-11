"""
jaxsim.distributed against the one-device CUDA path, one process per GPU:

    salloc -N 1 -C "gpu&hbm80g" -q interactive -A desi_g -t 00:30:00
    srun -n 4 --chdir=$PWD bash -lc "source cosmodesi_environment.sh main; python tests/test_distributed.py"   # (2, 2) devices
    srun -n 1 ... python tests/test_distributed.py                                                             # (1, 1)

Optional argument: the device grid, e.g. ``4x1``.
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
from jax.sharding import PartitionSpec as P
from jaxpower import MeshAttrs

from jaxsim import distributed, SimAttrs, Background
from jaxsim import resample as _resample


def log(*args):
    if jax.process_index() == 0:
        print(*args, flush=True)


def gather(array):
    return np.asarray(multihost_utils.process_allgather(array, tiled=True))


def global_index(layout):
    """For the (P_x, P_y, n) layout, the C-order index on the global grid of each particle."""
    px, py = layout.devices
    i, j, k = np.meshgrid(np.arange(layout.nx), np.arange(layout.ny), np.arange(layout.meshsize), indexing='ij')
    out = np.empty((px, py, layout.nlocal), dtype='i8')
    for ix in range(px):
        for iy in range(py):
            out[ix, iy] = (((ix * layout.nx + i) * layout.meshsize + iy * layout.ny + j) * layout.meshsize + k).ravel()
    return out


def main():
    ndev = jax.device_count()
    devices = tuple(int(d) for d in sys.argv[1].split('x')) if len(sys.argv) > 1 else {1: (1, 1), 2: (2, 1), 4: (2, 2), 8: (4, 2), 16: (4, 4)}[ndev]
    options = {}
    sharding_mesh = distributed.create_sharding_mesh(devices)
    n, boxsize = 96, 300.  # 2 x 2 blocks of 48 cells: wider than twice the P3M reach (16 + 6 cells)
    layout = distributed.Layout(meshsize=n, boxsize=boxsize, boxcenter=0., devices=devices, halo=16, **options)
    rng = np.random.RandomState(42)
    delta = rng.normal(size=(n,) * 3).astype('f4')
    blocks = distributed.make_delta_blocks(layout, sharding_mesh, distributed.tiled_block_getter(delta, layout))

    # 1) the pencil transform against numpy
    specs = P('x', 'y')

    def local(value):
        return distributed._irfft3(distributed._rfft3(value[0, 0], layout), layout)[None, None]
    roundtrip = jax.jit(jax.shard_map(local, mesh=sharding_mesh, in_specs=(specs,), out_specs=specs, check_vma=False))(blocks)
    error = np.max(np.abs(gather(roundtrip) - gather(blocks)))
    log('pencil rfft -> irfft round trip: max error {:.2e}'.format(error))
    assert error < 1e-4

    def local_fourier(value):
        return distributed._rfft3(value[0, 0], layout)[None, None]
    fourier = jax.jit(jax.shard_map(local_fourier, mesh=sharding_mesh, in_specs=(specs,), out_specs=specs, check_vma=False))(blocks)
    fourier = np.transpose(gather(fourier), (0, 1, 4, 3, 2))  # (P_x, P_y, kz / P_y, N / P_x, N) -> (.., N, N / P_x, kz / P_y)
    ref = np.fft.rfftn(delta.astype('f8'))
    px, py = devices
    full = np.zeros((n, n, layout.kz), dtype='c16')
    for ix in range(px):
        for iy in range(py):
            full[:, ix * (n // px):(ix + 1) * (n // px), iy * (layout.kz // py):(iy + 1) * (layout.kz // py)] = fourier[ix, iy]
    error = np.max(np.abs(full[..., :n // 2 + 1] - ref)) / np.max(np.abs(ref))
    log('pencil rfft against numpy rfftn: max relative error {:.2e}'.format(error))
    assert error < 1e-5

    # 2) the force at displaced particles against the one-device CUDA force
    positions, velocities = distributed.initial_conditions(blocks, layout, sharding_mesh)
    displaced = positions + 2. * velocities / gather(velocities).std() * layout.cellsize  # rms 2 cells, max ~10 < halo 16
    forces = gather(distributed.compute_forces(displaced, layout, sharding_mesh))
    index = global_index(layout)
    flat_positions = np.empty((n**3, 3), dtype='f4')
    flat_positions[index.ravel()] = gather(displaced).reshape(-1, 3)
    attrs = MeshAttrs(meshsize=n, boxsize=boxsize, boxcenter=0., dtype='f4', fft_backend='jax')
    with jax.default_device(jax.local_devices()[0]):
        ref = np.asarray(_resample.compute_forces(jnp.asarray(flat_positions), attrs, resampler='tsc', compensate=True, method='sorted'))
    forces = forces.reshape(-1, 3)
    ref = ref[index.ravel()]
    error = np.max(np.abs(forces - ref)) / np.std(ref)
    log('distributed force against one device: max |diff| / std = {:.2e}'.format(error))
    assert error < 1e-4

    # 2b) the two-mesh split force (long range on a coarser mesh, short range local): close to the single mesh, not equal
    for levels in [1, 2]:
        split = distributed.Layout(meshsize=n, boxsize=boxsize, boxcenter=0., devices=devices, halo=16, levels=levels, **options)
        if split.short_shape[1][0] > split.nx or split.short_shape[1][1] > split.ny:
            log('split levels {:d}: short-range halo deeper than a block, skipped'.format(levels))
            continue
        fsplit = gather(distributed.compute_forces(displaced, split, sharding_mesh)).reshape(-1, 3)
        diff = np.sqrt(np.sum((fsplit - forces)**2, axis=-1))
        norm = np.sqrt(np.sum(forces**2, axis=-1))
        log('split levels {:d}: |dF| / rms|F|: rms {:.2e}, 99% {:.2e}, max {:.2e}'.format(levels, np.sqrt(np.mean(diff**2)) / np.sqrt(np.mean(norm**2)),
            np.percentile(diff, 99) / np.sqrt(np.mean(norm**2)), diff.max() / np.sqrt(np.mean(norm**2))))
        assert np.sqrt(np.mean(diff**2)) < 0.02 * np.sqrt(np.mean(norm**2))

    # 2c) P3M: the mesh long range + the pair sum with ghost particles, against jaxsim's one-device P3M (as nbody's kick)
    from jaxsim import pp as _pp, utils, kernels
    from jaxsim.lpt import compute_potential
    p3m = distributed.Layout(meshsize=n, boxsize=boxsize, boxcenter=0., devices=devices, halo=16, pp=True, **options)
    fp3m = gather(distributed.compute_forces(displaced, p3m, sharding_mesh)).reshape(-1, 3)
    with jax.default_device(jax.local_devices()[0]):
        simattrs = SimAttrs(mattrs=attrs, resampler='tsc', compensate=True, pp=True)
        rsplit, rcut, softening = _pp.get_scales(simattrs)
        flat = jnp.asarray(flat_positions)
        potential = compute_potential(flat, simattrs).apply(_pp.longrange_kernel(rsplit, cellsize=attrs.cellsize))
        ref3 = np.stack([np.asarray(utils.read(-potential.apply(kernels.gradient(axis, cellsize=attrs.cellsize)).c2r(), flat, resampler='tsc'))
                         for axis in range(3)], axis=-1) + np.asarray(_pp.compute_pp_forces(flat, simattrs))
    ref3 = ref3[index.ravel()]
    diff = np.abs(fp3m - ref3) / np.std(ref3)
    error = np.percentile(diff, 99.9)
    worst = np.argmax(diff.max(axis=-1))
    log('distributed P3M force against one device (jaxsim nbody kick): |diff| / std: rms {:.1e}, 99.9% {:.1e}, max {:.1e}; '
        'worst: |F| / std = {:.1f}, nearest neighbour {:.3f} cell'.format(np.sqrt(np.mean(diff**2)), error, diff.max(),
        np.abs(ref3[worst]).max() / np.std(ref3), np.sort(np.sqrt(np.sum(((flat_positions[index.ravel()] - flat_positions[index.ravel()][worst] + boxsize / 2.) % boxsize - boxsize / 2.)**2, axis=-1)))[1] / layout.cellsize))
    assert np.sqrt(np.mean(diff**2)) < 1e-4 and error < 2e-3  # float32 rounding of very close pairs, in another frame

    # 3) a short run against jaxsim.nbody (cuda backend, one device)
    from cosmoprimo.fiducial import AbacusSummit
    background = Background(AbacusSummit(0, engine='class'), mass='cb')
    a = [0.3, 0.5]
    out = distributed.nbody(distributed.make_delta_blocks(layout, sharding_mesh, distributed.tiled_block_getter(delta * 0.3, layout)),
                            layout, sharding_mesh, background, a=a, nsteps=[3, 3])
    from jaxpower import RealMeshField
    from jaxsim import nbody
    with jax.default_device(jax.local_devices()[0]):
        mesh = RealMeshField(jnp.asarray(delta * 0.3), attrs=attrs)
        ref = nbody(mesh, background=background, a=a, nsteps=[3, 3], scan=False, simattrs=SimAttrs(mattrs=attrs, resampler='tsc', compensate=True, backend='cuda'))
    for (pos, vel), (rpos, rvel) in zip(out, ref):
        pos, vel = gather(pos).reshape(-1, 3), gather(vel).reshape(-1, 3)
        rpos, rvel = np.asarray(rpos)[index.ravel()], np.asarray(rvel)[index.ravel()]
        dpos = np.abs((pos - rpos + boxsize / 2.) % boxsize - boxsize / 2.)
        log('nbody: max |dx| = {:.2e} Mpc/h (cell {:.2f}), max |dv| / std(v) = {:.2e}'.format(dpos.max(), layout.cellsize, np.max(np.abs(vel - rvel)) / rvel.std()))
        assert dpos.max() < 1e-2 * layout.cellsize
    log('all good, devices {}, {}'.format(devices, options))


if __name__ == '__main__':
    main()
