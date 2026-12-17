"""
Run a particle-mesh (or P3M) simulation over several GPUs and nodes with :func:`jaxsim.nbody` on a sharded mesh, one process per GPU,
from AbacusSummit initial conditions or any linear density on a mesh, one particle per cell.

The initial conditions are either a published AbacusSummit density (``ic_dens_N<N>.asdf``), converted once to a
``.npy`` of the linear density at a = 1 (times the file's GrowthTable[0.0]) in ``--output-dir``, or such a ``.npy``
directly. Each output is one ``.h5`` file, with the positions (and optionally the velocities, v = dx / dD1) on the Lagrangian grid,
arrays (N, N, N, 3) in float32, and the mesh attributes and scale factor, written in parallel. ``jaxpower.load`` reads them back on any
device grid, ``h5py.File(filename)['positions']`` without jax. The timings and memory peaks are in a JSON file.

On Perlmutter, 2048^3 particles of AbacusSummit_base_c000_ph000 to z = 0.5 (10 steps to a = 0.4, 30 to z = 0.5) on 4 nodes,
with NCCL through the Slingshot libfabric plugin and the latency hiding scheduler of XLA, both necessary across nodes:

    salloc -N 4 -C "gpu&hbm80g" -q interactive -A <account> -t 00:30:00
    cat > nccl_env.sh << 'EOF'
    source cosmodesi_environment.sh main
    export LD_LIBRARY_PATH=/global/common/software/nersc9/nccl/2.24.3/plugin/lib:$LD_LIBRARY_PATH
    export NCCL_NET="AWS Libfabric" NCCL_SOCKET_IFNAME=hsn NCCL_NET_GDR_LEVEL=PHB FI_CXI_DISABLE_HOST_REGISTER=1 FI_CXI_RDZV_THRESHOLD=0
    export XLA_FLAGS="$XLA_FLAGS --xla_gpu_enable_latency_hiding_scheduler=true"
    EOF
    srun -N 4 -n 16 -c 32 --gpus-per-node 4 bash -c "source nccl_env.sh; python scripts/run_distributed.py \\
        --ic /dvs_ro/cfs/cdirs/desi/public/cosmosim/AbacusSummit/ic/AbacusSummit_base_c000_ph000/ic_dens_N2048.asdf \\
        --devices 4x4 --a 0.4 0.666667 --nsteps 10 30 --output-dir $PSCRATCH/jaxsim --name base_c000_ph000_pm2048"

``--devices`` defaults to slabs, 1 x (number of GPUs), on one node, where they are the fastest, and to the most square grid on several. ``--pp --pp-from 0.4`` makes the steps after a = 0.4 P3M ones.
"""

import os
import json
import time
import argparse
from pathlib import Path

# Leave room for the NCCL buffers
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '0.85')
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
if int(os.getenv('SLURM_NTASKS', '1')) > 1:
    jax.distributed.initialize()
from jax.experimental import multihost_utils

from jaxpower import MeshAttrs, RealMeshField, create_sharding_mesh, save
from jaxpower.mesh import scatter_array
from jaxsim import Background, PPAttrs, SimAttrs, nbody, unravel_grid


def log(*args):
    if jax.process_index() == 0:
        print(*args, flush=True)


def get_ic(filename, output_dir):
    """
    Return the linear density at a = 1, memory-mapped, and the box size (``None`` if not known).
    A published AbacusSummit ``.asdf`` density is converted once, by the first process, to a ``.npy`` in ``output_dir``.
    """
    filename = Path(filename)
    if filename.suffix != '.asdf':
        return np.load(filename, mmap_mode='r'), None
    import asdf
    converted = Path(output_dir) / '{}_{}_a1.npy'.format(filename.parent.name, filename.stem)
    with asdf.open(str(filename), lazy_load=True) as file:
        growth, boxsize = file['header']['GrowthTable'][0.0], file['header']['BoxSize']
        if jax.process_index() == 0 and not converted.exists():
            # The published blocks are compressed: any slice decompresses the whole block, so read it once (34 GB at 2048^3)
            density = np.asarray(file['data']['density'], dtype='f4')
            # Written under a temporary name, then renamed: an interrupted conversion is never read as complete
            tmp = converted.with_suffix('.tmp.npy')
            output = np.lib.format.open_memmap(tmp, mode='w+', dtype='f4', shape=density.shape)
            slab = 64
            for start in range(0, density.shape[0], slab):
                output[start:start + slab] = density[start:start + slab] * np.float32(growth)
            del density
            output.flush()
            del output
            tmp.rename(converted)
            log('converted {} (times growth {:.4f}) to {}'.format(filename, growth, converted))
    multihost_utils.sync_global_devices('linear density')
    return np.load(converted, mmap_mode='r'), boxsize


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ic', type=str, required=True, help='linear density: published AbacusSummit ic_dens_N<N>.asdf, or .npy at a = 1')
    parser.add_argument('--boxsize', type=float, default=None, help='box size, in Mpc/h; read from the .asdf header by default')
    parser.add_argument('--cosmology', type=int, default=0, help='AbacusSummit cosmology index')
    parser.add_argument('--devices', type=str, default=None, help="device grid 'PxxPy'; default slabs on one node, the most square grid on several")
    parser.add_argument('--a', type=float, nargs='+', default=[0.4, 1. / 1.5], help='scale factors ending each segment of steps')
    parser.add_argument('--nsteps', type=int, nargs='+', default=[10, 30], help='number of steps of each segment')
    parser.add_argument('--save', type=int, nargs='*', default=None, help='indices of the segments whose end is written; default the last one')
    parser.add_argument('--save-velocities', action='store_true', help='also write the velocities v = dx / dD1')
    parser.add_argument('--solver', type=str, default='bullfrog', choices=['bullfrog', 'fastpm'])
    parser.add_argument('--halo', type=int, default=32, help='distance, in cells, that the particles may move out of the block of their device')
    parser.add_argument('--sort-every', type=int, default=4, help='number of steps between two sorts of the particles by cell')
    parser.add_argument('--levels', type=int, default=0, help='two-mesh split: long range on a mesh 2^levels coarser, short range local')
    parser.add_argument('--rsplit', type=float, default=1.25, help='two-mesh split scale, in coarse cells')
    parser.add_argument('--pp', action='store_true', help='P3M: pair sum for the short range')
    parser.add_argument('--pp-from', type=float, default=0.4, help='scale factor from which the steps are P3M')
    parser.add_argument('--read-all', action='store_true', help='read and kick the three force components in one pass')
    parser.add_argument('--no-sync', action='store_true', help='no host synchronisation per step (overflow checked per segment, no per-step timings)')
    parser.add_argument('--output-dir', type=str, required=True, help='output directory')
    parser.add_argument('--name', type=str, default='jaxsim', help='prefix of the output files')
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if jax.process_index() == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    multihost_utils.sync_global_devices('output directory')
    assert len(args.a) == len(args.nsteps), 'give the number of steps of each segment'
    keep = [len(args.a) - 1] if args.save is None else args.save

    density, boxsize = get_ic(args.ic, output_dir)
    boxsize = args.boxsize or boxsize
    assert boxsize is not None, 'give --boxsize'
    mattrs = MeshAttrs(meshsize=density.shape, boxsize=boxsize, dtype='f4')
    simattrs = SimAttrs(mattrs=mattrs, resampler='tsc', compensate=True, halo_add=args.halo, low_memory=not args.read_all, backend='cuda',
                        pyramid=dict(levels=args.levels, rsplit=args.rsplit), pp=PPAttrs(a_start=args.pp_from) if args.pp else None)
    devices = None
    if args.devices is not None:
        devices = tuple(int(size) for size in args.devices.split('x'))
    elif int(os.getenv('SLURM_STEP_NUM_NODES', '1')) == 1:
        devices = (1, jax.device_count())
    sharding_mesh = create_sharding_mesh(devices, meshsize=mattrs.meshsize)
    devices = sharding_mesh.devices.shape
    log('{}: {:d}^3 particles in a {:.0f} Mpc/h box over {} GPUs ({:d} processes)'.format(args.name, density.shape[0], boxsize, devices, jax.process_count()))
    from cosmoprimo.fiducial import AbacusSummit
    background = Background(AbacusSummit(args.cosmology, engine='class'), mass='cb')  # AbacusSummit treats neutrinos as smooth

    t0 = time.time()
    # each process reads the blocks of its own devices from the memory-mapped density
    mesh = RealMeshField(scatter_array(density, sharding_mesh=sharding_mesh, mpiroot=None), attrs=mattrs)
    jax.block_until_ready(mesh)
    time_ic = time.time() - t0
    timings, filenames, save_times = [], [], []

    def callback(isnapshot, positions, velocities):
        t0 = time.time()
        state = {'positions': positions}
        if args.save_velocities:
            state['velocities'] = velocities
        filename = output_dir / '{}_a{:.4f}.h5'.format(args.name, args.a[isnapshot])
        with sharding_mesh:
            # On the Lagrangian grid, the particles are in the same order whatever the device grid
            save(filename, {name: unravel_grid(mattrs, value) for name, value in state.items()}, attrs=mattrs.__getstate__() | dict(a=args.a[isnapshot]))
        save_times.append(time.time() - t0)
        filenames.append(str(filename))
        log('saved {} in {:.1f} s'.format(filename, save_times[-1]))

    t0 = time.time()
    with sharding_mesh:
        nbody(mesh, background=background, a=args.a, nsteps=args.nsteps, solver=args.solver, simattrs=simattrs, sort_every=args.sort_every,
              snapshot_callback=callback, timings=None if args.no_sync else timings, keep=keep, sync_every_step=not args.no_sync)
    time_run = time.time() - t0  # writing the outputs included
    peak = max(device.memory_stats()['peak_bytes_in_use'] for device in jax.local_devices())
    peak = float(np.max(multihost_utils.process_allgather(np.array([peak], dtype='f8'))))
    step_times = np.array([duration for _, duration in timings]) if timings else np.full(sum(args.nsteps), np.nan)
    info = dict(name=args.name, ic=args.ic, meshsize=density.shape[0], boxsize=boxsize, devices=list(devices), nprocesses=jax.process_count(),
                a=args.a, nsteps=args.nsteps, solver=args.solver, halo=args.halo, sort_every=args.sort_every, levels=args.levels, rsplit=args.rsplit,
                pp=args.pp, pp_from=args.pp_from, read_all=args.read_all, xla_flags=os.getenv('XLA_FLAGS', ''),
                ic_blocks_s=time_ic, run_s=time_run, first_step_s=float(step_times[0]), step_median_s=float(np.median(step_times[1:])),
                steps_sum_s=float(step_times.sum()), peak_gb=peak / 1e9, peak_bytes_per_particle=peak * jax.device_count() / density.size, save_s=save_times, outputs=filenames)
    log(json.dumps(info))
    if jax.process_index() == 0:
        with open(output_dir / '{}_timings.json'.format(args.name), 'w') as file:
            json.dump(info, file, indent=1)


if __name__ == '__main__':
    main()
