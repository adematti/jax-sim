r"""
Compare 1LPT, 2LPT, 3LPT and BullFrog particle mesh to the AbacusSummit dark matter field.

All four start from the very AbacusSummit initial conditions --- same modes, same phases --- at
:math:`576^{3}`, and are compared to the field painted from the AbacusSummit particle subsample at
the same resolution, through the power spectrum, the transfer function
:math:`T = \sqrt{P / P_\mathrm{ref}}` and the cross-correlation coefficient
:math:`r = P_\times / \sqrt{P P_\mathrm{ref}}`.

The settings are the ones the accuracy study of ``claude_jaxsim`` settled on:

- **PCS** painting and reading of the particle mesh force, with the windows deconvolved. Anything
  narrower leaves the force noticeably aliased; PCS with compensation resolves the second order
  force to the per cent. LPT keeps the default cic instead: its particles are still on the grid, and
  cic reads a mesh *exactly* at its nodes, where pcs would only smooth the displacement.
- **oversampling 1.5**: the initial field is taken at :math:`576^{3}` and zero-padded in Fourier
  space up to a :math:`864^{3}` particle and force grid. The simulation is refined without being
  given any new initial information, which is what buys accuracy at fixed initial conditions.
- **20 BullFrog steps**, beyond which the field no longer moves at the accuracy the reference can
  resolve. BullFrog is exact at second order, so it starts at :math:`a = 0` with trivial initial
  conditions.

Meshes and particles are sharded over the devices, along the first two axes: each device owns a
slab of the mesh and, thanks to :func:`~jaxsim.generate_grid_positions`, the particles that start in
it. Particles leaving their slab are carried by the halo of the painting and reading, which must
therefore be at least as wide as the displacement --- hence ``--halo``. Four devices are what
:math:`864^{3}` third order LPT needs: it holds a dozen mesh-sized arrays at once.

Usage
-----
srun -n 4 --gpus-per-node=4 python scripts/compare_abacus.py --todo sims measure plot
srun -n 1 --gpus-per-node=4 python scripts/compare_abacus.py --todo reference

At :math:`864^{3}` the particle arrays are single precision, which is also what keeps their gather
indices 32-bit: ``JAX_ENABLE_X64=0 ... --dtype f4``.

The reference is painted from the AbacusSummit particle files, whose particles are in no particular
order and would not land in the slab of the device that read them: that step is single process.
"""

import os
# the third order sources hold a dozen mesh-sized arrays at once: the default fraction of the device
# leaves them short at 864^3
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '0.95')

import glob
import time
import logging
import argparse
from pathlib import Path

import numpy as np
from jax import config
config.update('jax_enable_x64', bool(int(os.getenv('JAX_ENABLE_X64', '1'))))
import jax
from jax import numpy as jnp
from jax.sharding import PartitionSpec as P

sharded = int(os.getenv('SLURM_NTASKS', '1')) > 1
if sharded:
    jax.distributed.initialize()

from jaxpower import (MeshAttrs, RealMeshField, ComplexMeshField, BinMesh2SpectrumPoles,
                      compute_mesh2_spectrum, create_sharding_mesh, setup_logging)

from jaxsim import Background, SimAttrs, lpt, nbody, paint


logger = logging.getLogger('compare_abacus')


def log(message):
    """Log on one process: the others are running the very same thing."""
    if jax.process_index() == 0:
        logger.info(message)

boxsize = 2000.
public_dir = Path('/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit')
output_dir = Path(os.getenv('SCRATCH')) / 'jax-sim/scripts'
# distributed transforms are jaxdecomp's, and they are not hermitian: on a single device the plain
# jax backend is used instead, which holds half-complex meshes rather than full complex ones
fft_backend = 'jaxdecomp' if sharded else 'jax'
# extra halo cells when painting and reading a sharded mesh: it must cover the distance particles
# have moved out of the slab they are stored in, which at z = 0.8 is a few tens of Mpc/h
halo = 16

# the coarsest AbacusSummit initial grid, at which the reference is painted
ic_meshsize = 576
# the resolution the comparison is made at, and from which the initial field is taken: the default
# is the reference's own. A coarser one is the interesting case, since it is what a bigger box at
# fixed cost means --- 144 in this 2 Gpc/h box is the 13.9 Mpc/h cell of an 8 Gpc/h box at 576^3
meshsize = ic_meshsize
# the settings the accuracy study settled on, see the module docstring
oversampling = 1.5
nsteps = 20
# the force of the particle mesh, whose particles have left the grid
pm_simattrs = SimAttrs(resampler='pcs', compensate=True, halo_add=halo if sharded else 0)
# LPT reads its displacement at the Lagrangian grid nodes themselves, where cic is exact
lpt_simattrs = SimAttrs(halo_add=halo if sharded else 0)
# painting the *analysis* field is a density estimate, not a force read back at the particles:
# tsc with interlacing is what measures a spectrum cleanly, and one window to deconvolve
paint_kw = dict(resampler='tsc', interlacing=3, compensate=True)


def get_sim_name(cosmo: int=0, phase: int=0):
    return f'AbacusSummit_base_c{cosmo:03d}_ph{phase:03d}'


def get_fn(name, meshsize=None, z=0.8, **kwargs):
    """Path of input data, or of cached outputs."""
    meshsize = globals()['meshsize'] if meshsize is None else meshsize
    sim = get_sim_name(**kwargs)
    if name == 'ic':
        return public_dir / 'ic' / sim / f'ic_dens_N{meshsize:d}.asdf'
    if name == 'particles':
        fns = [glob.glob(str(public_dir / sim / f'halos/z{z:.3f}/{t}_rv_A/{t}_rv_A_*.asdf')) for t in ['field', 'halo']]
        return sorted(sum(fns, []))
    return output_dir / f'{sim}_{name}_z{z:.3f}_N{meshsize:d}.npz'


def get_background(cosmo: int=0, mass: str='cb'):
    """
    :class:`jaxsim.Background` for the AbacusSummit cosmology.

    Growth is solved for cold dark matter and baryons only: AbacusSummit treats massive
    neutrinos as a smooth component (``Omega_Smooth`` in its header).
    """
    from cosmoprimo.fiducial import AbacusSummit
    return Background(AbacusSummit(cosmo), mass=mass)


def read_ic_mesh(meshsize=ic_meshsize, dtype='f8', **kwargs):
    r"""
    Return the AbacusSummit initial density field, linearly extrapolated to :math:`a = 1`.

    The file holds :math:`\delta_\mathrm{L}(z = 99)`; the header growth table (normalized to 1
    at :math:`z = 99`) scales it, here to :math:`z = 0`, which is jaxsim's convention.

    Sharded, each process reads only the slab its devices own --- the file is opened lazily and
    sliced --- rather than every process reading the whole grid and throwing away most of it.
    """
    import asdf
    fn = str(get_fn('ic', meshsize=meshsize, **kwargs))
    log(f'Reading {fn}.')
    attrs = MeshAttrs(meshsize=meshsize, boxsize=boxsize, boxcenter=0., dtype=dtype, fft_backend=fft_backend)
    with asdf.open(fn, lazy_load=True) as af:
        growth = af['header']['GrowthTable'][0.0]  # D(z = 0) / D(z = 99)
        data = af['data']['density']
        # cast after scaling: numpy would otherwise promote to double precision
        read = lambda index: (np.asarray(data[index], dtype=dtype) * growth).astype(dtype)
        if attrs.sharding_mesh.axis_names:
            sharding = jax.sharding.NamedSharding(attrs.sharding_mesh, P(*attrs.sharding_mesh.axis_names))
            value = jax.make_array_from_callback(tuple(attrs.meshsize), sharding, read)
        else:
            value = jnp.asarray(read(Ellipsis))
    return RealMeshField(value, attrs=attrs)


def resize_mesh(mesh, meshsize):
    """
    Return input mesh, resized to ``meshsize``, by truncating (or zero-padding) its Fourier modes.

    Contrary to a rebinning, this leaves the modes that are kept strictly unchanged: a padded mesh
    is the very same realization, refined without being given any new initial information.

    The transforms are the mesh's own, hence distributed when it is sharded --- and then the complex
    mesh holds every mode, jaxdecomp having no real transform, where a single device halves the last
    axis.
    """
    attrs = mesh.attrs
    meshsize = np.ones(len(attrs.meshsize), dtype='i4') * meshsize
    if np.all(meshsize == attrs.meshsize):
        return mesh
    value = mesh.r2c().value
    for axis, (new, old) in enumerate(zip(meshsize, attrs.meshsize)):
        if attrs.is_hermitian and axis == len(meshsize) - 1:  # half-complex axis
            value = jnp.take(value, np.arange(min(new, old) // 2 + 1), axis=axis)
            if new > old:
                pad = [(0, 0)] * value.ndim
                pad[axis] = (0, new // 2 + 1 - value.shape[axis])
                value = jnp.pad(value, pad)
        else:
            half = min(new, old) // 2
            low, high = jnp.take(value, np.arange(half), axis=axis), jnp.take(value, np.arange(-half, 0), axis=axis)
            if new > old:
                shape = list(value.shape)
                shape[axis] = new - 2 * half
                value = jnp.concatenate([low, jnp.zeros(shape, dtype=value.dtype), high], axis=axis)
            else:
                value = jnp.concatenate([low, high], axis=axis)
    # the transforms are unnormalized one way and by 1 / N the other, so a change of size rescales.
    # The factor is cast: `np.prod` returns an int64, hence a *strongly* typed float64 ratio, which
    # would promote a single-precision mesh's values while leaving its attributes at f4 --- the same
    # trap the growth factors are cast against in `jaxsim.lpt`. Harmless without x64, since the
    # double is downcast there, and silent with it until something reads a dtype from the attributes
    toret = ComplexMeshField(value, attrs=attrs.clone(meshsize=meshsize)).c2r()
    return toret * np.asarray(np.prod(meshsize) / np.prod(attrs.meshsize), dtype=attrs.rdtype)


def to_delta(mesh):
    """Return the density contrast of a painted mesh, in real space."""
    if isinstance(mesh, ComplexMeshField):
        mesh = mesh.c2r()
    return mesh / mesh.mean() - 1.


def paint_reference(z=0.8, dtype='f8', batch=None, **kwargs):
    """
    Paint the AbacusSummit dark matter field, from the A particle subsample (3% of 6912^3 particles).

    Particles are read file by file (~70 GB in total) and accumulated in Fourier space,
    so that interlacing and the window deconvolution apply to the sum.
    """
    from abacusnbody.data import read_abacus

    attrs = MeshAttrs(meshsize=ic_meshsize, boxsize=boxsize, boxcenter=0., dtype=dtype, fft_backend=fft_backend)
    fns = get_fn('particles', z=z, **kwargs)
    if batch is not None:
        fns = fns[batch[0]:batch[1]]
    logger.info(f'Painting {len(fns):d} particle files at meshsize {ic_meshsize:d}.')
    mesh, size = attrs.create(kind='complex', fill=0.), 0
    for ifn, fn in enumerate(fns):
        t0 = time.time()
        positions = jnp.asarray(np.asarray(read_abacus.read_asdf(fn, load=['pos'])['pos']), dtype=attrs.rdtype)
        size += positions.shape[0]
        mesh += paint(positions, attrs, out='complex', **paint_kw)
        jax.block_until_ready(mesh.value)
        del positions
        logger.info(f'File {ifn + 1:d}/{len(fns):d}: {size:d} particles in {time.time() - t0:.1f} s.')
    return mesh, size


def get_sims():
    """The four simulations to compare, as a dictionary of name: configuration."""
    toret = {f'{order:d}lpt': dict(kind='lpt', order=order) for order in [1, 2, 3]}
    toret['pm'] = dict(kind='pm', nsteps=nsteps)
    return toret


def run_sim(name, config, z=0.8, dtype='f8', save=True):
    """Run one simulation from the AbacusSummit initial conditions, and paint it."""
    a = 1. / (1. + z)
    background = get_background()
    # the initial field, truncated to the resolution compared at, then zero-padded up to the
    # particle grid: the run is refined without being given any new initial information
    mesh = resize_mesh(read_ic_mesh(dtype=dtype), meshsize)
    mesh = resize_mesh(mesh, int(round(meshsize * oversampling)))
    log(f'{name}: initial mesh {mesh.shape}, sigma(delta_lin, a = 1) = {mesh.std():.4f}')

    t0 = time.time()
    if config['kind'] == 'lpt':
        positions = lpt(mesh, background=background, a=a, order=config['order'], with_velocity=False, simattrs=lpt_simattrs)[0]
    else:  # BullFrog, exact at second order, hence started from a = 0
        positions = nbody(mesh, background=background, a=a, a_init=0., nsteps=config['nsteps'],
                          solver='bullfrog', simattrs=pm_simattrs)[0]
    del mesh
    jax.block_until_ready(positions)
    log(f'{name}: ran in {time.time() - t0:.1f} s.')

    # painted back at the resolution the comparison is made at
    attrs = MeshAttrs(meshsize=meshsize, boxsize=boxsize, boxcenter=0., dtype=dtype, fft_backend=fft_backend)
    mesh = to_delta(paint(positions, attrs, halo_add=halo if sharded else 0, **paint_kw))
    del positions
    log(f'{name}: done in {time.time() - t0:.1f} s, sigma(delta) = {mesh.std():.4f}.')
    if save:
        fn = get_fn(name, z=z)
        fn.parent.mkdir(parents=True, exist_ok=True)
        mesh.save(fn)
        log(f'Saved {fn}.')
    return mesh


def load_mesh(name, z=0.8, dtype='f8', meshsize=None):
    """Load a painted field, in the requested precision and with the same FFT convention for all."""
    mesh = RealMeshField.load(get_fn(name, z=z, meshsize=meshsize))
    return RealMeshField(mesh.value.astype(dtype), attrs=mesh.attrs.clone(dtype=dtype, fft_backend=fft_backend))


def measure(names, z=0.8, kstep=0.005, los='z', dtype='f8'):
    """Power spectrum of each field, and its cross-spectrum with the AbacusSummit one."""
    # the reference is painted once, at its own resolution, and low-passed to the analysis one
    ref = resize_mesh(load_mesh('reference', z=z, dtype=dtype, meshsize=ic_meshsize), meshsize)
    bin = BinMesh2SpectrumPoles(ref.attrs, edges={'step': kstep}, ells=0)
    refk = ref.r2c()
    del ref
    spectrum = lambda *meshes: np.asarray(compute_mesh2_spectrum(*meshes, bin=bin, los=los).get(0).value().real)
    results = {'k': np.asarray(bin.xavg), 'pk_ref': spectrum(refk)}
    for name in names:
        t0 = time.time()
        meshk = load_mesh(name, z=z, dtype=dtype).r2c()
        results[name] = {'pk': spectrum(meshk), 'pk_cross': spectrum(meshk, refk)}
        del meshk
        log(f'Measured {name} in {time.time() - t0:.1f} s.')
    return results


# the reference is a subsample of AbacusSummit: 9.90685e9 particles, exactly 3% of 6912^3
shotnoise = boxsize**3 / 9.90685e9


def error(pk, pk_cross, pk_ref, shot=shotnoise):
    r"""
    :math:`T`, :math:`r`, and :math:`E = \langle |\delta - \delta_\mathrm{true}|^2 \rangle / P_\mathrm{true}`.

    ``shot`` is subtracted from the *reference* power alone. The subsample's discreteness is
    uncorrelated with everything the simulation knows, so it inflates :math:`P_\mathrm{ref}` but not
    the cross spectrum. That subtraction is what makes :math:`E` the error against the *true* field:
    literally :math:`\langle |\delta - \delta_\mathrm{ref}|^2 \rangle = P + P_\mathrm{ref} - 2 P_\times`
    is :math:`1/n` for a perfect simulation, not zero --- no simulation reproduces the reference's
    own noise --- whereas the corrected one vanishes, consistently with :math:`T = r = 1`.
    """
    pk_ref = pk_ref - shot
    T, r = np.sqrt(pk / pk_ref), pk_cross / np.sqrt(pk * pk_ref)
    return T**2 - 2. * r * T + 1., r, T


def plot(results, fn=None, z=0.8, dpi=200):
    """Three panels against AbacusSummit: the error, the correlation, the amplitude."""
    from matplotlib import pyplot as plt

    labels = {'1lpt': "1LPT (Zel'dovich)", '2lpt': '2LPT', '3lpt': '3LPT', 'pm': f'BullFrog, {nsteps:d} steps'}
    colors = {'1lpt': 'C0', '2lpt': 'C1', '3lpt': 'C2', 'pm': 'C3'}
    k, pk_ref = results['k'], results['pk_ref']
    names = [name for name in labels if name in results]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    for name in names:
        E, r, T = error(results[name]['pk'], results[name]['pk_cross'], pk_ref)
        style = dict(color=colors[name], lw=1.6, label=labels[name])
        for ax, value in zip(axes, [E, r, T]):
            ax.plot(k, value, **style)

    axes[0].set_yscale('log')
    axes[0].set_ylim(1e-5, 1e-1)
    axes[0].set_ylabel(r'$E = \langle |\delta - \delta_\mathrm{true}|^2 \rangle / P_\mathrm{true}$')
    axes[0].set_title('error', fontsize=11)
    axes[0].legend(fontsize=9, loc='lower right')
    axes[1].set_ylabel(r'$r = P_\times / \sqrt{P P_\mathrm{true}}$')
    axes[1].set_ylim(0.95, 1.0005)
    axes[1].set_title('correlation', fontsize=11)
    axes[2].set_ylabel(r'$T = \sqrt{P / P_\mathrm{true}}$')
    axes[2].set_ylim(0.8, 1.03)
    axes[2].axhline(1., color='k', lw=0.8, alpha=0.3)
    axes[2].set_title('amplitude', fontsize=11)
    for ax in axes:  # linear in k, as the error is what the small scales cost
        ax.set_xlim(0., 0.9)
        ax.set_xlabel(r'$k$ [$h/\mathrm{Mpc}$]')
        ax.grid(True, alpha=0.25, which='both')
    axes[0].text(0.03, 0.965, r'$P_\mathrm{true} = P_\mathrm{ref} - 1/n$, ' +
                 r'$\langle |\delta - \delta_\mathrm{true}|^2 \rangle = \langle |\delta - \delta_\mathrm{ref}|^2 \rangle - 1/n$',
                 transform=axes[0].transAxes, fontsize=8.5, va='top')
    fig.suptitle(rf'AbacusSummit initial conditions at ${meshsize:d}^3$ ({boxsize / meshsize:.1f} Mpc/$h$ cells), '
                 rf'evolved at ${int(round(meshsize * oversampling)):d}^3$, at $z = {z:.1f}$', fontsize=12)
    fig.tight_layout()
    if fn is not None:
        Path(fn).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(fn, dpi=dpi, bbox_inches='tight')
        fig.savefig(str(fn).replace('.png', '.pdf'), bbox_inches='tight')
        log(f'Saved {fn} (and .pdf).')
    return fig


if __name__ == '__main__':

    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--todo', type=str, nargs='*', default=['plot'], choices=['reference', 'sims', 'measure', 'plot'])
    parser.add_argument('--z', type=float, default=0.8, help='redshift of the comparison')
    parser.add_argument('--names', type=str, nargs='*', default=None, help='subset of simulations to run / measure')
    parser.add_argument('--batch', type=int, nargs=2, default=None, help='range of particle files to paint, for the reference')
    parser.add_argument('--meshsize', type=int, default=None, help='resolution the comparison is made at')
    parser.add_argument('--oversampling', type=float, default=None, help='evolution grid, in units of the initial one')
    parser.add_argument('--nsteps', type=int, default=None, help='number of BullFrog steps')
    parser.add_argument('--dtype', type=str, default='f8')
    parser.add_argument('--output', type=str, default=None, help='output figure')
    args = parser.parse_args()
    if args.meshsize is not None:
        meshsize = args.meshsize
    if args.oversampling is not None:
        oversampling = args.oversampling
    if args.nsteps is not None:
        nsteps = args.nsteps

    sims = get_sims()
    names = args.names if args.names is not None else list(sims)
    results_fn = output_dir / f'compare_abacus_z{args.z:.3f}.npy'

    if 'reference' in args.todo:
        # the particle files are in no particular order, so their particles would not land in the
        # slab of the device that read them: this one runs on a single process
        assert not sharded, 'the reference is painted on a single process, run it with srun -n 1'
        mesh, size = paint_reference(z=args.z, dtype=args.dtype, batch=args.batch)
        mesh = to_delta(mesh)
        log(f'Reference: {size:d} particles, sigma(delta) = {mesh.std():.4f}.')
        fn = get_fn('reference', z=args.z)
        fn.parent.mkdir(parents=True, exist_ok=True)
        mesh.save(fn)
        log(f'Saved {fn}.')

    def run(todo):
        """Everything that touches a mesh, so that it happens inside the sharding context."""
        if 'sims' in todo:
            for name in names:
                run_sim(name, sims[name], z=args.z, dtype=args.dtype)
                jax.clear_caches()
        if 'measure' in todo:
            results = measure(names, z=args.z, dtype=args.dtype)
            if jax.process_index() == 0:
                np.save(results_fn, results, allow_pickle=True)
                log(f'Saved {results_fn}.')

    if sharded:
        with create_sharding_mesh() as sharding_mesh:
            run(args.todo)
    else:
        run(args.todo)

    if 'plot' in args.todo and jax.process_index() == 0:
        fn = args.output or output_dir / f'compare_abacus_z{args.z:.3f}.png'
        plot(np.load(results_fn, allow_pickle=True)[()], fn=fn, z=args.z)
