r"""
Production configurations, and the training and generation of a benchmark.

Usage, on a GPU node::

    python -m jaxsim.tracer_pat.pipeline train-counts --config LRG_z0p500 --outdir ...
    python -m jaxsim.tracer_pat.pipeline train-flows --config LRG_z0p500 --outdir ...
    python -m jaxsim.tracer_pat.pipeline generate --config LRG_z0p500 --outdir ... --seeds 1 2 3 4
"""

import os
import time
import pickle
import logging
import argparse
from pathlib import Path

import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx


from . import conventions


logger = logging.getLogger('tracer')


def _counts(nmax, nfree, nspline, kmax):
    return dict(nmax=nmax, nfree=nfree, nspline=nspline, kmax=kmax)


# tracers (species order), snapshot redshift, slots per cell, surround capacity, count basis of each species
configs = {
    'BGS_z0p300': dict(tracers=('BGS',), z=0.3, nobmax=136, surround=200, counts=[_counts(136, 10, 14, 90)]),
    'LRG_z0p500': dict(tracers=('LRG',), z=0.5, nobmax=104, surround=168, counts=[_counts(104, 10, 12, 60)]),
    'LRG_z0p725': dict(tracers=('LRG',), z=0.725, nobmax=104, surround=168, counts=[_counts(104, 10, 12, 60)]),
    'ELG_z1p175': dict(tracers=('ELG',), z=1.175, nobmax=64, surround=128, counts=[_counts(64, 10, 12, 48)]),
    'ELG_QSO_z1p475': dict(tracers=('ELG', 'QSO'), z=1.475, nobmax=240, surround=340,
                           counts=[_counts(64, 10, 12, 48), _counts(216, 10, 16, 120)]),
    'LRG_ELG_QSO_z0p950': dict(tracers=('LRG', 'ELG', 'QSO'), z=0.95, nobmax=248, surround=384,
                               counts=[_counts(104, 10, 14, 60), _counts(64, 10, 12, 48), _counts(136, 10, 14, 85)]),
}

stage0_dir = Path(os.getenv('SCRATCH', '.')) / 'claude' / 'jaxsim_tracer' / 'stage0'
pat_cache_dir = Path('/pscratch/sd/p/pmcdonal/Caches')


def dark_matter_counts(z, seed, source='nbody'):
    """
    NGP particle counts and velocity sums of the PM run of phase ``seed`` on the 576^3 grid. ``source='nbody'`` runs it
    (and caches it), ``'pat'`` reads the grids cached by anotherpipe's production runs.
    """
    from .catalogs import ztag
    if source == 'pat':
        tag = '{:03d}_z{}'.format(seed, ztag(z))
        return np.load(pat_cache_dir / 'jscount576_{}.npy'.format(tag)), np.load(pat_cache_dir / 'jsvcount576_{}.npy'.format(tag))
    fns = [stage0_dir / '{}_{:03d}_z{}.npy'.format(name, seed, ztag(z)) for name in ('count', 'vcount')]
    if all(fn.exists() for fn in fns):
        return tuple(np.load(fn) for fn in fns)
    from .fields import run_nbody, paint_counts
    t0 = time.time()
    positions, velocities = run_nbody(z, seed)
    count, vcount = paint_counts(positions.reshape(-1, 3), velocities.reshape(-1, 3))
    del positions, velocities
    count, vcount = np.asarray(count), np.asarray(vcount)
    stage0_dir.mkdir(parents=True, exist_ok=True)
    for fn, value in zip(fns, (count, vcount)):
        np.save(fn, value)
    logger.info('PM run of phase {:d} at z = {:.3f} in {:.1f} s'.format(seed, z, time.time() - t0))
    return count, vcount


def prepare_box(config, seed, truth=True, source='nbody'):
    """Dark matter fields of phase ``seed``, and with ``truth`` the AbacusSummit catalog on the cell grid."""
    from .fields import DarkMatterFields
    from .catalogs import read_truth, read_truth_pat, CellCatalog, cell_counts
    from .conventions import fixed
    config = configs[config] if isinstance(config, str) else config
    fields = DarkMatterFields(*dark_matter_counts(config['z'], seed, source=source))
    catalog = None
    if truth:
        positions, velocities, species = [], [], []
        for itracer, tracer in enumerate(config['tracers']):
            # with anotherpipe's grids, also his catalog order (that of his truth slots); fixed: the file order
            p, v = (read_truth_pat if source == 'pat' and not fixed('order') else read_truth)(tracer, config['z'], seed)
            positions.append(p); velocities.append(v); species.append(np.full(len(p), itracer, dtype='i4'))
        positions, species = np.concatenate(positions), np.concatenate(species)
        catalog = CellCatalog.from_galaxies(positions, np.concatenate(velocities), species)
        # anotherpipe's Stage 1 truth counts (and bias fits) assign galaxies to cells slightly differently; fixed: the same
        catalog.ns1 = catalog.ns.copy() if fixed('assignment') else cell_counts(positions, species, nspecies=len(config['tracers']))
    return fields, catalog


def _save(fn, obj):
    with open(fn, 'wb') as file:
        pickle.dump(jax.tree.map(np.asarray, obj), file)


def _load(fn):
    with open(fn, 'rb') as file:
        return pickle.load(file)


def _pure(module):
    return jax.tree.map(np.asarray, nnx.state(module).to_pure_dict())


def _restore(module, pure):
    state = nnx.state(module)
    nnx.replace_by_pure_dict(state, pure)
    nnx.update(module, state)
    return module


def stage1_inputs(fields, bias, meanstd):
    """
    Predicted counts ``(144^3, M)`` and features ``(144^3, F)`` of the count model, at anotherpipe's precision: his
    ``dgm`` grid is float16 (his ``dgmfeatures`` stencil), as are his cached features.
    """
    from . import counts
    from .conventions import fixed
    dgm = fields.bias_model(*bias, extended=True)
    if not fixed('float32'):
        dgm = dgm.astype('f2').astype('f4')
    x = counts.count_features(fields, dgm, meanstd)
    if not fixed('float32'):
        x = x.astype('f2')
    return np.asarray(x), np.asarray(dgm).reshape(-1, dgm.shape[-1])


def train_counts(config, outdir, train_seed=0, val_seed=1, source='nbody', nepochs=120, nepochs_heads=45):
    """
    Fit the bias models and train the Stage 1 count model, as anotherpipe: bias models (15 operators for Stage 1, 8 for
    Stage 2) fitted on the training and validation boxes together (fixed: the training box only), feature
    standardization from the training box.
    """
    from .fields import fit_bias_model
    from .conventions import fixed
    from . import counts
    cfg = configs[config]
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    boxes = {seed: prepare_box(cfg, seed, source=source) for seed in (train_seed, val_seed)}
    fl, ns = [f for f, c in boxes.values()], [c.ns1 for f, c in boxes.values()]
    if fixed('bias'):
        fl, ns = fl[:1], ns[:1]
    bias = {'counts': fit_bias_model(fl, ns, extended=True), 'flows': fit_bias_model(fl, ns)}
    fields, catalog = boxes[train_seed]
    meanstd = counts.count_meanstd(fields, fields.bias_model(*bias['counts'], extended=True))
    data = {}
    for seed, (f, c) in boxes.items():
        x, dgm = stage1_inputs(f, bias['counts'], meanstd)
        data[seed] = dict(x=x, dgm=dgm, ns=c.ns1.reshape(-1, c.nspecies))
    bases = [counts.count_basis(**c) for c in cfg['counts']]
    t0 = time.time()
    model = counts.train_counts(data[train_seed], data[val_seed], bases, nepochs=nepochs, nepochs_heads=nepochs_heads, logger=logger)
    logger.info('Trained the count model in {:.1f} s'.format(time.time() - t0))
    heads = [[None if h is None else _pure(h) for h in hh] for hh in model.heads[1:]]
    _save(outdir / 'counts.pkl', dict(base=_pure(model.base), heads=heads, bias=bias, meanstd=meanstd, stats=model.base.stats))


def load_counts(config, outdir):
    from . import counts
    cfg = configs[config]
    saved = _load(Path(outdir) / 'counts.pkl')
    bases = [counts.count_basis(**c) for c in cfg['counts']]
    nfeatures = 7 * len(bases) + 35
    stats = saved['stats']
    base = _restore(counts.BaseCounts(nfeatures, bases, (stats['dgm_mean'], stats['dgm_std']), stats['ns_std']), saved['base'])
    heads = [[None] + [base.same_cell[m - 1] for m in range(1, len(bases))]]
    for hh in saved['heads']:
        row = []
        for m, pure in enumerate(hh):
            din = pure['mlp']['layers'][0]['kernel'].shape[0]
            row.append(_restore(counts.Residual(din, bases[m]), pure))
        heads.append(row)
    return counts.OctantCounts(base, heads), saved


def _flow_model(cfg, nfeatures):
    """The Stage 2 model, with anotherpipe's initial weights (see :mod:`jaxsim.tracer_pat.compat`)."""
    from .model import SubgridFlow
    from . import compat
    model = SubgridFlow(nfeatures, cfg['nobmax'], nspecies=len(cfg['tracers']), seed=0)
    compat.load_trees(model, compat.init_trees(compat.network_dims(model), seed=0))
    return model


# anotherpipe's Stage 2 schedule (epochs, peak learning rate) per octant, the same for both phases
flow_schedule = {7: (4, 8e-4), 3: (4, 8e-4)}
flow_schedule_default = (2, 4e-4)


# anotherpipe's production Stage 2 training: two independent chains (two processes, his driver's --octants 7,6,5,4 and
# --octants 3,2,1,0, run in parallel: his checkpoints of octants 7 and 3, 6 and 2, ... are written within seconds), each
# from his initial weights; within a chain each octant continues from the previous one (octant 0 from a copy of octant 1)
flow_chains = ((7, 6, 5, 4), (3, 2, 1, 0))


def train_flows(config, outdir, octants=None, train_seed=0, source='nbody', nbatches=432):
    """
    Train the Stage 2 model, as anotherpipe: the chains of :data:`flow_chains` (or the single chain ``octants``), each
    starting from his initial weights, each octant continuing from the previous one of its chain, with
    :data:`flow_schedule`.
    """
    from .octants import OctantData, compute_meanstd
    from .model import train_octant
    cfg = configs[config]
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    saved = _load(outdir / 'counts.pkl')
    fields, catalog = prepare_box(cfg, train_seed, source=source)
    dgm = fields.bias_model(*saved['bias']['flows'])
    # anotherpipe's Stage 2 masks and standardization use his Stage 1 truth counts; the slots, the catalog's assignment
    ns = jnp.asarray(catalog.ns1)
    meanstd = compute_meanstd(fields, dgm, ns)
    _save(outdir / 'flows_meanstd.pkl', meanstd)
    data = OctantData(fields, dgm, ns, catalog, meanstd, cfg['nobmax'], cfg['surround'])
    for chain in (flow_chains if octants is None else (tuple(octants),)):
        model = _flow_model(cfg, sum(int(np.prod(v)) for v in _feature_shapes(len(cfg['tracers']))))
        for ioctant in chain:
            epochs, lr = flow_schedule.get(ioctant, flow_schedule_default)
            t0 = time.time()
            train_octant(model, data, ioctant, epochs=epochs, learning_rate=lr, nbatches=nbatches)
            _save(outdir / 'flows_octant{:d}.pkl'.format(ioctant), _pure(model))
            logger.info('Trained octant {:d} in {:.1f} s'.format(ioctant, time.time() - t0))


def _feature_shapes(nspecies):
    M = nspecies
    return [(27 * M,), (64,), (26 * M,), (8,), (48,), (48,), (24,), (M,), (81,), (24,)]


def generate(config, outdir, seed, source='nbody', counts_source='model', velocity_positions=None, tag=''):
    """Generate phase ``seed``: Stage 1 counts, then the Stage 2 galaxies; saved in ``gencatalog_seed{seed:03d}.npz``."""
    from .catalogs import CellCatalog
    from .octants import OctantData
    from .model import generate_box
    from . import counts as counts_module
    cfg = configs[config]
    outdir = Path(outdir)
    counts, saved = load_counts(config, outdir)
    fields, truth = prepare_box(cfg, seed, truth=counts_source == 'truth', source=source)
    t0 = time.time()
    if counts_source == 'truth':
        ns = truth.ns1
    else:
        x, dgm1 = stage1_inputs(fields, saved['bias']['counts'], saved['meanstd'])
        ns = counts.sample(x.astype('f4'), dgm1, seed=5000 + seed, maxtotal=cfg['nobmax'])
    logger.info('Counts of phase {:d} in {:.1f} s: {}'.format(seed, time.time() - t0, ns.reshape(-1, ns.shape[-1]).mean(axis=0)))
    dgm = fields.bias_model(*saved['bias']['flows'])
    meanstd = _load(outdir / 'flows_meanstd.pkl')
    data = OctantData(fields, dgm, ns, CellCatalog.empty(ns), meanstd, cfg['nobmax'], cfg['surround'])
    model = _flow_model(cfg, sum(int(np.prod(v)) for v in _feature_shapes(len(cfg['tracers']))))
    states = [_load(outdir / 'flows_octant{:d}.pkl'.format(ioctant)) for ioctant in range(8)]
    t0 = time.time()
    catalog = generate_box(states, model, data, seed, velocity_positions=velocity_positions)
    logger.info('Generated phase {:d} in {:.1f} s'.format(seed, time.time() - t0))
    galaxies = catalog.export()
    np.savez(outdir / 'gencatalog_{}{}_seed{:03d}.npz'.format(counts_source, tag, seed), **{tracer: g for tracer, g in zip(cfg['tracers'], galaxies)})
    return galaxies


def main():
    from jax import config as jconfig
    jconfig.update('jax_enable_x64', False)
    # as anotherpipe's drivers (Stage 1 and Stage 2): matrix products near float32 on GPUs (3-pass bfloat16), not TF32
    jconfig.update('jax_default_matmul_precision', 'high')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('todo', choices=['train-counts', 'train-flows', 'generate'])
    parser.add_argument('--config', choices=list(configs), required=True)
    parser.add_argument('--outdir', required=True)
    parser.add_argument('--octants', type=int, nargs='+', default=None)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1])
    parser.add_argument('--source', choices=['nbody', 'pat'], default='nbody')
    parser.add_argument('--counts', choices=['model', 'truth'], default='model')
    parser.add_argument('--nbatches', type=int, default=432)
    parser.add_argument('--nepochs-counts', type=int, nargs=2, default=(120, 45))
    parser.add_argument('--velocity-positions', choices=['final', 'blend', 'cross', 'pre'], default=None, help="velocity flow at: 'blend', anotherpipe's rule (default); 'final', the CNF output; 'cross', see SubgridFlow.generate (default with --fixes velocity)")
    parser.add_argument('--fixes', nargs='+', default=['none'], help="bugs of anotherpipe to fix: 'all', 'none' (default) or some of {}".format(', '.join(conventions.ALL)))
    parser.add_argument('--tag', default='', help='appended to the generated catalog name')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(name)s %(message)s')
    logger.info('Fixed bugs of anotherpipe: {}'.format(sorted(conventions.set_fixes(args.fixes)) or 'none'))
    if args.todo == 'train-counts':
        train_counts(args.config, args.outdir, source=args.source, nepochs=args.nepochs_counts[0], nepochs_heads=args.nepochs_counts[1])
    elif args.todo == 'train-flows':
        train_flows(args.config, args.outdir, **({'octants': args.octants} if args.octants else {}), source=args.source, nbatches=args.nbatches)
    else:
        for seed in args.seeds:
            generate(args.config, args.outdir, seed, source=args.source, counts_source=args.counts,
                     velocity_positions=args.velocity_positions, tag=args.tag)


if __name__ == '__main__':
    main()
