r"""
Production configurations, and the training and generation of a benchmark.

Usage, on a GPU node::

    python -m jaxsim.tracer.pipeline train-counts --config LRG_z0p500 --outdir ...
    python -m jaxsim.tracer.pipeline train-flows --config LRG_z0p500 --outdir ...
    python -m jaxsim.tracer.pipeline generate --config LRG_z0p500 --outdir ... --seeds 1 2 3 4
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
# PM grids cached by anotherpipe's production runs (P. McDonald), for comparisons of Stages 1 and 2 at equal inputs
anotherpipe_cache_dir = Path('/pscratch/sd/p/pmcdonal/Caches')


def dark_matter_counts(z, seed, source='nbody'):
    """
    NGP particle counts and velocity sums of the PM run of phase ``seed`` on the 576^3 grid. ``source='nbody'`` runs it
    (and caches it), ``'anotherpipe'`` reads the grids cached by anotherpipe's production runs.
    """
    from .catalogs import ztag
    if source == 'anotherpipe':
        tag = '{:03d}_z{}'.format(seed, ztag(z))
        return tuple(np.load(anotherpipe_cache_dir / '{}576_{}.npy'.format(name, tag)) for name in ('jscount', 'jsvcount'))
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
    from .catalogs import read_truth, CellCatalog
    config = configs[config] if isinstance(config, str) else config
    fields = DarkMatterFields(*dark_matter_counts(config['z'], seed, source=source))
    catalog = None
    if truth:
        positions, velocities, species = [], [], []
        for itracer, tracer in enumerate(config['tracers']):
            p, v = read_truth(tracer, config['z'], seed)
            positions.append(p); velocities.append(v); species.append(np.full(len(p), itracer, dtype='i4'))
        positions, species = np.concatenate(positions), np.concatenate(species)
        catalog = CellCatalog.from_galaxies(positions, np.concatenate(velocities), species)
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
    """Predicted counts ``(144^3, M)`` and features ``(144^3, F)`` of the count model."""
    from . import counts
    dgm = fields.bias_model(*bias, extended=True)
    x = counts.count_features(fields, dgm, meanstd)
    return np.asarray(x), np.asarray(dgm).reshape(-1, dgm.shape[-1])


def train_counts(config, outdir, train_seed=0, val_seed=1, source='nbody', nepochs=120, nepochs_heads=45):
    """
    Fit the bias models and train the Stage 1 count model: bias models (15 operators for Stage 1, 8 for Stage 2) and
    feature standardization from the training box, the count model selected on the validation box.
    """
    from .fields import fit_bias_model
    from . import counts
    cfg = configs[config]
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    boxes = {seed: prepare_box(cfg, seed, source=source) for seed in (train_seed, val_seed)}
    fields, catalog = boxes[train_seed]
    bias = {'counts': fit_bias_model(fields, catalog.ns, extended=True), 'flows': fit_bias_model(fields, catalog.ns)}
    meanstd = counts.count_meanstd(fields, fields.bias_model(*bias['counts'], extended=True))
    data = {}
    for seed, (f, c) in boxes.items():
        x, dgm = stage1_inputs(f, bias['counts'], meanstd)
        data[seed] = dict(x=x, dgm=dgm, ns=c.ns.reshape(-1, c.nspecies))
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


def _flow_model(cfg, nfeatures, options=None):
    """The Stage 2 model, initialized as anotherpipe's (the same distributions, see :mod:`jaxsim.tracer.compat`)."""
    from .model import SubgridFlow
    from . import compat
    model = SubgridFlow(nfeatures, cfg['nobmax'], nspecies=len(cfg['tracers']), seed=0, **(options or {}))
    compat.load_trees(model, compat.init_trees(compat.network_dims(model), seed=0))
    return model


# Stage 2 schedule (epochs, peak learning rate) per octant, the same for both phases (anotherpipe's)
flow_schedule = {7: (4, 8e-4), 3: (4, 8e-4)}
flow_schedule_default = (2, 4e-4)


# Stage 2 training in one chain from fresh initial weights, each octant continuing from the previous one, octant 7 trained
# again last (warm, 2 epochs): its weights also generate the refinement sweeps, which need the best-trained model
# conditioned on all 26 neighbours. (anotherpipe's production: two independent chains, 7 6 5 4 and 3 2 1 0; with them and
# one sweep, LRG z = 0.5 P0 / P2 / P4 RMS 0.63 / 0.80 / 1.22%, against 0.59 / 0.52 / 0.87% with this chain.)
flow_chains = ((7, 6, 5, 4, 3, 2, 1, 0, 7),)


def train_flows(config, outdir, octants=None, train_seed=0, source='nbody', nbatches=432, fm_epochs_factor=1, options=None):
    """
    Train the Stage 2 model: the chains of :data:`flow_chains` (or the single chain ``octants``), each starting from
    fresh initial weights, each octant continuing from the previous one of its chain, with :data:`flow_schedule`; the flow
    matching of the CNF for ``fm_epochs_factor`` times the epochs.
    """
    from .octants import OctantData, compute_meanstd
    from .model import train_octant
    cfg = configs[config]
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    saved = _load(outdir / 'counts.pkl')
    fields, catalog = prepare_box(cfg, train_seed, source=source)
    dgm = fields.bias_model(*saved['bias']['flows'])
    ns = jnp.asarray(catalog.ns)
    meanstd = compute_meanstd(fields, dgm, ns)
    _save(outdir / 'flows_meanstd.pkl', meanstd)
    # model options (keyword arguments of SubgridFlow), read back by generate
    options = dict(options or {})
    _save(outdir / 'flows_options.pkl', options)
    data = OctantData(fields, dgm, ns, catalog, meanstd, cfg['nobmax'], cfg['surround'])
    for chain in (flow_chains if octants is None else (tuple(octants),)):
        model = _flow_model(cfg, sum(int(np.prod(v)) for v in _feature_shapes(len(cfg['tracers']))), options)
        seen = set()
        for ioctant in chain:
            # an octant trained again later in its chain (e.g. 7 6 5 4 7, for the refinement sweeps) warm-starts
            epochs, lr = flow_schedule_default if ioctant in seen else flow_schedule.get(ioctant, flow_schedule_default)
            seen.add(ioctant)
            t0 = time.time()
            train_octant(model, data, ioctant, epochs=epochs, learning_rate=lr, nbatches=nbatches, fm_epochs=int(round(fm_epochs_factor * epochs)))
            _save(outdir / 'flows_octant{:d}.pkl'.format(ioctant), _pure(model))
            logger.info('Trained octant {:d} in {:.1f} s'.format(ioctant, time.time() - t0))


def _feature_shapes(nspecies):
    M = nspecies
    return [(27 * M,), (64,), (26 * M,), (8,), (48,), (48,), (24,), (M,), (81,), (24,)]


def generate(config, outdir, seed, source='nbody', counts_source='model', velocity_positions='cross', tag='', cnf_steps=None,
             true_surround=False, sweeps=1, save_first_pass=False):
    """
    Generate phase ``seed``: Stage 1 counts, then the Stage 2 galaxies; saved in ``gencatalog_{counts_source}{tag}_seed{seed:03d}.npz``.
    ``cnf_steps``: number of RK4 steps of the CNF integration, if not the model's. ``true_surround`` (with the true counts):
    each octant conditioned on the true galaxies of the neighbouring cells, as in training (a diagnostic). ``sweeps``:
    refinement sweeps, see :func:`~jaxsim.tracer.model.generate_box`; with ``save_first_pass``, the catalog before them is also
    saved, in ``gencatalog_{counts_source}{tag}first_seed{seed:03d}.npz``.
    """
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
        ns = truth.ns
    else:
        x, dgm1 = stage1_inputs(fields, saved['bias']['counts'], saved['meanstd'])
        ns = counts.sample(x.astype('f4'), dgm1, seed=5000 + seed, maxtotal=cfg['nobmax'])
    logger.info('Counts of phase {:d} in {:.1f} s: {}'.format(seed, time.time() - t0, ns.reshape(-1, ns.shape[-1]).mean(axis=0)))
    dgm = fields.bias_model(*saved['bias']['flows'])
    meanstd = _load(outdir / 'flows_meanstd.pkl')
    if true_surround and counts_source != 'truth':
        raise ValueError('true_surround requires the true counts')
    if true_surround:
        sweeps = 0  # the surround stays the truth: nothing to refine
    data = OctantData(fields, dgm, ns, truth if true_surround else CellCatalog.empty(ns), meanstd, cfg['nobmax'], cfg['surround'])
    options = _load(outdir / 'flows_options.pkl') if (outdir / 'flows_options.pkl').exists() else {}
    model = _flow_model(cfg, sum(int(np.prod(v)) for v in _feature_shapes(len(cfg['tracers']))), options)
    states = [_load(outdir / 'flows_octant{:d}.pkl'.format(ioctant)) for ioctant in range(8)]
    if cnf_steps is not None:
        model.cnf.nsteps = int(cnf_steps)
    t0 = time.time()
    catalog = generate_box(states, model, data, seed, velocity_positions=velocity_positions, output=CellCatalog.empty(ns) if true_surround else None, sweeps=sweeps)
    logger.info('Generated phase {:d} in {:.1f} s'.format(seed, time.time() - t0))
    galaxies = catalog.export()
    np.savez(outdir / 'gencatalog_{}{}_seed{:03d}.npz'.format(counts_source, tag, seed), **{tracer: g for tracer, g in zip(cfg['tracers'], galaxies)})
    if save_first_pass and sweeps and getattr(data, 'first_pass', None) is not None:
        # the catalog before the sweeps, as without them
        first = CellCatalog(catalog.ns, data.first_pass, catalog.species)
        np.savez(outdir / 'gencatalog_{}{}first_seed{:03d}.npz'.format(counts_source, tag, seed), **{tracer: g for tracer, g in zip(cfg['tracers'], first.export())})
    return galaxies


def main():
    from jax import config as jconfig
    jconfig.update('jax_enable_x64', False)
    # matrix products near float32 on GPUs (3-pass bfloat16), not TF32
    jconfig.update('jax_default_matmul_precision', 'high')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('todo', choices=['train-counts', 'train-flows', 'generate'])
    parser.add_argument('--config', choices=list(configs), required=True)
    parser.add_argument('--outdir', required=True)
    parser.add_argument('--octants', type=int, nargs='+', default=None)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1])
    parser.add_argument('--source', choices=['nbody', 'anotherpipe'], default='nbody', help="Stage 0 grids: 'nbody', our BullFrog run (default); 'anotherpipe', his cached grids")
    parser.add_argument('--counts', choices=['model', 'truth'], default='model')
    parser.add_argument('--nbatches', type=int, default=432)
    parser.add_argument('--fm-epochs-factor', type=float, default=1., help='epochs of the CNF flow matching, relative to the schedule')
    parser.add_argument('--cnf-density', action='store_true', help='the CNF sees the fine matter density at the galaxy positions')
    parser.add_argument('--cnf-subcell', action='store_true', help='the CNF sees the sub-cell fields (derivatives, matter velocity) at the galaxy positions')
    parser.add_argument('--drop-features', nargs='+', default=[], help='flat Stage 2 features set to zero (octants.flat_keys), e.g. finedgm')
    parser.add_argument('--spline-surround-pairs', action='store_true', help='the position spline sees the neighbouring galaxies pair by pair (PrefixSurroundEncoder)')
    parser.add_argument('--nepochs-counts', type=int, nargs=2, default=(120, 45))
    parser.add_argument('--velocity-positions', choices=['cross', 'final'], default='cross', help="positions the velocity flow sees: 'cross' (default) or 'final', see SubgridFlow.generate")
    parser.add_argument('--tag', default='', help='appended to the generated catalog name')
    parser.add_argument('--sweeps', type=int, default=1, help='refinement sweeps after generation, with the octant-7 weights and all 26 neighbours (default 1; 0: none)')
    parser.add_argument('--save-first-pass', action='store_true', help='also save the catalog before the refinement sweeps')
    parser.add_argument('--true-surround', action='store_true', help='generate conditioned on the true neighbour galaxies (with --counts truth; a diagnostic)')
    parser.add_argument('--cnf-steps', type=int, default=None, help='RK4 steps of the CNF integration at generation (default: the model\'s, 5)')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(name)s %(message)s')
    if args.todo == 'train-counts':
        train_counts(args.config, args.outdir, source=args.source, nepochs=args.nepochs_counts[0], nepochs_heads=args.nepochs_counts[1])
    elif args.todo == 'train-flows':
        options = {}
        if args.cnf_density:
            options.setdefault('cnf', {})['density'] = True
        if args.cnf_subcell:
            options.setdefault('cnf', {})['subcell'] = True
        if args.spline_surround_pairs:
            options['spline'] = {'surround_pairs': True}
        if args.drop_features:
            options['drop_features'] = tuple(args.drop_features)
        train_flows(args.config, args.outdir, **({'octants': args.octants} if args.octants else {}), source=args.source, nbatches=args.nbatches, fm_epochs_factor=args.fm_epochs_factor,
                    options=options or None)
    else:
        for seed in args.seeds:
            generate(args.config, args.outdir, seed, source=args.source, counts_source=args.counts,
                     velocity_positions=args.velocity_positions, tag=args.tag, cnf_steps=args.cnf_steps,
                     true_surround=args.true_surround, sweeps=args.sweeps, save_first_pass=args.save_first_pass)


if __name__ == '__main__':
    main()
