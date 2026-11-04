r"""
The octant decomposition, and the batches of cells the models are trained and evaluated on.

The cells are split into 8 sub-lattices by the parity of their indices, :math:`p = (c_{x} \bmod 2, c_{y} \bmod 2,
c_{z} \bmod 2)`, octant ``i`` having parity ``(i % 2, i // 2 % 2, i // 4)``. No two cells of a sub-lattice are
neighbours, so all cells of an octant are generated in parallel, conditioned on the galaxies of the neighbouring cells
of the earlier octants (the *surround*): octant 0 sees none, octant 7 all 26 neighbours.
"""

import itertools
import functools

import numpy as np
import jax
from jax import numpy as jnp

from . import packing
from .fields import ncells, neighbour_counts, cell_stencils
from .catalogs import gather_slots
from .conventions import fixed


parities = [(i % 2, (i // 2) % 2, (i // 4) % 2) for i in range(8)]
neighbour_offsets = [o for o in itertools.product([-1, 0, 1], repeat=3) if o != (0, 0, 0)]


def octant_offsets(ioctant):
    """Offsets :math:`o` of the neighbouring cells :math:`c - o` that belong to earlier octants."""
    earlier = set(parities[:ioctant])
    p = parities[ioctant]
    return [o for o in neighbour_offsets if tuple((pp + oo) % 2 for pp, oo in zip(p, o)) in earlier]


def octant_cells(ioctant):
    """Flat (C order) indices of the cells of octant ``ioctant``."""
    p = parities[ioctant]
    grid = np.arange(ncells**3).reshape((ncells,) * 3)
    return grid[p[0]::2, p[1]::2, p[2]::2].ravel()


def unravel(cells):
    return jnp.stack(jnp.unravel_index(cells, (ncells,) * 3), axis=-1).astype('i4')


def build_surround(device, cells, offsets, nobmax, capacity, maxdist=0.8, ntot=None):
    r"""
    Galaxies of the cells :math:`c - o` for ``o`` in ``offsets``, within ``maxdist`` (in cell units, along every axis) of
    the centre of each target cell :math:`c`, the first ``capacity`` in (offset, slot) order. As anotherpipe, positions
    relative to the target cell and the ``maxdist`` cut are in float16, and the slots of a cell are bounded by ``ntot``
    (galaxies per flattened cell, his Stage 1 counts) if given, else by the catalog's.

    Returns ``(B, capacity, 7)``: ``[flag, q, v]`` with ``flag`` 1 + species (0 for empty slots), ``q`` the position
    relative to the centre of the target cell, ``v`` the velocity; and the number of galaxies left out, per cell.
    """
    xyz = unravel(cells)
    parts, valids = [], []
    for o in offsets:
        neighbour = (xyz - jnp.asarray(o)) % ncells
        flat = jnp.ravel_multi_index(tuple(neighbour.T), (ncells,) * 3, mode='wrap')
        posvels, species, mask = gather_slots(device, flat, nobmax)
        if ntot is not None:
            mask = jnp.arange(nobmax)[None, :] < ntot[flat][:, None]
        if fixed('float32'):
            q = posvels[..., :3] - jnp.asarray(o, dtype='f4') - 0.5
            valid = mask & jnp.all(jnp.abs(q) < maxdist, axis=-1)
        else:
            posvels = posvels.astype('f2')
            # float16 arithmetic, rounded after each operation (XLA would fuse the two and round once)
            f16 = lambda x: x.astype('f2').astype('f4')
            q = f16(f16(posvels[..., :3].astype('f4') - jnp.asarray(o, dtype='f4')) - 0.5).astype('f2')
            valid = mask & jnp.all(jnp.abs(q) < jnp.asarray(maxdist, dtype='f2'), axis=-1)
        parts.append(jnp.concatenate([(1. + species)[..., None], q.astype('f4'), posvels[..., 3:].astype('f4')], axis=-1))
        valids.append(valid)
    parts, valids = jnp.concatenate(parts, axis=1), jnp.concatenate(valids, axis=1)
    ncandidates = valids.shape[1]
    capacity = min(capacity, ncandidates)
    # keep the first valid candidates, in order
    score = jnp.where(valids, ncandidates - jnp.arange(ncandidates), -1)
    score, index = jax.lax.top_k(score, capacity)
    surround = jnp.where((score >= 0)[..., None], jnp.take_along_axis(parts, index[..., None], axis=1), 0.)
    return surround, jnp.sum(valids, axis=1) - jnp.sum(score >= 0, axis=1)


# Flat dark matter features of the Stage 2 model, in this order
flat_keys = ('dgmfeatures', 'finedgm', 'Nsclose', 'biasfields', 'sij', 'kikjd', 'kid', 'Ns', 'massvels', 'finemassvels')


def raw_cell_features(grids, dgm, ns, cells):
    """
    Unstandardized per-cell arrays of the cells ``cells``: the :data:`flat_keys`, with the matter velocities relative to
    that of the cell (Galilean invariance), and the uncentred ``massvels`` and ``finemassvels_pad`` the layers read.
    ``grids`` is :meth:`~jaxsim.tracer_pat.fields.DarkMatterFields.grids`. As anotherpipe, the stencils of the predicted
    counts, fine contrast and matter velocities are float16, and the velocities are centred in float16.
    """
    xyz = unravel(cells)
    raw = cell_stencils(grids, xyz, dgm=dgm)
    f16 = (lambda x: x.astype('f4')) if fixed('float32') else (lambda x: x.astype('f2'))
    massvels, finemassvels = f16(raw['massvels']), f16(raw['finemassvels'])
    center = massvels[:, 1, 1, 1, :]
    toret = {name: raw[name] for name in ('biasfields', 'sij', 'kikjd', 'kid')}
    toret['dgmfeatures'] = f16(raw['dgmfeatures']).astype('f4')
    toret['finedgm'] = f16(raw['finedgm']).astype('f4')
    toret['Ns'] = ns[tuple(xyz.T)].astype('f4')
    toret['Nsclose'] = neighbour_counts(ns, xyz).astype('f4')
    toret['massvels'] = (massvels - center[:, None, None, None, :]).astype('f4')
    toret['finemassvels'] = (finemassvels - center[:, None, None, None, :]).astype('f4')
    layers = {'massvels': massvels.astype('f4'), 'finemassvels_pad': f16(raw['finemassvels_pad']).astype('f4')}
    return toret, layers


def compute_meanstd(fields, dgm, ns):
    """
    Scalar mean and standard deviation of each flat feature, pooled over its components, on a whole box, as anotherpipe
    (``octantgen.precompute_static_fields``): of the grids, not of the per-cell features --- the uncentred matter velocity
    (by which the centred ``massvels`` features are standardized), the float16 sub-cell velocities relative to the cell,
    all 9 components of the sub-cell tensors; of the float32 ``dgm``, of ``Ns`` for ``Nsclose`` too.
    """
    from .counts import _mean_std, _full_tensor
    f16 = (lambda x: x) if fixed('float32') else (lambda x: x.astype('f2').astype('f4'))
    massvels = np.asarray(fields.massvels)
    cell = np.repeat(np.repeat(np.repeat(massvels, 2, axis=0), 2, axis=1), 2, axis=2)
    toret = {'dgmfeatures': _mean_std(dgm), 'finedgm': _mean_std(f16(np.asarray(fields.ldfine))), 'Ns': _mean_std(ns),
             'biasfields': _mean_std(fields.biasfields), 'sij': _mean_std(_full_tensor(np.asarray(fields.sij))),
             'kikjd': _mean_std(_full_tensor(np.asarray(fields.kikjd))), 'kid': _mean_std(fields.kid),
             'massvels': _centred_mean_std(massvels) if fixed('massvels') else _mean_std(massvels),
             'finemassvels': _mean_std(f16(np.asarray(fields.subvels)) - cell)}
    toret['Nsclose'] = toret['Ns']
    return {name: (float(m), float(s)) for name, (m, s) in toret.items()}


def _centred_mean_std(massvels):
    """Mean and standard deviation of the ``massvels`` features: the 3^3 stencil of the cell velocities minus the cell's."""
    s, s2, n = 0., 0., 0
    for o in itertools.product([-1, 0, 1], repeat=3):
        d = np.roll(massvels, o, axis=(0, 1, 2)).astype('f8') - massvels
        s, s2, n = s + d.sum(), s2 + (d**2).sum(), n + d.size
    mean = s / n
    return np.float32(mean), np.float32(np.sqrt(s2 / n - mean**2))


def standardize(raw, meanstd):
    """Concatenate the standardized :data:`flat_keys`, ``(B, F)``; ``meanstd[name]`` is a ``(mean, std)`` pair."""
    return jnp.concatenate([((raw[name] - meanstd[name][0]) / jnp.maximum(meanstd[name][1], 1e-6)).reshape(raw[name].shape[0], -1) for name in flat_keys], axis=-1)


@functools.partial(jax.jit, static_argnames=['offsets', 'nobmax', 'capacity', 'maxdist', 'targets'])
def _make_batch(arrays, cells, offsets=(), nobmax=None, capacity=None, maxdist=None, targets=False):
    raw, layers = raw_cell_features(arrays['grids'], arrays['dgm'], arrays['ns'], cells)
    context = dict(features=standardize(raw, arrays['meanstd']), **layers)
    if offsets:
        ntot = arrays['ns'].reshape(-1, arrays['ns'].shape[-1]).sum(axis=-1)
        context['surround'] = build_surround(arrays['catalog'], cells, offsets, nobmax, capacity, maxdist=maxdist, ntot=ntot)[0]
    else:
        # the first octant has no neighbour galaxies: an empty surround makes every surround term exactly zero, and keeps
        # the shapes of the other octants (one compilation)
        context['surround'] = jnp.zeros((cells.shape[0], capacity, 7), dtype='f4')
    toret = dict(cells=context, ns=arrays['slot_ns'][cells], species_ns=arrays['ns'].reshape(-1, arrays['ns'].shape[-1])[cells])
    if targets:
        toret['posvels'] = gather_slots(arrays['catalog'], cells, nobmax)[0]
    return toret


class OctantData(object):
    """
    Everything needed to build batches of cells for one box: dark matter fields, predicted mean counts ``dgm``, galaxy
    counts ``ns`` (truth for training, Stage 1 for generation), the catalog the surround is read from, standardization.
    """

    def __init__(self, fields, dgm, ns, catalog, meanstd, nobmax, surround_capacity, maxdist=0.8):
        self.meanstd = meanstd
        self.ns = jnp.asarray(np.asarray(ns).reshape((ncells,) * 3 + (-1,)), dtype='i4')
        self.catalog = catalog
        self.device = catalog.to_device()
        # device arrays read by the jitted batch construction: passed as arguments, never captured as constants
        self.arrays = dict(grids=fields.grids(), dgm=jnp.asarray(dgm), ns=self.ns, catalog=self.device,
                           meanstd={name: jnp.asarray(value, dtype='f4') for name, value in meanstd.items()})
        self.nobmax, self.surround_capacity, self.maxdist = nobmax, surround_capacity, maxdist
        self.widths = packing.pat_bucket_dims(1, nobmax, self.nspecies)[0]
        self._ntot = np.asarray(self.catalog.ntot)
        # anotherpipe's slot masks follow the slots (his datamask), his features the counts ns: they differ where the two
        # cell assignments of the truth do (5e-5 of the cells)
        self.arrays['slot_ns'] = jnp.asarray(self.catalog.ns.reshape(-1, self.catalog.ns.shape[-1]), dtype='i4')

    @property
    def nspecies(self):
        return self.ns.shape[-1]

    def plan(self, batches):
        """Bucket capacities of ``batches`` (an iterable of flat cell index arrays): anotherpipe's, from the batch size."""
        sizes = {len(cells) for cells in batches}
        assert len(sizes) == 1, 'batches of one size'
        return packing.pat_bucket_dims(sizes.pop(), self.nobmax, self.nspecies)[1]

    def update_catalog(self, posvels):
        """Replace the galaxies the surround is read from (generation, octant after octant)."""
        self.device['posvels'] = posvels
        self.arrays['catalog'] = self.device

    def batch(self, cells, ioctant, capacities, targets=False):
        """
        The batch of cells ``cells``: the cell context of the layers, the bucket index, and with ``targets`` the
        galaxies of the cells, ``posvels`` ``(B, nobmax, 6)``.
        """
        cells = np.asarray(cells)
        toret = _make_batch(self.arrays, jnp.asarray(cells, dtype='i4'), offsets=tuple(octant_offsets(ioctant)), nobmax=self.nobmax,
                            capacity=self.surround_capacity, maxdist=self.maxdist, targets=targets)
        capacities = capacities or packing.pat_bucket_dims(len(cells), self.nobmax, self.nspecies)[1]
        toret['index'] = packing.pat_index(self._ntot[cells], self.widths, capacities)
        nd = len(packing.dropped(self._ntot[cells], toret['index']))
        if nd:
            # never seen in production batches; anotherpipe's treatment of these cells is not reproduced
            raise ValueError('{:d} cells do not fit in the buckets'.format(nd))
        return toret
