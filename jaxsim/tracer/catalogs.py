r"""
Galaxy catalogs on the cell grid.

A catalog is held as a :class:`CellCatalog`: galaxies sorted by cell, then species, with the offset of the first galaxy
of each cell, so that the galaxies of a cell are contiguous --- species 0 first --- and the :math:`i`-th galaxy of a
cell is in its slot :math:`i`. Positions are within-cell coordinates :math:`u \in [0, 1)^{3}` and velocities
redshift-space displacements, both in cell units. The AbacusSummit truth (:func:`read_truth`) and a generated catalog
(:meth:`CellCatalog.empty`, filled octant after octant) share this layout.
"""

import os

import numpy as np
import jax
from jax import numpy as jnp

from .fields import boxsize, meshsize, ncells


cellsize = boxsize / ncells
# the cells are blocks of 4^3 fine cells, whose nodes sit at -L/2 + j L/576: cell edges are shifted by half a fine cell
grid_shift = boxsize / meshsize / 2.

truth_dir = '/dvs_ro/cfs/cdirs/desi/mocks/cai/abacus_HF/DR2_v2.0'
# file of each tracer, relative to the Boxes directory of a phase; QSO boxes are those with Lorentzian velocity errors
truth_templates = {'LRG': 'LRG/abacus_HF_LRG_{ztag}_DR2_v2.0_{sim}_base_clustering.dat.h5',
                   'ELG': 'ELG/abacus_HF_ELG_{ztag}_DR2_v2.0_{sim}_base_conf_nfwexp_clustering.dat.h5',
                   'BGS': 'BGS-21.35/abacus_HF_BGS-21.35_{ztag}_DR2_v2.0_{sim}_base_clustering.dat.h5',
                   'QSO': 'QSO_lorentzian/abacus_HF_QSO_{ztag}_QSO_fit_dv_{sim}_base_lorentzian_dv_cat_fixed_{band}_clustering.dat.h5'}
qso_bands = {'0p950': 'z0.8_1.1', '1p250': 'z1.1_1.4', '1p475': 'z0.8_2.1', '1p550': 'z1.4_1.7', '1p850': 'z1.7_2.1'}


def ztag(z):
    return '{:.3f}'.format(z).replace('.', 'p')


def truth_filename(tracer, z, seed, cosmo=0):
    sim = 'AbacusSummit_base_c{:03d}_ph{:03d}'.format(cosmo, seed)
    tag = ztag(z)
    band = qso_bands[tag] if tracer == 'QSO' else None
    return os.path.join(truth_dir, sim, 'Boxes', truth_templates[tracer].format(ztag=tag, sim=sim, band=band))


def read_truth(tracer, z, seed):
    """Positions (Mpc/h, in [-L/2, L/2)) and redshift-space displacements (Mpc/h) of an AbacusSummit HF box."""
    import h5py
    with h5py.File(truth_filename(tracer, z, seed), 'r') as file:
        positions = np.stack([file[name][...] for name in 'XYZ'], axis=-1)
        velocities = np.stack([file['V' + name][...] for name in 'XYZ'], axis=-1) / file.attrs['VELZ2KMS']
    return positions.astype('f4'), velocities.astype('f4')


def to_cells(positions):
    """
    Cell index ``(N, 3)`` and within-cell coordinate ``(N, 3)`` of positions in Mpc/h, in single precision:
    ``f = ((x + L / 2 + L / 1152) / cellsize) mod 144``, index ``floor(f)``, coordinate ``f - floor(f)``. The one
    assignment of galaxies to cells, for the counts, the slots and the features.
    """
    f = np.mod((np.asarray(positions, dtype='f4') + np.float32(boxsize / 2.) + np.float32(grid_shift)) / np.float32(cellsize), np.float32(ncells))
    index = np.floor(f).astype('i4') % ncells
    return index, (f - np.floor(f)).astype('f4')


def to_positions(index, u):
    """Inverse of :func:`to_cells`, positions in ``[-L/2, L/2)``."""
    x = (np.asarray(index, dtype='f8') + np.asarray(u, dtype='f8')) * cellsize - grid_shift
    return (np.mod(x, boxsize) - boxsize / 2.).astype('f4')


class CellCatalog(object):
    """
    Galaxies sorted by cell and species.

    Attributes
    ----------
    ns : (144, 144, 144, M) int32
        Count of each species in each cell.
    offsets : (144^3 + 1,) int64
        Index of the first galaxy of each (flattened, C order) cell.
    posvels : (N, 6) float32
        ``[u, v]``: within-cell positions and velocities in cell units.
    species : (N,) int32
    """

    def __init__(self, ns, posvels, species):
        self.ns = np.asarray(ns, dtype='i4')
        if self.ns.ndim == 3:
            self.ns = self.ns[..., None]
        self.ntot = self.ns.sum(axis=-1).ravel()
        self.offsets = np.concatenate([[0], np.cumsum(self.ntot)])
        self.posvels = posvels
        self.species = species

    @property
    def nspecies(self):
        return self.ns.shape[-1]

    @classmethod
    def from_galaxies(cls, positions, velocities, species=None, seed=1):
        """
        From positions and velocities in Mpc/h: the galaxies of each species in random order (``default_rng(seed +
        species)``), the species one after the other, then sorted (stably) by cell and species, so that within a cell
        and species the random order remains: it carries no information but defines the causal groups of the velocity
        flow. Positions and velocities in cell units, in single precision.
        """
        if species is None:
            species = np.zeros(len(positions), dtype='i4')
        species = np.asarray(species, dtype='i4')
        nspecies = species.max() + 1
        order = np.concatenate([(lambda i: i[np.random.default_rng(seed + s).permutation(len(i))])(np.flatnonzero(species == s)) for s in range(nspecies)])
        positions, species = np.asarray(positions, dtype='f4')[order], species[order]
        velocities = np.asarray(velocities, dtype='f4')[order] / np.float32(cellsize)
        index, u = to_cells(positions)
        flat = np.ravel_multi_index(tuple(index.T), (ncells,) * 3)
        # lexsort: the last key is the primary one; stable
        sort = np.lexsort((species, flat))
        ns = np.zeros((ncells**3, nspecies), dtype='i4')
        np.add.at(ns, (flat, species), 1)
        posvels = np.concatenate([u, velocities], axis=-1)[sort]
        return cls(ns.reshape((ncells,) * 3 + (nspecies,)), posvels, species[sort])

    @classmethod
    def empty(cls, ns):
        """A catalog to be generated, of counts ``ns``: positions at the cell centres, zero velocities."""
        ns = np.asarray(ns, dtype='i4')
        if ns.ndim == 3:
            ns = ns[..., None]
        flat = ns.reshape(-1, ns.shape[-1])
        species = np.repeat(np.tile(np.arange(ns.shape[-1], dtype='i4'), len(flat)), flat.ravel())
        posvels = np.zeros((flat.sum(), 6), dtype='f4')
        posvels[:, :3] = 0.5
        return cls(ns, posvels, species)

    def to_device(self):
        """Device copies of the arrays read by :func:`gather_slots`."""
        return dict(ntot=jnp.asarray(self.ntot, dtype='i4'), offsets=jnp.asarray(self.offsets[:-1], dtype='i4'),
                    posvels=jnp.asarray(self.posvels), species=jnp.asarray(self.species))

    def export(self):
        """Galaxy positions in ``[-L/2, L/2)`` and velocities (redshift-space displacements), in Mpc/h, per species."""
        flat = np.repeat(np.arange(ncells**3), self.ntot)
        index = np.stack(np.unravel_index(flat, (ncells,) * 3), axis=-1)
        fidx = np.asarray(self.posvels[:, :3], dtype='f4') + index.astype('f4')
        positions = (fidx * np.float32(cellsize) - np.float32(grid_shift)) % np.float32(boxsize) - np.float32(boxsize / 2.)
        velocities = np.asarray(self.posvels[:, 3:], dtype='f4') * np.float32(cellsize)
        return [np.concatenate([positions[self.species == s], velocities[self.species == s]], axis=-1) for s in range(self.nspecies)]


def gather_slots(device, cells, nobmax):
    """
    Slots of the cells of flat indices ``cells`` (``(B,)``): ``posvels`` ``(B, nobmax, 6)``, ``species`` and ``mask``
    ``(B, nobmax)``; empty slots hold the cell centre, zero velocity and species 0.
    """
    slots = jnp.arange(nobmax)
    mask = slots < device['ntot'][cells][:, None]
    index = jnp.where(mask, device['offsets'][cells][:, None] + slots, 0)
    posvels = jnp.where(mask[..., None], device['posvels'][index], jnp.array([0.5] * 3 + [0.] * 3, dtype='f4'))
    species = jnp.where(mask, device['species'][index], 0)
    return posvels, species, mask


def scatter_slots(device, cells, posvels, nobmax):
    """Write ``posvels`` ``(B, nobmax, 6)`` into the slots of ``cells``; returns the updated ``posvels`` array."""
    posvels = jnp.nan_to_num(posvels.astype('f4'), nan=0.)
    slots = jnp.arange(nobmax)
    mask = slots < device['ntot'][cells][:, None]
    # empty slots are written to a dummy row past the end
    size = device['posvels'].shape[0]
    index = jnp.where(mask, device['offsets'][cells][:, None] + slots, size)
    padded = jnp.concatenate([device['posvels'], jnp.zeros_like(device['posvels'][:1])], axis=0)
    return padded.at[index].set(posvels)[:-1]
