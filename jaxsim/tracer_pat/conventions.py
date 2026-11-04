r"""
Conventions of the pipeline: anotherpipe's, exactly (the default: the first pass reproduces his code, his bugs included),
or with some of the bugs found in his code fixed. Set once, at the start of a process, before anything is traced
(the conventions are read at trace time): :func:`set_fixes`, or ``--fixes`` of the pipeline CLI.

Fixes (see cosmodesi/claude_jaxsim_tracer/README.md, "Findings in anotherpipe"):

- ``velocity``: the velocity flow, trained on the true positions, is evaluated at the final (CNF) positions, not at the
  spline output for cells of at most 8 galaxies of a species (his "blend"); for several species, pairs of galaxies of
  different species at the spline output (as his rule), which keeps the close cross-species pairs that the CNF draws
  independently from inflating the velocities (``velocity_positions='cross'``).
- ``assignment``: one assignment of the truth to cells (``floor``) for the Stage 1 counts, the Stage 2 slots, masks,
  species labels and features (his counts and slots disagree in 5e-5 of the cells).
- ``nsclose``: neighbour counts of the 26 neighbouring cells (his drop the (-1, -1, -1) one and keep the cell's own).
- ``bias``: bias models fitted on the training box only (his use the validation box too).
- ``massvels``: centred matter velocities standardized by their own standard deviation (his: by the uncentred one).
- ``float32``: slots, surround, stencils, features and predicted counts in single precision (his in float16).
- ``order``: the truth in file order, shuffled with a seed (his in the order of an unseeded shuffle frozen in his caches).
- ``alignment``: truth velocities attached to their own galaxies. His truth slots sort the positions by a cell index
  computed on the device and the velocities by one computed on the host, paired row by row: on GPUs (his production
  training) the two disagree for ~3e-6 of the galaxies, which shifts the pairing so that 11.5% of the ELG+QSO galaxies
  carry the velocity of another galaxy (:func:`catalogs._pat_rows`).
"""

ALL = ('velocity', 'assignment', 'nsclose', 'bias', 'massvels', 'float32', 'order', 'alignment')
fixes = frozenset()


def set_fixes(names):
    """Fix ``names`` (``'all'`` for :data:`ALL`, ``'none'`` or empty for anotherpipe's conventions)."""
    global fixes
    names = [names] if isinstance(names, str) else list(names or [])
    if 'all' in names:
        names = list(ALL)
    names = [name for name in names if name != 'none']
    unknown = set(names) - set(ALL)
    if unknown:
        raise ValueError('unknown fixes {}; choose from {}'.format(sorted(unknown), ALL))
    fixes = frozenset(names)
    return fixes


def fixed(name):
    """Whether the bug ``name`` is fixed (else anotherpipe's convention)."""
    assert name in ALL, name
    return name in fixes
