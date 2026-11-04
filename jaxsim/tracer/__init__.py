r"""
Sub-grid galaxy mocks on top of a particle-mesh run: a port of anotherpipe (P. McDonald) to jaxsim, with the bugs found in
his code fixed (README.md, "Differences from anotherpipe"); :mod:`jaxsim.tracer_pat` is the exact replication of his code.

The galaxies of a box are generated on a grid of cells, 144^3 in 2 Gpc/h, in three stages:

- Stage 0 (:mod:`~jaxsim.tracer.fields`): a 20-step BullFrog run from the AbacusSummit initial conditions, and the dark
  matter fields of each cell --- density, bias operators, tidal tensor, sub-cell density and velocities;
- Stage 1 (:mod:`~jaxsim.tracer.counts`): the number of galaxies of each species in each cell;
- Stage 2 (:mod:`~jaxsim.tracer.flows`, :mod:`~jaxsim.tracer.model`): their positions and velocities within the cell,
  by normalizing flows.

Stages 1 and 2 are autoregressive over the 8 octants of the grid (:mod:`~jaxsim.tracer.octants`). Everything is trained
on one AbacusSummit HF box, :mod:`~jaxsim.tracer.pipeline` holding the production configurations.
"""

from .pipeline import configs, prepare_box, train_counts, train_flows, generate
