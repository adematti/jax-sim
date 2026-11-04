r"""
Frozen replication of P. McDonald's anotherpipe (production path at his commit 239e676), his conventions and bugs
included, verified stage by stage against his code (cosmodesi/claude_jaxsim_tracer/README.md); ``--fixes`` switches
individual fixes on. Kept as the reference; the maintained, bug-fixed pipeline is :mod:`jaxsim.tracer`.

Sub-grid galaxy mocks on top of a particle-mesh run: a port of anotherpipe (P. McDonald) to jaxsim.

The galaxies of a box are generated on a grid of cells, 144^3 in 2 Gpc/h, in three stages:

- Stage 0 (:mod:`~jaxsim.tracer_pat.fields`): a 20-step BullFrog run from the AbacusSummit initial conditions, and the dark
  matter fields of each cell --- density, bias operators, tidal tensor, sub-cell density and velocities;
- Stage 1 (:mod:`~jaxsim.tracer_pat.counts`): the number of galaxies of each species in each cell;
- Stage 2 (:mod:`~jaxsim.tracer_pat.flows`, :mod:`~jaxsim.tracer_pat.model`): their positions and velocities within the cell,
  by normalizing flows.

Stages 1 and 2 are autoregressive over the 8 octants of the grid (:mod:`~jaxsim.tracer_pat.octants`). Everything is trained
on one AbacusSummit HF box, :mod:`~jaxsim.tracer_pat.pipeline` holding the production configurations.
"""

from .pipeline import configs, prepare_box, train_counts, train_flows, generate
