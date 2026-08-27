# jaxsim

JAX-powered particle-mesh cosmological simulations, built on the mesh and particle primitives of
[jax-power](https://github.com/adematti/jax-power).

Everything is a pytree: simulations are `jax.jit`-able and differentiable, with respect to the
initial conditions *and* the cosmological parameters, and run on CPU, on one GPU, or sharded over
many.

## What's in there

| Module | Role |
|---|---|
| `jaxsim.background` | `Background`, a [cosmoprimo](https://github.com/cosmodesi/cosmoprimo) `DefaultBackground` extended with the growth factors of second and third order, integrated on its very grid with its very solver |
| `jaxsim.lpt` | Lagrangian perturbation theory to first (Zel'dovich), second and third order, augmented LPT (2LPT stitched to spherical collapse), and the mesh force |
| `jaxsim.nbody` | particle-mesh solvers stepped in growth time: `bullfrog` and `fastpm` |
| `jaxsim.pyramid` | multi-scale force: long range on a coarser mesh, short range solved on each device, so that a sharded run needs no global transform |
| `jaxsim.ic` | Gaussian initial conditions, drawn directly in Fourier space |
| `jaxsim.lensing` | full-sky convergence maps, accumulated shell by shell as a simulation steps |
| `jaxsim.kernels` | Fourier-space kernels (gradient, Hessian, Laplace, inverse Laplace, smoothing), spectral or finite-difference (order 2 or 4) |
| `jaxsim.utils` | particle grids, painting and reading, redshift-space distortions, peculiar velocities |

Conventions: the input mesh is the linear density contrast **linearly extrapolated to a = 1**,
the displacement is `x = q + D1(a) Psi1 + D2(a) Psi2 + ...` with `D2 ~ -3/7 D1^2`, and velocities are
stored in growth units, `v = dx / dD1` --- the natural time variable of the solvers, in which
the redshift-space displacement is simply `D1 f1 (v . n) n`. Solvers return `(positions, velocities)`,
with `velocities` `None` when they were not asked for.

## Example

```python
from jax import config
config.update('jax_enable_x64', True)

from cosmoprimo.fiducial import DESI
from jaxpower import MeshAttrs, BinMesh2SpectrumPoles, compute_mesh2_spectrum
from jaxsim import Background, SimAttrs, generate_gaussian_mesh, lpt, alpt, nbody, paint

# Linear power spectrum at a = 1
fiducial = DESI()
pk = fiducial.get_fourier().pk_interpolator().to_1d(z=0.)

mattrs = MeshAttrs(meshsize=256, boxsize=500.)
mesh = generate_gaussian_mesh(mattrs, lambda kvec: pk(sum(kk**2 for kk in kvec)**0.5), seed=42)
# growth for cold dark matter and baryons only, massive neutrinos staying smooth
background = Background(fiducial, mass='cb')

# 2LPT at z = 1
positions, velocities = lpt(mesh, background=background, a=0.5, order=2)
# ALPT: 2LPT on large scales, spherical collapse below the smoothing radius
positions, velocities = alpt(mesh, background=background, a=0.5, order=2, smoothing=4.)
# 5-step BullFrog simulation down to z = 1, from Zel'dovich initial conditions at a = 0
positions, velocities = nbody(mesh, background=background, a=0.5, nsteps=5, solver='bullfrog')
# Several snapshots, sharing 9 steps
snapshots = nbody(mesh, background=background, a=[0.4, 0.7, 1.], nsteps=9)

# Painting and measuring is jaxpower's job
painted = paint(positions, mattrs, resampler='tsc', interlacing=3, compensate=True)
painted = painted / painted.mean() - 1.
bin = BinMesh2SpectrumPoles(mattrs, edges={'step': 0.005}, ells=0)
spectrum = compute_mesh2_spectrum(painted, bin=bin, los='z')
```

## Settings

Painting, the potential solve and the force reading share a handful of settings, which travel as one
`SimAttrs` --- as the mesh travels as one `MeshAttrs`. Every solver takes one, and keyword arguments
update it, so a caller writes out only what it cares about:

```python
from jaxsim import SimAttrs

simattrs = SimAttrs(resampler='pcs', compensate=True, halo_add=16)
positions, _ = nbody(mesh, background=background, a=0.5, nsteps=20, simattrs=simattrs)
positions, _ = lpt(mesh, background=background, a=0.5, order=3, resampler='pcs')  # same thing, inline
```

The fields are `mattrs` (the mesh to paint to, when what is passed around is positions), `resampler`,
`compensate`, `interlacing`, `halo_add`, `gradient_order`, `laplace_order`, `smoothing`, and
`pyramid` (see below). A misspelled setting raises instead of being silently ignored.

## Solvers

Both solvers step uniformly in the growth factor `D1`, with a drift-kick-drift sequence whose kick reads
`v -> alpha v + (1 - alpha) F / (D1 + dD1 / 2)`:

- **BullFrog** ([List, Hahn & Rampf 2024](https://arxiv.org/abs/2409.19049)): `alpha` is chosen such that
  the kick is exact for 2LPT. A single step from `D1 = 0` reproduces 2LPT, so the simulation can be started
  at `a_init = 0`, where the initial conditions are trivial.
- **FastPM** ([Feng et al. 2016](https://arxiv.org/abs/1603.00476)): the kick is exact for the Zel'dovich
  approximation only, so it must be started at a non-zero `a_init`.

Both reduce to the same continuum equation of motion, `x'' + (3 / 2D) x' = (3 / 2D^2) F`, and both
reproduce its second order solution `(1 - alpha) / dD1 -> 3 / 2D1` to 6e-5 in an exactly
Einstein-de Sitter universe (`tests/test_nbody.py::test_alpha`).

## Lagrangian perturbation theory

`lpt(..., order=n)` displaces particles with

`Psi = D1 Psi1 + D2 Psi2 + D3a Psi3a + D3b Psi3b + D3c Psi3c`,

the third order carrying two longitudinal terms --- the determinant of the first order Hessian, and
the mixed invariant of the first and second order ones --- and one **transverse** term, the curl of
the inverse Laplacian of the antisymmetric part of their product, as in
[monofonIC](https://github.com/cosmo-sims/monofonIC) and
[DISCO-DJ](https://github.com/cosmo-sims/DISCO-DJ). Deep in matter domination the coefficients tend
to `-3/7`, `-1/3`, `10/21`, `-1/7`; `Background` solves them for the actual expansion history.

`alpt` stitches the 2LPT displacement to the spherical collapse one below a Gaussian smoothing radius
([Kitaura & Heß 2013](https://arxiv.org/abs/1212.3514)):
`Psi_ALPT = K_G * Psi_2LPT + (1 - K_G) * Psi_SC`, with
`div Psi_SC = 3 (sqrt(1 - 2 delta_L / 3) - 1)`, held at its collapsed value above `delta_L = 3/2`
(with the MUSCLE-like regularization of cells that collapse once smoothed).
Since every displacement is `Psi = -grad inv-laplacian S`, the stitching applies to the sources,
which costs three FFTs on top of 2LPT.

## Initial conditions

`generate_gaussian_mesh` draws the modes *directly in Fourier space*, which costs no transform and
hands the field back in the form the LPT sources want. The modes of a real field are not free of each
other, and rather than drawing twice as many numbers as there are degrees of freedom and projecting,
a mesh of `N` real Gaussians is *permuted* onto the `N` modes, one number per degree of freedom ---
following `rg2cgh` of [montecosmo](https://github.com/hsimonfroy/montecosmo), written here for a mesh
of any dimension and any (odd included) size.

## Multi-scale force

`pyramid=2` in the settings solves the long range on a mesh four times coarser and the short range on
the input mesh, high-passed so that the two do not overlap. Sharded, the short range is solved
*locally* on each device: the fine mesh is never transformed globally. The two agree with a single
global solve to `1 - T < 1e-5` and `1 - r < 1e-8` below half the Nyquist frequency
(`tests/test_pyramid.py`).

## Lensing

`ConvergenceMap` accumulates a full-sky HEALPix map shell by shell, as `nbody` steps, through its
`callback`:

```python
from jaxsim import ConvergenceMap, nbody

kappa = ConvergenceMap(nside=1024, background=background, z_source=0.35,
                       boxsize=2000., nparticles=576**3)
nbody(mesh, background=background, a=1., nsteps=20, scan=False,
      callback=lambda positions, z_start, z_end: kappa.accumulate(positions, z_start, z_end))
```

Each step contributes the particles whose comoving distance falls in the shell it swept, under the
Born approximation.

## Large runs

Particle arrays, not meshes, set the memory footprint: 1152³ particles are 18 GB of positions in
single precision, and the gather buffers of a painting are as large again. The knobs:

- **sharding**: run under `srun -n 4`, with `jax.distributed.initialize()` and jaxpower's
  `create_sharding_mesh()`. Meshes and particles are split along the first two axes; each device owns
  a slab and the particles that started in it. `halo_add` must cover the distance particles have
  moved out of their slab.
- `scan=False` in `nbody`: each step runs as separately jitted stages (drift, potential, one update
  per direction), so mesh buffers are released in between; forward-only, and required by `callback`.
- `with_velocity=False` in `lpt` / `alpt`: skips three FFTs and one particle-sized array.
- `force_meshsize` in `nbody`: solve the force on a coarser (or finer) mesh than the particle grid.

Positions are updated one component at a time, with donated buffers, so the particle array is
never duplicated. On one 80 GB A100 this runs 2LPT and ALPT with 1152³ particles and BullFrog with
864³. Third order is the greedy one --- it holds a dozen mesh-sized arrays at once, since its
sources need both Hessians together --- and at 864³ it needs several devices: four of them run it
in 12 s.

## Accuracy

The force is computed by painting the particles to the mesh and reading the gradient of the potential
back at their positions. Both operations convolve the field with the resampler window, and this matters:

| Resampler | `compensate` | `P / P_lin` at `k < 0.05`, 5 / 20 steps |
|---|---|---|
| `cic` | `False` | 0.958 / 0.934 |
| `cic` | `True` | 0.950 / 0.844 |
| `tsc` | `True` | 0.993 / 0.991 |
| `pcs` | `True` | 0.997 / 0.998 |

(128³ particles in a 1 Gpc/h box; the large-scale power must stay linear, whatever the number of steps.)
Hence the defaults of `nbody`: `resampler='tsc'`, `compensate=True`.


## Validation against AbacusSummit

`scripts/compare_abacus.py` runs 1LPT, 2LPT, 3LPT and BullFrog from the very AbacusSummit initial
conditions of the base box (2 Gpc/h) and compares them, at z = 0.8, to the field painted from its
particle subsample:

```bash
srun -n 1 python scripts/compare_abacus.py --todo reference
srun -n 4 python scripts/compare_abacus.py --todo sims measure plot
```

At the settings the accuracy study settled on --- 576³ initial field zero-padded to an 864³ particle
grid, `pcs` with compensation, 20 BullFrog steps:

| | `T = sqrt(P / P_ref)` at k = 0.2 | `r` at k = 0.2 | 864³ on 4 A100 |
|---|---|---|---|
| 1LPT | 0.932 | 0.9909 | 7.5 s |
| 2LPT | 0.950 | 0.9989 | 9.3 s |
| 3LPT | 0.978 | 0.9990 | 11.8 s |
| BullFrog, 20 steps | 0.998 | 0.9996 | 26.7 s |

The reference is the 3% particle subsample (10^10 particles, 68 files) painted on a 576³ mesh; that
step is single-process, its particles being in no particular order. Outputs go to
`$SCRATCH/jax-sim/scripts/`.

## Tests

```bash
python tests/test_background.py   # growth factors, on top of cosmoprimo's background
python tests/test_lpt.py          # Zel'dovich and second order, augmented LPT, RSD
python tests/test_lpt3.py         # third order, against a converged particle mesh
python tests/test_nbody.py        # the solvers, and that one BullFrog step is 2LPT
python tests/test_ic.py           # initial conditions drawn directly in Fourier space
python tests/test_pyramid.py      # the multi-scale force solve
python scripts/compare_spectra.py --meshsize 256 --boxsize 500 --output spectra.png
```

Two of them need several processes:

```bash
srun -n 4 python tests/test_sharded_basics.py
srun -n 4 python tests/test_pyramid_sharded.py
```

At NERSC, run them inside an interactive allocation, with the cosmodesi stack sourced and the local
`jax-power` and `jaxsim` checkouts first on `PYTHONPATH` --- the stack ships its own copies, which
would otherwise shadow them:

```bash
source /global/common/software/desi/users/adematti/cosmodesi_environment.sh main

salloc -N 1 -C "gpu&hbm80g" -t 02:00:00 --gpus-per-node 4 --qos interactive --account desi
srun -n 1 python tests/test_nbody.py
```

At 864³ and beyond, run in single precision --- which is also what keeps the particle gather indices
32-bit: `JAX_ENABLE_X64=0 ... --dtype f4`.
