r"""
Gaussian initial conditions, drawn directly in Fourier space, one real Gaussian per degree of freedom of the real field,
following ``rg2cgh`` of `montecosmo <https://github.com/hsimonfroy/montecosmo>`_ (H. Simon-Onfroy).
The draw is :func:`jaxpower.mock.generate_gaussian_mesh` with ``method='fourier'``, which gives the same realization
whatever the sharding and FFT layout.
"""

# Drawing the modes in Fourier space costs no transform, and hands the field over in the form the LPT sources want.

from jaxpower import MeshAttrs, mock


def generate_gaussian_mesh(mattrs: MeshAttrs, power=lambda kvec: 1., seed: int=42,
                           unitary_amplitude: bool=False, kind: str='complex'):
    r"""
    Generate a Gaussian field of given power spectrum, drawing its Fourier modes directly.

    The real and imaginary parts of each mode carry variance :math:`P(k) / (2 V_\mathrm{cell})`, so
    that :math:`\langle |\delta_k|^2 \rangle = P(k)`, with the convention of :mod:`jaxpower`. Modes
    that are their own conjugate (the corners of the Fourier box) are real, with twice that variance.
    The zero mode is set to zero, whatever ``power`` says there.

    Parameters
    ----------
    mattrs : MeshAttrs
        Mesh attributes.
    power : Callable
        Power spectrum, called on the wavevector.
    seed : int
        Random seed.
    unitary_amplitude : bool, default=False
        If ``True``, fix the amplitude of each mode to :math:`\sqrt{P(k)}` and keep only its phase random.
    kind : str, default='complex'
        'complex' to return the field in Fourier space --- what this is for --- or 'real' to
        transform it back, which costs the one transform the direct drawing avoids.

    Returns
    -------
    mesh : ComplexMeshField, RealMeshField
    """
    return mock.generate_gaussian_mesh(mattrs, power=power, seed=seed, unitary_amplitude=unitary_amplitude, method='fourier', kind=kind)
