r"""
Gaussian covariance of the power spectrum multipoles of a **unified tracer**.

A unified tracer (arXiv:2608.27830) is the concatenation of several tracers (e.g. LRG, ELG, QSO) into one catalog,
each object being weighted by (a fiducial value of) the linear bias of its tracer, :math:`w = b \, w_\mathrm{fid} \, w_\mathrm{FKP}`,
and the randoms of each tracer being normalized to its data (eq. 8 there), so that the FKP field of the unified
catalog is the sum of the FKP fields of its tracers :math:`i`:

.. math::

    F_X(\mathbf{x}) = \sum_i F_{iX}(\mathbf{x}), \qquad
    F_{iX}(\mathbf{x}) = w_{iX}(\mathbf{x}) \left[n_i(\mathbf{x}) - \alpha_{iX} n_{r,i}(\mathbf{x})\right].

:math:`X` labels a *unified field*: the unified catalog itself, or one of its selections, typically a redshift bin,
that enters through the weights :math:`w_{iX}` (zero outside of the bin). Two unified fields :math:`X, Y`
may overlap, in which case they share the objects of their intersection.

The tracers of a unified catalog cluster differently, and their mix varies across the survey
(with redshift and on the sky), so the unified catalog is *not* one tracer with one window. Its two-point function is

.. math::

    \langle F_X(\mathbf{x}) F_Y(\mathbf{x}') \rangle = \sum_{ij} W_{iX}(\mathbf{x}) W_{jY}(\mathbf{x}') \xi_{ij}(\mathbf{x} - \mathbf{x}')
    + \delta_D(\mathbf{x} - \mathbf{x}') S_{XY}(\mathbf{x}), \qquad S_{XY}(\mathbf{x}) = \sum_i \bar{n}_{i,XY}(\mathbf{x}) w_{iX}(\mathbf{x}) w_{iY}(\mathbf{x}),

with :math:`W_{iX} = \bar{n}_i w_{iX}`, :math:`\xi_{ij}` the cross-correlation function of tracers :math:`i` and :math:`j`,
and :math:`\bar{n}_{i,XY}` the density of the objects of tracer :math:`i` common to :math:`X` and :math:`Y`: distinct tracers
are distinct objects, so only a tracer with itself contributes to the shot noise. With the approximation of arXiv:1811.05714
(the power spectrum varies slowly across the Fourier-space width of the window), the Gaussian covariance of the
power spectrum :math:`\hat{P}^X = |F_X|^2 / I_X`, :math:`I_X = \int d^3x \, (\sum_i W_{iX})^2`, reads

.. math::

    \mathrm{Cov}\left[\hat{P}^X(\mathbf{k}), \hat{P}^Y(\mathbf{k}')\right] = \frac{|T_{XY}(\mathbf{k}, \mathbf{k}')|^2 + |T_{XY}(\mathbf{k}, -\mathbf{k}')|^2}{I_X I_Y}, \qquad
    T_{XY}(\mathbf{k}, \mathbf{k}') = \sum_{ij} P_{ij} \, \widetilde{W_{iX} W_{jY}}(\mathbf{k} - \mathbf{k}') + \widetilde{S}_{XY}(\mathbf{k} - \mathbf{k}'),

with :math:`P_{ij}` the cross power spectrum of tracers :math:`i` and :math:`j`, evaluated at :math:`\mathbf{k}` and :math:`\mathbf{k}'`
as in :mod:`jaxpower.cov2`. This is the single-tracer formula of :mod:`jaxpower.cov2`, where the product
"power spectrum times window" :math:`P \, W_X W_Y` is replaced by the sum over pairs of tracers :math:`\sum_{ij} P_{ij} W_{iX} W_{jY}`:
:func:`compute_fkp2_unified_covariance_window` computes the windows for all pairs of tracers, and
:func:`compute_unified_spectrum2_covariance` contracts them with the power spectra.

The number of windows grows as the fourth power of the number of tracers. It can be reduced with ``components``:
if the density contrast of each tracer is a linear combination of a few component fields :math:`c`,
:math:`\delta_i(\mathbf{x}) = \sum_c a_{ci}(\mathbf{x}) \delta_c(\mathbf{x})`, then

.. math::

    \sum_{ij} P_{ij} W_{iX} W_{jY} = \sum_{cc'} P_{cc'} W_{cX} W_{c'Y}, \qquad W_{cX}(\mathbf{x}) = \sum_i a_{ci}(\mathbf{x}) W_{iX}(\mathbf{x}).

For instance, with linear bias and redshift-space distortions, :math:`\delta_i = b_i \delta_m + f \mu^2 \delta_m`: two components,
:math:`a_{bi} = b_i` and :math:`a_{fi} = 1`, of power spectra :math:`P_{bb} = P_m`, :math:`P_{bf} = f \mu^2 P_m`, :math:`P_{ff} = f^2 \mu^4 P_m`,
whatever the number of tracers. The coefficients may vary from object to object, e.g. to follow the evolution of
the bias and of the growth with redshift: :math:`a_{bi} = b_i(z) D(z)`, :math:`a_{fi} = f(z) D(z)`.
By default, the components are the tracers themselves.

Example
-------
Two overlapping redshift bins A, B of a unified catalog of LRG, ELG and QSO. ``data[tracer]``, ``randoms[tracer]`` are the
parent catalogs (:class:`ParticleField`) of each tracer, with the weights of the power spectrum measurement (including the bias),
and ``zdata[tracer]``, ``zrandoms[tracer]`` their redshifts::

    zlim = {'A': (0.8, 1.0), 'B': (0.9, 1.1)}

    def select(particles, z, zmin, zmax):  # same particles, zero weights outside of the bin
        return particles.clone(weights=particles.weights * ((z >= zmin) & (z < zmax)))

    fkps = {field: {tracer: FKPField(select(data[tracer], zdata[tracer], *lim), select(randoms[tracer], zrandoms[tracer], *lim))
                    for tracer in ['LRG', 'ELG', 'QSO']} for field, lim in zlim.items()}
    windows = compute_fkp2_unified_covariance_window(fkps, edges={'step': mattrs.cellsize.min()}, basis='bessel', los='local',
                                                     split=[42, 43, 44], resampler='tsc', interlacing=3, compensate=True)
    windows = windows.map(lambda window: interpolate_window_function(window, coords=np.logspace(-2, 8, 8 * 1024)), level=1)
    # theory: auto and cross power spectra of the tracers, ObservableTree([...], fields=[('LRG', 'LRG'), ('LRG', 'ELG'), ...]);
    # compute_unified_spectrum2_theory(windows, theory) should match the power spectrum measured in each bin
    covariance = compute_unified_spectrum2_covariance(windows, theory, flags=['smooth', 'fftlog'])
    covariance.at.observable.get(fields=('A', 'A'))  # covariance of the power spectrum of bin A
"""

import ast
import time
import numbers
import logging
import itertools

import numpy as np
import jax
from jax import numpy as jnp

from .mesh import split_particles
from .mesh2 import BinMesh2CorrelationPoles, compute_mesh2, FKPField
from .types import CovarianceMatrix, ObservableTree
from .utils import legendre_product, get_spherical_jn
from .cov2 import Correlation2Spectrum, matrix_rebin


logger = logging.getLogger('CovUnifiedTracer2')


def _format_unified_fkps(fkps, fields=None, tracers=None):
    """Return ``{field: {tracer: fkp}}``, the unified fields, the tracers, and whether one unified field was given without name."""
    single = True
    if isinstance(fkps, dict):
        if all(isinstance(fkp, dict) for fkp in fkps.values()):  # {field: {tracer: fkp}}
            single = False
            if fields is None: fields = list(fkps)
            fkps = [fkps[field] for field in fields]
        else:  # {tracer: fkp}
            fkps = [fkps]
        if tracers is None:
            tracers = []
            for fkp in fkps: tracers += [tracer for tracer in fkp if tracer not in tracers]
        fkps = [[fkp.get(tracer, None) for tracer in tracers] for fkp in fkps]
    elif isinstance(fkps, (tuple, list)):
        if any(isinstance(fkp, (tuple, list)) for fkp in fkps):  # one list of tracers for each unified field
            single = False
            fkps = [list(fkp) if isinstance(fkp, (tuple, list)) else [fkp] for fkp in fkps]
        else:  # the tracers of one unified field
            fkps = [list(fkps)]
    else:
        fkps = [[fkps]]
    single_field = single and fields is None
    if fields is None: fields = list(range(len(fkps)))
    fields = list(fields)
    if len(fields) != len(fkps):
        raise ValueError(f'{len(fkps):d} unified fields are provided, but fields = {fields}')
    if len(set(fields)) != len(fields):
        raise ValueError(f'fields must be unique, found {fields}')
    ntracers = len(fkps[0])
    if any(len(fkp) != ntracers for fkp in fkps):
        raise ValueError('provide the same number of tracers for each unified field (None for a tracer absent from a field)')
    if tracers is None: tracers = list(range(ntracers))
    tracers = list(tracers)
    if len(tracers) != ntracers:
        raise ValueError(f'{ntracers:d} tracers are provided, but tracers = {tracers}')
    if len(set(tracers)) != len(tracers):
        raise ValueError(f'tracers must be unique, found {tracers}')
    fkps = {field: dict(zip(tracers, fkp)) for field, fkp in zip(fields, fkps)}
    for field in fields:
        if all(fkp is None for fkp in fkps[field].values()):
            raise ValueError(f'unified field {field} has no tracer')
    return fkps, fields, tracers, single_field


def _format_components(components, tracers):
    """Return the components, and their coefficients ``{component: {tracer: coefficient}}`` (vanishing coefficients are dropped)."""
    if components is None:
        return list(tracers), {tracer: {tracer: 1.} for tracer in tracers}
    coeffs = {}
    for component, values in dict(components).items():
        if isinstance(values, dict):
            unknown = [tracer for tracer in values if tracer not in tracers]
            if unknown:
                raise ValueError(f'component {component}: tracers {unknown} are not in tracers {tracers}')
            values = [values.get(tracer, None) for tracer in tracers]
        elif isinstance(values, (tuple, list)):
            values = list(values)
            if len(values) != len(tracers):
                raise ValueError(f'component {component}: provide one coefficient for each of the {len(tracers):d} tracers {tracers}, found {len(values):d}')
        else:
            raise ValueError(f'component {component}: provide a list of coefficients, one for each of the tracers {tracers}, or a dictionary of them')
        coeffs[component] = {tracer: value for tracer, value in zip(tracers, values)
                             if value is not None and not (np.ndim(value) == 0 and not isinstance(value, dict) and value == 0.)}
        if not coeffs[component]:
            raise ValueError(f'component {component} has no tracer')
    return list(coeffs), coeffs


def _format_shared(shared, fields):
    """Return the parent of each unified field: the fields of a shared group are selections of the same catalogs."""
    parents = {field: field for field in fields}
    if shared is None or shared is False:
        return parents
    if shared is True:
        shared = [list(fields)]
    else:
        shared = list(shared)
        if shared and not isinstance(shared[0], (tuple, list)):
            shared = [shared]
    seen = []
    for group in shared:
        group = list(group)
        for field in group:
            if field not in parents:
                raise ValueError(f'shared field {field} is not in fields {fields}')
            if field in seen:
                raise ValueError(f'field {field} appears in several shared groups; merge them into one')
            seen.append(field)
        for field in group[1:]:
            parents[field] = group[0]
    return parents


def _get_half_terms(components, same=False):
    r"""
    Pairs of components :math:`(c, c')` of the window products :math:`W_{cX} W_{c'Y}`.
    These are symmetric in :math:`(c, c')` if :math:`X = Y` (``same``), in which case only :math:`c \leq c'` is kept.
    """
    if same:
        return [(component1, component2) for icomponent, component1 in enumerate(components) for component2 in components[icomponent:]]
    return list(itertools.product(components, repeat=2))


def compute_fkp2_unified_covariance_window(fkps, bin=None, los='local', fields=None, tracers=None, components=None,
                                           shared=True, split=None, shotnoise_randoms=False, cache=True, **kwargs):
    r"""
    Compute the window matrices (WW, WS, SW, SS) for the 2-point covariance of a unified tracer (arXiv:2608.27830),
    i.e. a catalog made of several tracers, and of its selections (*unified fields*), e.g. overlapping redshift bins.
    See :func:`compute_unified_spectrum2_covariance` for the covariance itself.

    For each pair :math:`(X, Y)` of unified fields, the windows enter the covariance of the power spectra of :math:`X` and :math:`Y`,
    and are normalized by :math:`I_X I_Y`, :math:`I_X = \int d^3x \, W_X^2`, :math:`W_X = \sum_i W_{iX}` the window of the unified field.
    They correlate (with the conventions of :func:`jaxpower.cov2.compute_fkp2_covariance_window`):

    - WW: :math:`W_{cX} W_{c'Y}` and :math:`W_{dX} W_{d'Y}`, for all components :math:`c, c', d, d'`
    - WS: :math:`W_{cX} W_{c'Y}` and the shot noise :math:`S_{XY}`
    - SW: :math:`S_{XY}` and :math:`W_{dX} W_{d'Y}`
    - SS: :math:`S_{XY}` and :math:`S_{XY}`

    with :math:`W_{cX} = \sum_i a_{ci} W_{iX}` the window of component :math:`c` (by default, the tracers themselves),
    and :math:`S_{XY} = \sum_i \bar{n}_{i,XY} w_{iX} w_{iY}` the shot noise of the objects common to :math:`X` and :math:`Y`.

    As in :func:`jaxpower.cov2.compute_fkp2_covariance_window`, the shot noise is painted from the randoms, their :math:`w_{iX} w_{iY}`
    scaled to the sum of those of the data. The randoms must then follow the data in the mean of :math:`w_{iX} w_{iY}`,
    not only in that of the weights, everywhere: this fails if their weights include a completeness that modulates their density,
    or weights of the data drawn from the whole footprint, when those of the data depend on the local completeness.

    Parameters
    ----------
    fkps : list, dict
        FKP fields (:class:`FKPField`; or randoms as :class:`ParticleField`) of the tracers of the unified catalog,
        e.g. ``[fkp_LRG, fkp_ELG, fkp_QSO]`` or ``{'LRG': fkp_LRG, 'ELG': fkp_ELG, 'QSO': fkp_QSO}``.
        Weights are those used for the power spectrum measurement, including the bias weights.
        As for the measurement, each tracer is normalized separately: its randoms are scaled
        by the ratio :math:`\alpha` of the sum of its data weights to the sum of its randoms weights.
        For several unified fields, a list of such lists, e.g. ``[[fkp_LRG_A, fkp_ELG_A], [fkp_LRG_B, fkp_ELG_B]]``,
        or a dictionary of such dictionaries, e.g. ``{'A': {'LRG': fkp_LRG_A, 'ELG': fkp_ELG_A}, 'B': {...}}``.
        ``None`` for a tracer absent from a unified field.
    bin : BinMesh2CorrelationPoles, optional
        Binning operator.
    los : str, optional
        If ``los`` is 'firstpoint' or 'local' (resp. 'endpoint'), use local (varying) first point (resp. end point) line-of-sight.
        Else, may be 'x', 'y' or 'z', for one of the Cartesian axes.
        Else, a 3-vector.
    fields : list, optional
        Identifiers of the unified fields (default: [0, 1, 2, ...], or the keys of ``fkps``).
    tracers : list, optional
        Identifiers of the tracers (default: [0, 1, 2, ...], or the keys of ``fkps``).
    components : dict, optional
        Component fields of which the density contrast of each tracer is a linear combination, :math:`\delta_i = \sum_c a_{ci} \delta_c`:
        a dictionary ``{component: coefficients}``, with for ``coefficients`` a list of :math:`a_{ci}`, one for each tracer,
        or a dictionary ``{tracer: a_ci}`` (0 for the tracers left out).
        Each :math:`a_{ci}` is a number, or an array with one value for each of the randoms of tracer :math:`i`
        (e.g. the bias at the redshift of each random); or a dictionary of those, one for each unified field,
        if the randoms differ from one unified field to another.
        For instance, with linear bias and redshift-space distortions, ``{'b': [b_LRG, b_ELG, b_QSO], 'f': [1., 1., 1.]}``:
        :func:`compute_unified_spectrum2_covariance` then takes the power spectra ``('b', 'b')``, ``('b', 'f')`` and ``('f', 'f')``.
        The number of windows scales as the fourth power of the number of components.
        By default, the components are the tracers: :func:`compute_unified_spectrum2_covariance` takes
        the auto and cross power spectra of the tracers.
    shared : bool, list of tuples, optional
        Unified fields that share objects, hence have a common shot noise, e.g. two overlapping redshift bins.
        If ``True`` (default), all of them: for each tracer, the FKP fields of all unified fields must then be given
        as the same parent catalog: same particles (data and randoms), in the same order, that differ only through
        their weights, e.g. the parent weights times the indicator function of each redshift bin.
        The objects common to two unified fields are then those with nonzero weight in both.
        If ``False``, the unified fields are distinct samples.
        Else, groups of fields that share objects, e.g. ``[('A', 'B')]``.
    split : int or list, optional
        Random seeds, to paint each of the four window factors from a disjoint subsample of the randoms,
        which removes the randoms' self-pairs: a list of one seed for each tracer (see :func:`split_particles`:
        an integer, or a tuple ``(key, ids)``, with one id for each of the randoms of this tracer),
        or one integer, incremented from one tracer to the next.
    shotnoise_randoms : bool, optional
        If ``True``, add the shot noise of the randoms, :math:`\alpha_{iX} \alpha_{iY} \sum_\mathrm{randoms} w_{iX} w_{iY}`,
        to that of the data, :math:`\sum_\mathrm{data} w_{iX} w_{iY}`. This assumes that the unified fields of a shared group
        are measured with the same randoms. Default is ``False``, as in :func:`jaxpower.cov2.compute_fkp2_covariance_window`.
    cache : bool, optional
        If ``True`` (default), keep the painted windows of the four factors in memory, :math:`4 N_\mathrm{tracer}` meshes
        (and :math:`4 N_\mathrm{component}` more if ``components`` are provided). Else, paint them whenever they are needed,
        which is slower but only holds a few meshes.
    kwargs : dict
        Additional arguments for mesh painting, see :meth:`ParticleField.paint`.

    Returns
    -------
    windows : ObservableTree
        Window matrices WW, WS, SW and SS, each labelled by the unified ``fields`` :math:`(X, Y, X, Y)`,
        and the ``components`` :math:`(c, c', d, d')` (WW), :math:`(c, c')` (WS), :math:`(d, d')` (SW).
        Unified fields whose painted windows do not overlap at all, :math:`\int d^3x \, W_X W_Y = 0`, have no window:
        their covariance vanishes in the approximation of arXiv:1811.05714.
        ``attrs`` hold, for each unified field: 'norm', the normalization :math:`I_X` of its power spectrum,
        and 'mixing', the fractions :math:`\int d^3x \, W_{cX} W_{c'X} / I_X` of each pair of components,
        see :func:`compute_unified_spectrum2_theory`.
    """
    fkps, fields, tracers, single_field = _format_unified_fkps(fkps, fields=fields, tracers=tracers)
    components, coeffs = _format_components(components, tracers)
    parents = _format_shared(shared, fields)
    mattrs = next(fkp for field in fields for fkp in fkps[field].values() if fkp is not None).attrs
    if bin is None:
        kw = {'edges': None, 'ells': tuple(range(0, 9, 2)), 'basis': None, 'klimit': None, 'batch_size': None}
        for name in kw: kw[name] = kwargs.pop(name, kw[name])
        edges = kw.pop('edges', None)
        if edges is None: edges = {}
        bin = BinMesh2CorrelationPoles(mattrs, edges=edges, **kw)

    def get_randoms(fkp):
        return fkp.randoms if isinstance(fkp, FKPField) else fkp

    def get_particles(fkp):
        return [fkp.data, fkp.randoms] if isinstance(fkp, FKPField) else [fkp]

    # Unified fields with the same parent are selections of the same catalogs
    for field, tracer in itertools.product(fields, tracers):
        fkp, pfkp = fkps[field][tracer], fkps[parents[field]][tracer]
        if fkp is None or pfkp is None or fkp is pfkp: continue
        error = ValueError(f'unified fields {parents[field]} and {field} share objects (see "shared"), so tracer {tracer} must be given as the same parent catalog '
                           '(same particles, in the same order, different weights) in both')
        if type(fkp) is not type(pfkp): raise error
        for particles, pparticles in zip(get_particles(fkp), get_particles(pfkp)):
            if particles.positions is pparticles.positions: continue
            if particles.positions.shape != pparticles.positions.shape or not bool(jnp.all(particles.positions == pparticles.positions)):
                raise error

    def shares(field1, field2):
        # Whether unified fields share objects, hence have a nonzero shot-noise window
        return parents[field1] == parents[field2]

    splits = None
    if split is not None:
        if isinstance(split, numbers.Integral):
            split = [split + itracer for itracer in range(len(tracers))]
        elif not isinstance(split, list):
            split = [split]
        if len(split) != len(tracers):
            raise ValueError(f'provide one random seed for each of the {len(tracers):d} tracers {tracers}, found {len(split):d}')
        splits = dict(zip(tracers, split))

    def get_coeff(coeff, field):
        return coeff[field] if isinstance(coeff, dict) else coeff

    compute_mesh2_window = jax.jit(compute_mesh2, static_argnames=['los'])
    windows = {name: {} for name in ['WW', 'WS', 'SW', 'SS']}
    norms = np.full(len(fields), np.nan)
    mixing = np.full((len(fields),) + (len(components),) * 2, np.nan)
    cellvolume = float(mattrs.cellsize.prod())

    def compute(fieldx, fieldy):
        # The four window factors, W_X W_Y W_X W_Y, are in the unified fields:
        quad = (fieldx, fieldy, fieldx, fieldy)
        t0 = time.time()
        # Disjoint subsamples of the randoms of each tracer, one for each of the four window factors;
        # unified fields that share objects get the same subsamples
        masks = {}
        for field, tracer in itertools.product(dict.fromkeys(quad), tracers):
            if fkps[field][tracer] is None: continue
            masks[field, tracer] = [None] * 4
            if splits is not None:
                randoms = get_randoms(fkps[field][tracer])
                masks[field, tracer] = split_particles(*[randoms] * 4, seed=[splits[tracer]], fields=[0] * 4, return_masks=True)

        def get_alpha(fkp, weights):
            # Scale the randoms of weights ``weights``, possibly a subsample, to the data; or to all the randoms if there is no data
            total = fkp.data.weights.sum() if isinstance(fkp, FKPField) else fkp.weights.sum()
            wsum = weights.sum()
            return total / jnp.where(wsum == 0., 1., wsum)

        def paint(randoms, weights, alpha):
            mesh = randoms.clone(weights=weights).paint(**kwargs, out='real')
            return alpha * mesh / mesh.cellsize.prod()

        meshes = {}

        def cached(key, func):
            if not cache: return func()
            if key not in meshes: meshes[key] = func()
            return meshes[key]

        def paint_tracer(islot, tracer, coeff=None):
            # Window W_iX of tracer i in the unified field of the window factor islot (times a_ci, if provided)
            fkp = fkps[quad[islot]][tracer]
            if fkp is None: return None
            randoms = get_randoms(fkp)
            weights = randoms.weights
            mask = masks[quad[islot], tracer][islot]
            if mask is not None: weights = weights * mask
            if not bool(jnp.any(weights != 0.)): return None
            alpha = get_alpha(fkp, weights)
            if coeff is not None: weights = weights * coeff
            return paint(randoms, weights, alpha)

        def get_tracer(islot, tracer):
            return cached(('tracer', islot, tracer), lambda: paint_tracer(islot, tracer))

        def get_unified(islot):
            # Window W_X of the unified field of the window factor islot
            mesh = None
            for tracer in tracers:
                tmp = get_tracer(islot, tracer)
                if tmp is not None: mesh = tmp if mesh is None else mesh + tmp
            return mesh

        def get_component(islot, component):
            # Window W_cX of component c in the unified field of the window factor islot

            def func():
                mesh = None
                for tracer, coeff in coeffs[component].items():
                    coeff = get_coeff(coeff, quad[islot])
                    if np.ndim(coeff) == 0:
                        tmp = get_tracer(islot, tracer)
                        if tmp is not None and coeff != 1.: tmp = coeff * tmp
                    else:
                        tmp = paint_tracer(islot, tracer, coeff=jnp.asarray(coeff))
                    if tmp is not None: mesh = tmp if mesh is None else mesh + tmp
                return mesh

            return cached(('component', islot, component), func)

        def get_S(islot):
            # Shot noise of the objects common to the unified fields of the window factors islot and islot + 1,
            # painted from the subsample of the randoms of the window factor islot
            field1, field2 = quad[islot], quad[islot + 1]
            if not shares(field1, field2): return None
            mesh = None
            for tracer in tracers:
                fkp1, fkp2 = fkps[field1][tracer], fkps[field2][tracer]
                if fkp1 is None or fkp2 is None: continue
                randoms1, randoms2 = get_randoms(fkp1), get_randoms(fkp2)
                weights = fweights = randoms1.weights * randoms2.weights
                mask = masks[field1, tracer][islot]
                if mask is not None: weights = weights * mask
                if not bool(jnp.any(weights != 0.)): continue
                if isinstance(fkp1, FKPField):
                    alpha = (fkp1.data.weights * fkp2.data.weights).sum()
                    if shotnoise_randoms:
                        alpha = alpha + get_alpha(fkp1, randoms1.weights) * get_alpha(fkp2, randoms2.weights) * fweights.sum()
                else:  # no data: all the randoms
                    alpha = fweights.sum()
                alpha = alpha / weights.sum()
                tmp = paint(randoms1, weights, alpha)
                mesh = tmp if mesh is None else mesh + tmp
            return mesh

        # Normalization I_X I_Y; with the windows of the same unified field taken from different window factors
        unified = [get_unified(islot) for islot in range(4)]
        if any(mesh is None for mesh in unified):
            raise ValueError(f'the weights of unified field {fieldx if unified[0] is None or unified[2] is None else fieldy} are all zero')
        norm = [(unified[0] * unified[2]).sum(), (unified[1] * unified[3]).sum()]
        overlap = float((unified[0] * unified[1]).sum())
        del unified
        if fieldx == fieldy:
            ifield = fields.index(fieldx)
            norms[ifield] = float(norm[0]) * cellvolume
            for (icomponent1, component1), (icomponent2, component2) in itertools.product(enumerate(components), repeat=2):
                mesh1, mesh2 = get_component(0, component1), get_component(2, component2)
                mixing[ifield, icomponent1, icomponent2] = 0. if mesh1 is None or mesh2 is None else float((mesh1 * mesh2).sum() / norm[0])
            mixing[ifield] = (mixing[ifield] + mixing[ifield].T) / 2.
        elif overlap == 0.:
            # W_X W_Y vanishes everywhere. Not so with interlacing, which rings: disjoint fields then get (negligible) windows
            logger.info(f'unified fields {fieldx} and {fieldy} do not overlap: no window')
            return
        norm = norm[0] * norm[1]
        update = dict(norm=[norm * jnp.ones_like(bin.xavg)] * len(bin.ells))

        def get_pair(islot, term):
            mesh1, mesh2 = get_component(islot, term[0]), get_component(islot + 1, term[1])
            if mesh1 is None or mesh2 is None: return None
            return mesh1 * mesh2

        terms = _get_half_terms(components, same=fieldx == fieldy)
        S0, S2 = get_S(0), get_S(2)
        nwindows = 0
        for term1 in terms:
            W0 = get_pair(0, term1)
            if W0 is None: continue
            if S2 is not None:
                windows['WS'][quad, term1] = compute_mesh2_window(W0, S2, bin=bin, los=los).clone(**update)
                nwindows += 1
            for term2 in terms:
                W1 = get_pair(2, term2)
                if W1 is None: continue
                windows['WW'][quad, term1 + term2] = compute_mesh2_window(W0, W1, bin=bin, los=los).clone(**update)
                nwindows += 1
                del W1
            del W0
        if S0 is not None:
            for term2 in terms:
                W1 = get_pair(2, term2)
                if W1 is None: continue
                windows['SW'][quad, term2] = compute_mesh2_window(S0, W1, bin=bin, los=los).clone(**update)
                nwindows += 1
                del W1
            if S2 is not None:
                windows['SS'][quad, None] = compute_mesh2_window(S0, S2, bin=bin, los=los).clone(**update)
                nwindows += 1
        logger.info(f'unified fields {fieldx} x {fieldy}: {nwindows:d} windows in {time.time() - t0:.1f} s')

    for fieldx, fieldy in itertools.combinations_with_replacement(fields, 2):
        compute(fieldx, fieldy)

    trees, types = [], []
    for name in windows:
        if not windows[name]: continue
        labels = dict(fields=[label[0] for label in windows[name]])
        if name != 'SS': labels.update(components=[label[1] for label in windows[name]])
        trees.append(ObservableTree(list(windows[name].values()), **labels))
        types.append(name)
    attrs = dict(fields=repr(fields), tracers=repr(tracers), components=repr(components), single_field=single_field, norm=norms, mixing=mixing)
    return ObservableTree(trees, types=types, attrs=attrs)


def _get_unified_attrs(window2):
    attrs = getattr(window2, 'attrs', {})
    if any(name not in attrs for name in ['fields', 'components', 'mixing']):
        raise ValueError('provide the windows computed by compute_fkp2_unified_covariance_window')
    fields, components = [list(ast.literal_eval(str(attrs[name]))) for name in ['fields', 'components']]
    return fields, components, np.asarray(attrs['mixing']), bool(attrs.get('single_field', False))


def _format_unified_poles(poles, components):
    """Return the theory power spectrum multipoles for each pair of components."""
    if 'fields' not in poles.labels(return_type='keys'):
        if len(components) > 1:
            raise ValueError(f'provide the power spectra of all pairs of components {components}, as an ObservableTree with "fields"')
        poles = ObservableTree([poles], fields=[(components[0],) * 2])
    available = [tuple(field) for field in poles.fields]
    toret = {}
    for pair in itertools.product(components, repeat=2):
        for field in [pair, pair[::-1]]:
            if field in available:
                toret[pair] = poles.get(fields=poles.fields[available.index(field)])
                break
        else:
            raise ValueError(f'input poles {pair} are required')
    ells = list(toret[(components[0],) * 2].ells)
    for pair, pole in toret.items():
        if list(pole.ells) != ells:
            raise ValueError(f'input poles {pair} have multipoles {list(pole.ells)}, different from {ells}')
    if any(ell % 2 for ell in ells):
        raise NotImplementedError(f'only even multipoles are implemented, found {ells}')
    return toret, ells


def compute_unified_spectrum2_theory(window2, poles):
    r"""
    Return the power spectrum multipoles of the unified fields, given those of the components, neglecting the window convolution:

    .. math::

        P^X(k) = \sum_{cc'} \frac{\int d^3x \, W_{cX} W_{c'X}}{\int d^3x \, W_X^2} P_{cc'}(k).

    This is the model of the measured power spectrum of the unified catalog which the covariance of
    :func:`compute_unified_spectrum2_covariance` assumes: it should match the measurement (up to the window convolution).

    Parameters
    ----------
    window2 : ObservableTree
        Window matrices, from :func:`compute_fkp2_unified_covariance_window`.
    poles : ObservableTree or Mesh2SpectrumPoles
        Power spectrum multipoles of each pair of components, see :func:`compute_unified_spectrum2_covariance`.

    Returns
    -------
    theory : ObservableTree or Mesh2SpectrumPoles
        Power spectrum multipoles of each unified field :math:`X`, labelled ``fields=(X, X)``;
        or :class:`Mesh2SpectrumPoles` if there is one unified field, which was given no name.
    """
    fields, components, mixing, single_field = _get_unified_attrs(window2)
    poles, ells = _format_unified_poles(poles, components)
    template = poles[(components[0],) * 2]
    theory = []
    for ifield, field in enumerate(fields):
        value = sum(mixing[ifield, icomponent1, icomponent2] * np.asarray(poles[component1, component2].value())
                    for (icomponent1, component1), (icomponent2, component2) in itertools.product(enumerate(components), repeat=2))
        theory.append(template.clone(value=value))
    if single_field:
        return theory[0]
    return ObservableTree(theory, fields=[(field, field) for field in fields])


def _enable_x64():
    """Context in which JAX computes in double precision, whatever the global setting."""
    if hasattr(jax, 'enable_x64'):
        return jax.enable_x64(True)
    from jax.experimental import enable_x64
    return enable_x64()


def _compute_window_blocks(windows, kedges, q1, q2, method='bessel', delta=None, cache=None):
    r"""
    Same as :func:`jaxpower.cov2.compute_spectrum2_covariance_window_block` (same :math:`k`-bins for both axes),
    for a list of windows tabulated at the same separations, in one go: there is one window for each
    combination of four components, and what they share (transforms, spherical Bessel functions) is the bulk of the work.
    In double precision: in single precision the round-off of the transforms is 2e-3 of the largest element with fftlog.

    Returns
    -------
    blocks : list
        Window blocks, each of shape ``(n_k, n_k)``.
    """
    with _enable_x64():
        return _compute_window_blocks_x64(windows, kedges, q1, q2, method=method, delta=delta, cache=cache)


def _compute_window_blocks_x64(windows, kedges, q1, q2, method='bessel', delta=None, cache=None):
    if cache is None: cache = {}
    kedges = np.asarray(kedges)
    k = 0.5 * (kedges[:-1] + kedges[1:]) if kedges.ndim == 1 else np.mean(kedges, axis=-1)
    blocks = [np.zeros((k.size,) * 2) for window in windows]
    ws = [sum(legendre_product(q1, q2, q) * window.get(q).value().real if q in window.ells else jnp.zeros(()) for q in range(abs(q1 - q2), q1 + q2 + 1))
          for window in windows]
    index = [iw for iw, w in enumerate(ws) if w.size > 1]
    if not index: return blocks
    leaf = next(iter(windows[index[0]]))
    s = leaf.coords('s')
    ws = jnp.stack([jnp.asarray(ws[iw], dtype=float) for iw in index])
    nbatch = max(int(2**25 / (k.size * s.size)), 1)  # windows at a time: 2**25 elements

    def get_cached(name, func):
        # The transforms only depend on the separations, which all windows share
        key = (name, s.size, float(s[0]), float(s[-1]))
        if key not in cache: cache[key] = func()
        return cache[key]

    if method == 'fftlog':
        fftlog = get_cached(('fftlog', q1, q2), lambda: Correlation2Spectrum(s, (q1, q2), check_level=1))
        M = matrix_rebin(kedges, fftlog.k, wt=fftlog.k**2, interp_order=3, cache=cache.setdefault('rebin', []))
        # The transforms act on the last axis: one more leading axis for the windows
        values = [fftlog.contracted(ws[start:start + nbatch, None, :], M, M) for start in range(0, len(index), nbatch)]
    else:
        if 'volume' in leaf.values():
            vol = leaf.values('volume')
            s = np.where(vol == 0, 0, s)
            ws = jnp.where(vol == 0, 1, ws) * vol
        # sum_s w(s) j_q1(k1 s) j_q2(k2 s) for all (k1, k2), as a matrix product
        jn = [get_cached(('bessel', q), lambda: get_spherical_jn(q)(jnp.asarray(k)[:, None] * jnp.asarray(s))) for q in [q1, q2]]
        values = [(jn[0] * ws[start:start + nbatch, None, :]) @ jn[1].T for start in range(0, len(index), nbatch)]
    values = np.concatenate([np.asarray(value) for value in values], axis=0)
    if delta is not None and method != 'fftlog':
        values = values * (np.abs(k[:, None] - k) <= delta)
    for iw, value in zip(index, values):
        blocks[iw] = value
    return blocks


def compute_unified_spectrum2_covariance(window2, poles, delta=None, return_type=None, flags=('smooth',)):
    r"""
    Compute the covariance matrix of the power spectrum multipoles of a unified tracer (arXiv:2608.27830),
    and of its selections (*unified fields*), e.g. overlapping redshift bins, given window matrices and power spectra.

    For unified fields :math:`X, Y`, the covariance of :math:`P^X` and :math:`P^Y` is that of
    :func:`jaxpower.cov2.compute_spectrum2_covariance`, where the product of the power spectrum
    and the window, :math:`P \, W_X W_Y`, is replaced by the sum over all pairs of components (by default, tracers),
    :math:`\sum_{cc'} P_{cc'} W_{cX} W_{c'Y}`. It gets the clustering of all pairs of objects of :math:`X` and :math:`Y`,
    weighted by the windows of their intersection, and the shot noise of the objects that :math:`X` and :math:`Y` share,
    for each tracer.

    For the multipoles :math:`\ell \neq \ell'`, the clustering term of :math:`\mathrm{Cov}[P_\ell(k), P_{\ell'}(k')]` is not symmetric
    in :math:`(k, k')`: :math:`\ell` goes with :math:`k` and :math:`\ell'` with :math:`k'`.
    :func:`jaxpower.cov2.compute_spectrum2_covariance` returns its average with its transpose instead, so both agree for
    :math:`\ell = \ell'` and for :math:`k = k'` only.

    Parameters
    ----------
    window2 : ObservableTree
        Window matrices (WW, WS, SW, SS), from :func:`compute_fkp2_unified_covariance_window`.
    poles : ObservableTree or Mesh2SpectrumPoles
        Power spectrum multipoles (without shot noise, nor window convolution) of each pair of components
        :math:`(c, c')`, labelled ``fields=(c, c')``; :math:`(c', c)` is taken to be the same if not provided.
        By default, the components are the tracers: provide their auto and cross power spectra.
        A single :class:`Mesh2SpectrumPoles` instance can be provided if there is one component only.
        Mind that the spectra are those of the tracers themselves: the bias weights of the unified catalog are in the windows.
    delta : float, optional
        Maximum :math:`|k_i - k_j|` for which to compute the covariance.
    return_type : str, optional
        If 'list', return the clustering (WW), clustering x shot noise (WS) and shot noise (SS) terms separately.
    flags : tuple, optional
        Flags controlling the computation, as in :func:`jaxpower.cov2.compute_spectrum2_covariance`:
        - 'smooth' (default): no binning effects: the covariance is evaluated at the centre of the :math:`k`-bins of ``poles``,
          which must then be narrower than the Fourier-space width of the window (rebin the covariance afterwards)
        - 'fftlog': same as 'smooth', but using 2D fftlog instead of naive spherical Bessel integration, and integrating over the :math:`k`-bins.

    Returns
    -------
    cov : CovarianceMatrix
        Covariance matrix of the power spectrum multipoles of the unified fields :math:`X`, labelled ``fields=(X, X)``
        (no such label if there is one unified field, which was given no name). The value of its observable is
        the theory power spectrum of the unified fields, see :func:`compute_unified_spectrum2_theory`.
    """
    assert 'smooth' in flags, 'only "smooth" approximation is implemented'
    method = 'fftlog' if 'fftlog' in flags else 'bessel'
    fields, components, mixing, single_field = _get_unified_attrs(window2)
    observable = compute_unified_spectrum2_theory(window2, poles)
    poles, ells = _format_unified_poles(poles, components)
    ills = list(range(len(ells)))

    def _edges_from_centers(x):
        """Return bin edges from bin centers."""
        x = np.asarray(x)
        if x.ndim != 1 or np.any(x[1:] <= x[:-1]):
            raise ValueError("x must be 1D and strictly increasing")
        edges = np.empty(len(x) + 1, dtype=x.dtype)
        edges[1:-1] = 0.5 * (x[:-1] + x[1:])
        edges[0] = np.maximum(x[0] - 0.5 * (x[1] - x[0]), 0)
        edges[-1] = x[-1] + 0.5 * (x[-1] - x[-2])
        return edges

    template = poles[(components[0],) * 2].get(ells[0])
    k = template.coords('k', center='mid_if_edges_and_nan')
    kedges = template.edges('k', default=_edges_from_centers(k))
    pk = {pair: [np.asarray(pole.get(ell).value(), dtype=float) for ell in ells] for pair, pole in poles.items()}
    for pair in pk:
        if any(value.shape != k.shape for value in pk[pair]):
            raise ValueError(f'input poles {pair} must be on the same wavenumbers for all components and multipoles')

    # Windows, as dictionaries {(fields, components): window}
    windows = {name: {} for name in ['WW', 'WS', 'SW', 'SS']}
    for name in windows:
        if name not in window2.types: continue
        tree = window2.get(types=name)
        wcomponents = tree.components if name != 'SS' else [None] * len(tree.fields)
        for field, component, window in zip(tree.fields, wcomponents, tree):
            windows[name][tuple(field), None if component is None else tuple(component)] = window

    def symmetrize(*windows):
        # Window symmetrized over the order of its two factors, as in jaxpower.cov2
        # A window is missing if it vanishes, e.g. that of a tracer absent from a unified field
        windows = [window for window in windows if window is not None]
        if not windows: return None
        return windows[0].clone(value=sum(window.value() for window in windows) / 2.)

    cache = {}

    def get_blocks(windows, q1, q2):
        # Windows in (k, k'), as a dictionary
        labels = [label for label, window in windows.items() if window is not None]
        return dict(zip(labels, _compute_window_blocks([windows[label] for label in labels], kedges, q1, q2, method=method, delta=delta, cache=cache)))

    # Multipoles q of the windows, given those ell of the covariance and p of the power spectrum
    qs = sorted({q for ell, p in itertools.product(ells, ells) for q in range(abs(ell - p), ell + p + 1) if legendre_product(ell, p, q) != 0.})
    cov_WW, cov_WS, cov_SS = {}, {}, {}

    for fieldx, fieldy in itertools.combinations_with_replacement(fields, 2):
        quad = (fieldx, fieldy, fieldx, fieldy)
        same = fieldx == fieldy
        terms = _get_half_terms(components, same=same)
        cov_WW[quad], cov_WS[quad], cov_SS[quad] = ([[np.zeros((len(k),) * 2) for ell in ells] for ell in ells] for i in range(3))

        def get_pk(q, ill):
            # sum_p (legendre coefficient) P_p, for the power spectrum P that multiplies each window W_cX W_c'Y
            ps = [(ip, legendre_product(ells[ill], p, q)) for ip, p in enumerate(ells)]
            ps = [(ip, coeff) for ip, coeff in ps if coeff != 0.]
            if not ps: return None
            toret = {}
            for term in terms:
                toret[term] = sum(coeff * pk[term][ip] for ip, coeff in ps)
                if same and term[1] != term[0]:  # W_cX W_c'X is symmetric in (c, c')
                    toret[term] = toret[term] + sum(coeff * pk[term[::-1]][ip] for ip, coeff in ps)
            return toret

        pkq = {(q, ill): get_pk(q, ill) for q in qs for ill in ills}

        # WW; the symmetrized window is the same for (term1, term2) and (term2, term1)
        sym = {(term1, term2): symmetrize(windows['WW'].get((quad, term1 + term2), None), windows['WW'].get((quad, term2 + term1), None))
               for term1, term2 in itertools.combinations_with_replacement(terms, 2)}
        if any(window is not None for window in sym.values()):
            for q1, q2 in itertools.product(qs, qs):
                blocks = get_blocks(sym, q1, q2)
                for ill1, ill2 in itertools.product(ills, ills):
                    pk1, pk2 = pkq[q1, ill1], pkq[q2, ill2]
                    if pk1 is None or pk2 is None: continue
                    ell1, ell2 = ells[ill1], ells[ill2]
                    # Both Wick pairings are equal: factor 2
                    coeff = 2 * (2 * ell1 + 1) * (2 * ell2 + 1) * (2 * q1 + 1) * (2 * q2 + 1) * (-1)**((q1 - q2) // 2)
                    for pair, wj in blocks.items():
                        for term1, term2 in dict.fromkeys([pair, pair[::-1]]):
                            # ell1, the power spectrum of term1 and the window multipole q1 go with k; ell2, term2 and q2 with k':
                            # the block is not symmetric in (k, k') if ell1 != ell2. One power spectrum is taken at k, the other at k',
                            # each one in turn: the sum is over both orders (term1, term2), which share the symmetrized window
                            cov_WW[quad][ill1][ill2] += coeff * pk1[term1][:, None] * pk2[term2] * wj
                del blocks

        # WS
        sym = {term: symmetrize(windows['WS'].get((quad, term), None), windows['SW'].get((quad, term), None)) for term in terms}
        if any(window is not None for window in sym.values()):
            for q1, q2 in sorted(set(itertools.product(qs, ells)) | set(itertools.product(ells, qs))):
                blocks = get_blocks(sym, q1, q2)
                # WS in k: window multipoles (q1, ell2)
                if q2 in ells:
                    ill2 = ells.index(q2)
                    for ill1 in ills:
                        pk1 = pkq[q1, ill1]
                        if pk1 is None: continue
                        coeff = 2 * (2 * ells[ill1] + 1) * (2 * q2 + 1) * (2 * q1 + 1) * (-1)**((q1 - q2) // 2)
                        for term, wj in blocks.items():
                            cov_WS[quad][ill1][ill2] += coeff * wj * pk1[term][:, None]
                # WS in k': window multipoles (ell1, q2)
                if q1 in ells:
                    ill1 = ells.index(q1)
                    for ill2 in ills:
                        pk2 = pkq[q2, ill2]
                        if pk2 is None: continue
                        coeff = 2 * (2 * q1 + 1) * (2 * ells[ill2] + 1) * (2 * q2 + 1) * (-1)**((q1 - q2) // 2)
                        for term, wj in blocks.items():
                            cov_WS[quad][ill1][ill2] += coeff * wj * pk2[term][None, :]
                del blocks

        # SS
        sym = {None: windows['SS'].get((quad, None), None)}
        if sym[None] is not None:
            for ill1, ill2 in itertools.product(ills, ills):
                ell1, ell2 = ells[ill1], ells[ill2]
                coeff = 2 * (2 * ell1 + 1) * (2 * ell2 + 1) * (-1)**((ell1 - ell2) // 2)
                cov_SS[quad][ill1][ill2] += coeff * get_blocks(sym, ell1, ell2)[None]

    def finalize(cov):
        nfields = len(fields)
        value = [[None for i in range(nfields)] for i in range(nfields)]
        for ifield1, ifield2 in itertools.combinations_with_replacement(range(nfields), 2):
            value[ifield1][ifield2] = np.block(cov[(fields[ifield1], fields[ifield2]) * 2])
            if ifield2 > ifield1:
                value[ifield2][ifield1] = value[ifield1][ifield2].T
            else:
                # Cov[P_ell(k), P_ell'(k')] = Cov[P_ell'(k'), P_ell(k)]: the two are projected separately, and agree to numerical precision
                value[ifield1][ifield2] = (value[ifield1][ifield2] + value[ifield1][ifield2].T) / 2.
        return CovarianceMatrix(observable=observable, value=np.block(value))

    covs = tuple(map(finalize, (cov_WW, cov_WS, cov_SS)))
    if return_type != 'list':
        covs = covs[0].clone(value=sum(cov.value() for cov in covs))
    return covs
