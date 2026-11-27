import itertools
from pathlib import Path

import numpy as np
import jax
from jax import random
from jax import numpy as jnp

from jaxpower import (MeshAttrs, FKPField, ParticleField, generate_uniform_particles, generate_gaussian_mesh, BinMesh2SpectrumPoles, compute_mesh2_spectrum,
                      Mesh2SpectrumPole, Mesh2SpectrumPoles, Mesh2CorrelationPole, Mesh2CorrelationPoles, compute_fkp2_covariance_window, compute_spectrum2_covariance, interpolate_window_function,
                      compute_fkp2_unified_covariance_window, compute_unified_spectrum2_covariance, compute_unified_spectrum2_theory)
from jaxpower.types import ObservableTree, read


dirname = Path('_tests')


def get_pk(boost=1.):
    from cosmoprimo.fiducial import DESI
    pk1d = DESI(engine='eisenstein_hu').get_fourier().pk_interpolator().to_1d(z=0.)
    return lambda k: boost * pk1d(k)


def get_poles(edges, coeffs=(1.,), ells=(0, 2, 4), pk=None):
    """Power spectrum multipoles ``coeffs[ill] * pk`` in the bins ``edges``."""
    if pk is None: pk = get_pk()
    k = 0.5 * (edges[:-1] + edges[1:])
    kw = dict(k=k, k_edges=np.column_stack([edges[:-1], edges[1:]]), nmodes=edges[1:]**3 - edges[:-1]**3)
    return Mesh2SpectrumPoles([Mesh2SpectrumPole(num_raw=coeff * pk(k), ell=ell, **kw) for ell, coeff in zip(ells, coeffs)])


def get_kaiser(b1, b2, f=0.8):
    """Multipoles of (b1 + f mu^2) (b2 + f mu^2)."""
    return [b1 * b2 + (b1 + b2) * f / 3. + f**2 / 5., (b1 + b2) * 2. * f / 3. + 4. * f**2 / 7., 8. * f**2 / 35.]


def get_test_fkp(mattrs, pattrs, seed, weight=1., density=1., xlim=(-np.inf, np.inf), ylims=((-np.inf, np.inf),), ialpha=20):
    """
    Tracer of density ``1e-4 * density`` in ``xlim[0] <= x < xlim[1]``, with exactly ``ialpha`` randoms for each data
    in each of the ranges of y ``ylims``. Then the ratio of data to randoms (of weights, and of squared weights) is the same for all tracers,
    in all selections made of ``ylims``: concatenating tracers into one catalog is the unified tracer.
    """
    size = int(1e-4 * density * pattrs.boxsize.prod())
    particles = [generate_uniform_particles(pattrs, factor * size, seed=seed + iseed).clone(attrs=mattrs) for iseed, factor in enumerate([1, ialpha])]
    keep = [np.zeros(p.size, dtype=bool) for p in particles]
    for ylim in ylims:
        masks = [np.asarray((p.positions[..., 0] >= xlim[0]) & (p.positions[..., 0] < xlim[1]) & (p.positions[..., 1] >= ylim[0]) & (p.positions[..., 1] < ylim[1])) for p in particles]
        ndata = min(masks[0].sum(), masks[1].sum() // ialpha)
        for imask, (mask, n) in enumerate(zip(masks, [ndata, ialpha * ndata])):
            keep[imask] |= mask & (np.cumsum(mask) <= n)
    return FKPField(*[p.clone(weights=weight * mask) for p, mask in zip(particles, keep)])


def select(fkp, ylim):
    """Selection of the catalog: same particles, zero weights outside of ``ylim[0] <= y < ylim[1]``."""
    return FKPField(*[p.clone(weights=p.weights * ((p.positions[..., 1] >= ylim[0]) & (p.positions[..., 1] < ylim[1]))) for p in [fkp.data, fkp.randoms]])


def concatenate(*fkps):
    return FKPField(ParticleField.concatenate([fkp.data for fkp in fkps]), ParticleField.concatenate([fkp.randoms for fkp in fkps]))


def assert_close(a, b, rtol=1e-5):
    a, b = np.asarray(a), np.asarray(b)
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b))
    assert np.max(np.abs(a - b)) <= rtol * max(np.max(np.abs(b)), np.max(np.abs(a))), np.max(np.abs(a - b)) / max(np.max(np.abs(b)), np.max(np.abs(a)))


def get_test_attrs():
    mattrs = MeshAttrs(boxsize=1000., boxcenter=[0., 0., 1200], meshsize=32)
    return mattrs, mattrs.clone(boxsize=500.)


def test_unified_single_tracer():
    # One tracer: the unified tracer is that of cov2, for one field and for two overlapping bins
    mattrs, pattrs = get_test_attrs()
    edges = np.arange(0., mattrs.knyq.max(), 0.02)
    theory = get_poles(edges, ells=(0,))
    kw = dict(ells=(0,), interlacing=2, resampler='tsc', los='local')
    fkp = get_test_fkp(mattrs, pattrs, seed=42)
    ylims = {'A': (-250., 80.), 'B': (-80., 250.)}
    bins = [select(fkp, ylim) for ylim in ylims.values()]
    fields = list(ylims)
    theories = ObservableTree([theory] * 4, fields=[('A', 'A'), ('A', 'B'), ('B', 'A'), ('B', 'B')])

    for split in [None, 42]:
        ref = compute_spectrum2_covariance(compute_fkp2_covariance_window(fkp, split=split, **kw), theory, return_type='list', delta=0.06)
        windows = compute_fkp2_unified_covariance_window(fkp, split=split, **kw)
        assert windows.types == ['WW', 'WS', 'SW', 'SS']
        assert np.allclose(windows.attrs['mixing'], 1.)
        covs = compute_unified_spectrum2_covariance(windows, theory, return_type='list', delta=0.06)
        for cov, cov_ref in zip(covs, ref):
            assert isinstance(cov.observable, Mesh2SpectrumPoles)  # one field, without name
            assert_close(cov.value(), cov_ref.value())
        assert_close(compute_unified_spectrum2_covariance(windows, theory, delta=0.06).value(), sum(cov.value() for cov in covs), rtol=1e-12)

    # Randoms only
    ref = compute_spectrum2_covariance(compute_fkp2_covariance_window(fkp.randoms, **kw), theory, return_type='list', delta=0.06)
    covs = compute_unified_spectrum2_covariance(compute_fkp2_unified_covariance_window(fkp.randoms, **kw), theory, return_type='list', delta=0.06)
    for cov, cov_ref in zip(covs, ref):
        assert_close(cov.value(), cov_ref.value())
    # Randoms only, split: each subsample stands for all the randoms, as with data = randoms
    # (jaxpower.cov2 does not rescale the subsamples: its WS and SS windows are then 4 and 16 times too large)
    windows = [compute_fkp2_unified_covariance_window(randoms, split=42, **kw) for randoms in [fkp.randoms, FKPField(fkp.randoms, fkp.randoms)]]
    assert np.allclose(windows[0].attrs['norm'], windows[1].attrs['norm'], rtol=1e-6)
    for name in ['WW', 'WS', 'SW', 'SS']:
        assert_close(windows[0].get(types=name).value(), windows[1].get(types=name).value())
    # With many randoms per cell, the subsamples give what all the randoms give
    dense = MeshAttrs(meshsize=8, boxsize=80., boxcenter=[40.] * 3)
    positions = np.repeat((np.moveaxis(np.indices((8,) * 3), 0, -1).reshape(-1, 3) + 0.1) * 10., 256, axis=0)
    kw_dense = dict(edges={'step': 5., 'max': 30.}, ells=(0,), los='z', resampler='ngp', interlacing=0)
    windows = [compute_fkp2_unified_covariance_window(ParticleField(positions, attrs=dense), split=split, **kw_dense) for split in [None, 42]]
    assert np.allclose(windows[1].attrs['norm'], windows[0].attrs['norm'], rtol=3e-2)
    for name in ['WW', 'WS', 'SW', 'SS']:
        zero_lag = [float(next(iter(window.get(types=name))).get(0).value()[0]) for window in windows]
        assert np.allclose(zero_lag[1], zero_lag[0], rtol=3e-2), (name, zero_lag)

    # Two overlapping bins
    ref = compute_spectrum2_covariance(compute_fkp2_covariance_window(bins, fields=fields, shared=[('A', 'B')], **kw), theories, return_type='list', delta=0.06)
    windows = compute_fkp2_unified_covariance_window([[fkp] for fkp in bins], fields=fields, **kw)
    covs = compute_unified_spectrum2_covariance(windows, theory, return_type='list', delta=0.06)
    for cov, cov_ref in zip(covs, ref):
        assert cov.observable.fields == [('A', 'A'), ('B', 'B')]
        assert_close(cov.value(), cov_ref.at.observable.get(fields=[('A', 'A'), ('B', 'B')]).value())
    # The normalization of the power spectrum of each bin
    cellvolume = float(mattrs.cellsize.prod())
    for fkp, norm in zip(bins, windows.attrs['norm']):
        mesh = fkp.data.sum() / fkp.randoms.sum() * fkp.randoms.paint(interlacing=2, resampler='tsc', out='real')
        assert np.allclose(norm, (mesh**2).sum() / cellvolume, rtol=1e-5)


def test_unified_tracers():
    # Several tracers in one unified catalog
    mattrs, pattrs = get_test_attrs()
    edges = np.arange(0., mattrs.knyq.max(), 0.02)
    theory = get_poles(edges, ells=(0,))
    nk = len(edges) - 1
    kw = dict(ells=(0,), interlacing=2, resampler='tsc', los='local')
    tracers = ['a', 'b']
    pairs = [('a', 'a'), ('a', 'b'), ('b', 'b')]

    # Different footprints, weights and densities, same clustering: the concatenated catalog is one tracer
    fkps = [get_test_fkp(mattrs, pattrs, seed=42, weight=2., xlim=(-250., 100.)), get_test_fkp(mattrs, pattrs, seed=52, weight=1.2, density=2., xlim=(-100., 250.))]
    ref = compute_spectrum2_covariance(compute_fkp2_covariance_window(concatenate(*fkps), **kw), theory, return_type='list', delta=0.06)
    theories = ObservableTree([theory] * 3, fields=pairs)
    windows = compute_fkp2_unified_covariance_window(fkps, tracers=tracers, **kw)
    assert len(windows.get(types='WW').fields) == 9 and windows.get(types='WS').components == pairs
    mixing = windows.attrs['mixing'][0]
    assert np.allclose(mixing.sum(), 1.) and np.allclose(mixing, mixing.T) and np.all(mixing > 0.)
    covs = compute_unified_spectrum2_covariance(windows, theories, return_type='list', delta=0.06)
    for cov, cov_ref in zip(covs, ref):
        assert_close(cov.value(), cov_ref.value())
    assert_close(compute_unified_spectrum2_theory(windows, theories).value(), theory.value(), rtol=1e-6)
    # Painting windows on the fly; inputs as dictionary; I/O
    fn = dirname / 'window_unified.h5'
    for windows2 in [compute_fkp2_unified_covariance_window(fkps, tracers=tracers, cache=False, **kw),
                     compute_fkp2_unified_covariance_window(dict(zip(tracers, fkps)), **kw)]:
        windows2.write(fn)
        covs2 = compute_unified_spectrum2_covariance(read(fn), theories, return_type='list', delta=0.06)
        for cov, cov2 in zip(covs, covs2):
            assert_close(cov.value(), cov2.value())
    # Disjoint subsamples of the randoms for each window factor: removes their shot noise, at the 1e-2 level
    windows2 = compute_fkp2_unified_covariance_window(fkps, tracers=tracers, split=42, **kw)
    assert windows2.attrs['norm'][0] < windows.attrs['norm'][0]
    covs2 = compute_unified_spectrum2_covariance(windows2, theories, return_type='list', delta=0.06)
    for cov, cov2 in zip(covs, covs2):
        assert_close(cov.value(), cov2.value(), rtol=2e-2)
    # Shot noise of the randoms: 1 + alpha, with the same alpha for all tracers
    covs2 = compute_unified_spectrum2_covariance(compute_fkp2_unified_covariance_window(fkps, tracers=tracers, shotnoise_randoms=True, **kw), theories, return_type='list', delta=0.06)
    for cov, cov2, power in zip(covs, covs2, [0, 1, 2]):
        assert_close((1. + 1. / 20.)**power * cov.value(), cov2.value())

    # Same window (up to a factor), different clustering: sum of the auto and cross power spectra P_ab of the tracers, weighted by I_ab / I
    fkps = [get_test_fkp(mattrs, pattrs, seed=42, weight=2.)]
    data = generate_uniform_particles(pattrs, 2 * fkps[0].data.size, seed=62).clone(attrs=mattrs)
    fkps.append(FKPField(data.clone(weights=1.2 * data.weights), fkps[0].randoms.clone(weights=0.6 * fkps[0].randoms.weights)))
    theories = ObservableTree([theory, theory.clone(value=0.7 * theory.value()), theory.clone(value=0.5 * theory.value())], fields=pairs)
    theories4 = ObservableTree([theories.get(fields=pair) for pair in [('a', 'a'), ('a', 'b'), ('a', 'b'), ('b', 'b')]], fields=[('a', 'a'), ('a', 'b'), ('b', 'a'), ('b', 'b')])
    ref = compute_spectrum2_covariance(compute_fkp2_covariance_window(fkps, fields=tracers, **kw), theories4, return_type='list', delta=0.06)
    windows = compute_fkp2_unified_covariance_window(fkps, tracers=tracers, **kw)
    covs = compute_unified_spectrum2_covariance(windows, theories, return_type='list', delta=0.06)
    mixing = windows.attrs['mixing'][0].ravel()  # (aa, ab, ba, bb)
    for cov, cov_ref in zip(covs, ref):
        assert_close(cov.value(), np.einsum('i,ikjl,j->kl', mixing, cov_ref.value().reshape(4, nk, 4, nk), mixing))
    # A different clustering changes the covariance
    assert not np.allclose(covs[0].value(), compute_unified_spectrum2_covariance(windows, ObservableTree([theory] * 3, fields=pairs), return_type='list', delta=0.06)[0].value(), rtol=1e-2)


def test_unified_components():
    # Linear bias and redshift-space distortions: two components (b, f) instead of the tracers, full multipoles
    mattrs, pattrs = get_test_attrs()
    edges = np.arange(0., mattrs.knyq.max(), 0.02)
    kw = dict(interlacing=2, resampler='tsc', los='local')
    tracers = ['a', 'b', 'c']
    bias = {'a': 2.1, 'b': 1.3, 'c': 1.7}
    fkps = [get_test_fkp(mattrs, pattrs, seed=42, weight=2., xlim=(-250., 100.)), get_test_fkp(mattrs, pattrs, seed=52, weight=1.2, density=2., xlim=(-100., 250.)),
            get_test_fkp(mattrs, pattrs, seed=62, weight=1.6, density=0.5)]
    pairs = [(tracer1, tracer2) for itracer1, tracer1 in enumerate(tracers) for tracer2 in tracers[itracer1:]]
    theories = ObservableTree([get_poles(edges, get_kaiser(bias[tracer1], bias[tracer2])) for tracer1, tracer2 in pairs], fields=pairs)
    f = 0.8
    kaiser = ObservableTree([get_poles(edges, [1., 0., 0.]), get_poles(edges, [f / 3., 2. * f / 3., 0.]), get_poles(edges, [f**2 / 5., 4. * f**2 / 7., 8. * f**2 / 35.])],
                            fields=[('b', 'b'), ('b', 'f'), ('f', 'f')])
    windows = compute_fkp2_unified_covariance_window(fkps, tracers=tracers, **kw)
    assert len(windows.get(types='WW').fields) == 6**2
    ref = compute_unified_spectrum2_covariance(windows, theories, return_type='list', delta=0.06)
    assert ref[0].value().shape == (3 * (len(edges) - 1),) * 2
    for components in [{'b': [bias[tracer] for tracer in tracers], 'f': [1.] * len(tracers)},
                       {'b': {tracer: bias[tracer] * jnp.ones(fkp.randoms.size) for tracer, fkp in zip(tracers, fkps)}, 'f': dict.fromkeys(tracers, 1.)}]:  # coefficient for each random
        windows2 = compute_fkp2_unified_covariance_window(fkps, tracers=tracers, components=components, **kw)
        assert len(windows2.get(types='WW').fields) == 3**2
        covs = compute_unified_spectrum2_covariance(windows2, kaiser, return_type='list', delta=0.06)
        for cov, cov_ref in zip(covs, ref):
            assert_close(cov.value(), cov_ref.value())
        assert_close(compute_unified_spectrum2_theory(windows2, kaiser).value(), compute_unified_spectrum2_theory(windows, theories).value(), rtol=1e-5)
    cov = sum(cov.value() for cov in ref)
    assert np.allclose(cov, cov.T, rtol=1e-10, atol=0.) and np.all(np.linalg.eigvalsh(cov) > 0.)

    import pytest
    with pytest.raises(ValueError):  # missing power spectra
        compute_unified_spectrum2_covariance(windows, kaiser)
    with pytest.raises(ValueError):
        compute_fkp2_unified_covariance_window(fkps, tracers=tracers, components={'b': [1., 1.]}, **kw)


def test_unified_overlapping_bins():
    # Two tracers, two overlapping bins A, B of the unified catalog
    mattrs, pattrs = get_test_attrs()
    edges = np.arange(0., mattrs.knyq.max(), 0.02)
    theory = get_poles(edges, ells=(0,))
    nk = len(edges) - 1
    kw = dict(ells=(0,), interlacing=2, resampler='tsc', los='local')
    tracers, fields = ['a', 'b'], ['A', 'B']
    pairs = [('a', 'a'), ('a', 'b'), ('b', 'b')]
    ylims = {'A': (-250., 80.), 'B': (-80., 250.)}
    regions = [(-250., -80.), (-80., 80.), (80., 250.)]
    fkps = [get_test_fkp(mattrs, pattrs, seed=42, weight=2., xlim=(-250., 100.), ylims=regions), get_test_fkp(mattrs, pattrs, seed=52, weight=1.2, density=2., xlim=(-100., 250.), ylims=regions)]
    bins = {field: {tracer: select(fkp, ylim) for tracer, fkp in zip(tracers, fkps)} for field, ylim in ylims.items()}

    def get_covs(windows, theories):
        return [cov.value().reshape(2, nk, 2, nk) for cov in compute_unified_spectrum2_covariance(windows, theories, return_type='list', delta=0.06)]  # WW, WS, SS

    # Same clustering: the concatenated catalog is one tracer, with two overlapping bins
    ref = compute_spectrum2_covariance(compute_fkp2_covariance_window([concatenate(*bins[field].values()) for field in fields], fields=fields, shared=[('A', 'B')], **kw),
                                       ObservableTree([theory] * 4, fields=[('A', 'A'), ('A', 'B'), ('B', 'A'), ('B', 'B')]), return_type='list', delta=0.06)
    theories = ObservableTree([theory] * 3, fields=pairs)
    windows = compute_fkp2_unified_covariance_window(bins, **kw)
    assert set(windows.get(types='WW').fields) == {('A', 'A', 'A', 'A'), ('A', 'B', 'A', 'B'), ('B', 'B', 'B', 'B')}
    assert len(windows.get(types='WW').fields) == 9 + 16 + 9 and len(windows.get(types='WS').fields) == 3 + 4 + 3 and len(windows.get(types='SS').fields) == 3
    covs = compute_unified_spectrum2_covariance(windows, theories, return_type='list', delta=0.06)
    for cov, cov_ref in zip(covs, ref):
        assert cov.observable.fields == [('A', 'A'), ('B', 'B')]
        assert_close(cov.value(), cov_ref.at.observable.get(fields=[('A', 'A'), ('B', 'B')]).value())

    # Different clustering
    theories = ObservableTree([theory, theory.clone(value=0.7 * theory.value()), theory.clone(value=0.5 * theory.value())], fields=pairs)
    covs_shared = get_covs(windows, theories)
    # Distinct samples have no shot noise in the cross-covariance; shared objects do
    covs_distinct = get_covs(compute_fkp2_unified_covariance_window(bins, shared=False, **kw), theories)
    for i in range(3):
        for ifield in range(2): assert_close(covs_shared[i][ifield, :, ifield], covs_distinct[i][ifield, :, ifield])
    assert_close(covs_shared[0][0, :, 1], covs_distinct[0][0, :, 1])
    for i in [1, 2]:
        assert np.all(covs_distinct[i][0, :, 1] == 0.)
        assert np.all(np.diag(covs_shared[i][0, :, 1]) > 0.)
    cov = sum(covs_shared).reshape(2 * nk, 2 * nk)
    assert np.allclose(cov, cov.T, rtol=1e-10, atol=0.) and np.all(np.linalg.eigvalsh(cov) > 0.)
    # The auto-covariance of each bin is that of this bin alone
    for ifield, field in enumerate(fields):
        covs = compute_unified_spectrum2_covariance(compute_fkp2_unified_covariance_window(bins[field], **kw), theories, return_type='list', delta=0.06)
        for i in range(3): assert_close(covs[i].value(), covs_shared[i][ifield, :, ifield])

    # Identical bins: the two estimators coincide
    covs = get_covs(compute_fkp2_unified_covariance_window({'A': bins['A'], 'B': bins['A']}, **kw), theories)
    for i in range(3):
        assert_close(covs[i][0, :, 1], covs[i][0, :, 0])
        assert_close(covs[i][1, :, 1], covs[i][0, :, 0])

    # Disjoint bins: no window, no covariance
    disjoint = {field: {tracer: select(fkp, ylim) for tracer, fkp in zip(tracers, fkps)} for field, ylim in zip(fields, [(-250., -80.), (80., 250.)])}
    windows = compute_fkp2_unified_covariance_window(disjoint, **(kw | dict(interlacing=0)))
    assert set(windows.get(types='WW').fields) == {('A', 'A', 'A', 'A'), ('B', 'B', 'B', 'B')}
    covs = get_covs(windows, theories)
    for i in range(3): assert np.all(covs[i][0, :, 1] == 0.)
    # Interlacing rings, so the painted windows overlap slightly
    cov = sum(get_covs(compute_fkp2_unified_covariance_window(disjoint, **kw), theories))
    assert np.abs(cov[0, :, 1]).max() < 1e-3 * np.abs(cov[0, :, 0]).max()

    # A tracer absent from a bin: zero weights, or None
    absent = {'A': bins['A'], 'B': {'a': FKPField(*[p.clone(weights=0. * p.weights) for p in [fkps[0].data, fkps[0].randoms]]), 'b': bins['B']['b']}}
    covs = get_covs(compute_fkp2_unified_covariance_window(absent, **kw), theories)
    covs_none = get_covs(compute_fkp2_unified_covariance_window({'A': bins['A'], 'B': {'a': None, 'b': bins['B']['b']}}, **kw), theories)
    for i in range(3): assert_close(covs[i], covs_none[i])
    # Then bin B is tracer b alone
    ref = compute_spectrum2_covariance(compute_fkp2_covariance_window(bins['B']['b'], **kw), theories.get(fields=('b', 'b')), return_type='list', delta=0.06)
    for i in range(3): assert_close(covs[i][1, :, 1], ref[i].value())

    # Unified fields that share objects must be given as the same parent catalogs
    import pytest

    def cut(fkp, ylim):
        toret = []
        for p in [fkp.data, fkp.randoms]:
            mask = np.asarray((p.positions[..., 1] >= ylim[0]) & (p.positions[..., 1] < ylim[1]))
            toret.append(ParticleField(p.positions[mask], p.weights[mask], attrs=mattrs))
        return FKPField(*toret)

    cuts = [[cut(fkp, ylim) for fkp in fkps] for ylim in ylims.values()]
    with pytest.raises(ValueError):
        compute_fkp2_unified_covariance_window(cuts, fields=fields, **kw)
    compute_fkp2_unified_covariance_window(cuts, fields=fields, shared=False, **kw)


def get_gaussian_window(rperp, rpar, amplitude=1., s=None, ells=tuple(range(0, 17, 2))):
    r"""
    Multipoles of the window correlation :math:`A \exp[-s_\perp^2 / (4 R_\perp^2) - s_\parallel^2 / (4 R_\parallel^2)]`
    at separations ``s`` (linear by default, with the volume of each shell), and its Fourier transform, a function of :math:`(q_\perp^2, q_\parallel)`.
    """
    from scipy.special import eval_legendre
    kw = {}
    if s is None:
        s = np.arange(0.25, 500., 0.5)
        kw.update(volume=4. * np.pi * s**2 * 0.5)
    mu, wmu = np.polynomial.legendre.leggauss(256)  # the correlation is peaked along the line of sight at large separations
    value = amplitude * np.exp(-s[:, None]**2 * ((1. - mu**2) / (4. * rperp**2) + mu**2 / (4. * rpar**2)))
    poles = Mesh2CorrelationPoles([Mesh2CorrelationPole(s=s, num_raw=(2 * ell + 1) / 2. * value @ (wmu * eval_legendre(ell, mu)), norm=np.ones_like(s), ell=ell, **kw) for ell in ells])

    def fourier(qperp2, qpar):
        return amplitude * (4. * np.pi)**1.5 * rperp**2 * rpar * np.exp(-rperp**2 * qperp2 - rpar**2 * qpar**2)

    return poles, fourier


def get_synthetic_unified_windows(fields, components, seed=42, rperp=(15., 25.), rpar=(25., 40.), **kwargs):
    """Window matrices of gaussian window correlations, as :func:`compute_fkp2_unified_covariance_window` returns them; and their Fourier transforms."""
    from jaxpower.cov_unified_tracer2 import _get_half_terms
    rng = np.random.RandomState(seed=seed)
    windows, fourier = {name: {} for name in ['WW', 'WS', 'SW', 'SS']}, {name: {} for name in ['WW', 'WS', 'SW', 'SS']}

    def add(name, label):
        windows[name][label], fourier[name][label] = get_gaussian_window(rng.uniform(*rperp), rng.uniform(*rpar), amplitude=rng.uniform(0.5, 1.5), **kwargs)

    for fieldx, fieldy in itertools.combinations_with_replacement(fields, 2):
        quad = (fieldx, fieldy) * 2
        terms = _get_half_terms(components, same=fieldx == fieldy)
        for term1 in terms:
            add('WS', (quad, term1))
            add('SW', (quad, term1))
            for term2 in terms: add('WW', (quad, term1 + term2))
        add('SS', (quad, None))
    trees = []
    for name in windows:
        labels = dict(fields=[label[0] for label in windows[name]])
        if name != 'SS': labels.update(components=[label[1] for label in windows[name]])
        trees.append(ObservableTree(list(windows[name].values()), **labels))
    attrs = dict(fields=repr(fields), components=repr(components), mixing=np.ones((len(fields),) + (len(components),) * 2), single_field=False)
    return ObservableTree(trees, types=list(windows), attrs=attrs), fourier


def test_unified_multipoles():
    r"""
    The covariance of all multipoles, against that from the angular average of its definition:
    Cov[P_l(k), P_l'(k')] = 2 (2l + 1) (2l' + 1) < L_l(mu) L_l'(mu') T(k, k') >, over the directions of k and k' (mu, mu' their cosines to the line of sight),
    T = sum_tt' P_t(k) P_t'(k') FT[Q^WW_tt'](k - k') + sum_t [P_t(k) + P_t(k')] FT[Q^WS_t](k - k') + FT[Q^SS](k - k'), and Q the window correlations;
    one power spectrum is taken at k, the other at k'. This involves none of the algebra (Legendre products, Bessel functions) of the implementation.
    In particular, l goes with k and l' with k': for l != l', the covariance is not symmetric in (k, k').
    """
    from scipy.special import eval_legendre
    from jaxpower.cov_unified_tracer2 import _get_half_terms
    k = np.array([0.04, 0.06, 0.09])
    mu, wmu = np.polynomial.legendre.leggauss(96)
    phi = (np.arange(192) + 0.5) * 2. * np.pi / 192

    def get_theory(components, edges, ells):
        pairs = list(itertools.combinations_with_replacement(components, 2))
        kcenter = np.mean(edges, axis=-1)
        poles, values = [], {}
        for ipair, pair in enumerate(pairs):
            values[pair] = values[pair[::-1]] = [(1. + 0.3 * ipair) * amplitude * (kcenter / 0.05)**(-1. + 0.2 * ill - 0.1 * ipair) for ill, amplitude in zip(range(len(ells)), [1., 0.6, 0.2])]
            poles.append(Mesh2SpectrumPoles([Mesh2SpectrumPole(k=kcenter, k_edges=edges, num_raw=value, ell=ell) for ell, value in zip(ells, values[pair])]))
        return ObservableTree(poles, fields=pairs), values

    def get_references(fields, components, fourier, pk, ells):
        # WW, WS, SS, each of shape (fields, ells, k, fields, ells, k), for the fields X <= Y
        legendre = np.array([eval_legendre(ell, mu) for ell in ells])
        toret = np.zeros((3,) + (len(fields), len(ells), len(k)) * 2)
        mu1, mu2 = mu[:, None, None], mu[None, :, None]
        for ifieldx, ifieldy in itertools.combinations_with_replacement(range(len(fields)), 2):
            quad = (fields[ifieldx], fields[ifieldy]) * 2
            terms = _get_half_terms(components, same=ifieldx == ifieldy)

            def get_pk(term, ik):
                # P_t(k, mu), with P_cc' + P_c'c for the window W_cX W_c'X
                factor = 2. if ifieldx == ifieldy and term[0] != term[1] else 1.
                return factor * sum(pole[ik] * leg for pole, leg in zip(pk[term], legendre))

            for (ik1, k1), (ik2, k2) in itertools.product(enumerate(k), repeat=2):
                qperp2 = (k1 * np.sqrt(1. - mu1**2) - k2 * np.sqrt(1. - mu2**2) * np.cos(phi))**2 + (k2 * np.sqrt(1. - mu2**2) * np.sin(phi))**2
                qpar = k1 * mu1 - k2 * mu2

                def average(*funcs):
                    # < FT[Q] > over the azimuth, for the window symmetrized over the order of its two factors
                    return sum(func(qperp2, qpar).mean(axis=-1) for func in funcs) / len(funcs)

                values = [2. * sum(get_pk(term1, ik1)[:, None] * get_pk(term2, ik2)[None, :] * average(fourier['WW'][quad, term1 + term2], fourier['WW'][quad, term2 + term1])
                                   for term1, term2 in itertools.product(terms, repeat=2)),
                          2. * sum((get_pk(term, ik1)[:, None] + get_pk(term, ik2)[None, :]) * average(fourier['WS'][quad, term], fourier['SW'][quad, term]) for term in terms),
                          2. * average(fourier['SS'][quad, None])]
                for ill1, ill2 in itertools.product(range(len(ells)), repeat=2):
                    for value, ref in zip(values, toret):
                        ref[ifieldx, ill1, ik1, ifieldy, ill2, ik2] = (2 * ells[ill1] + 1) * (2 * ells[ill2] + 1) * (wmu * legendre[ill1] / 2.).dot(value).dot(wmu * legendre[ill2] / 2.)
        return toret

    # jaxpower's Legendre products stop at ell = 8, so that window multipoles above are dropped: the multipoles (0, 2) of the covariance
    # and of the power spectrum only involve those up to 8; with 4, up to 16, of a few 1e-5 for a moderate anisotropy of the window
    for ells, kw, rtol in [((0, 2), dict(), 1e-7), ((0, 2, 4), dict(rperp=(19., 21.), rpar=(23., 27.)), 1e-4)]:
        edges = np.column_stack([k - 0.005, k + 0.005])
        for fields, components in [(['A'], ['a', 'b']), (['A', 'B'], ['a'])]:
            windows, fourier = get_synthetic_unified_windows(fields, components, **kw)
            theory, pk = get_theory(components, edges, ells)
            covs = compute_unified_spectrum2_covariance(windows, theory, return_type='list')
            refs = get_references(fields, components, fourier, pk, ells)
            for name, cov, ref in zip(['WW', 'WS', 'SS'], covs, refs):
                cov = cov.value()
                assert np.allclose(cov, cov.T, rtol=1e-12, atol=0.)
                cov = cov.reshape(ref.shape)
                for ifieldx, ifieldy in itertools.combinations_with_replacement(range(len(fields)), 2):
                    assert_close(cov[ifieldx, :, :, ifieldy], ref[ifieldx, :, :, ifieldy], rtol=rtol)
                    # The covariance of different multipoles is not symmetric in (k, k')
                    assert not np.allclose(ref[ifieldx, 0, :, ifieldy, 1, :], ref[ifieldx, 0, :, ifieldy, 1, :].T, rtol=1e-1, atol=0.)

        # fftlog integrates over the k-bins: narrow ones; and needs separations over many decades (as in desi-clustering),
        # with np.logspace(-2., 4., 4096) it is off by a factor of 3
        s = np.logspace(-2., 8., 8 * 1024)
        edges = np.column_stack([k - 0.0005, k + 0.0005])
        fields, components = ['A'], ['a', 'b']
        theory, pk = get_theory(components, edges, ells)
        covs = compute_unified_spectrum2_covariance(get_synthetic_unified_windows(fields, components, **kw)[0], theory, return_type='list')
        covs_fftlog = compute_unified_spectrum2_covariance(get_synthetic_unified_windows(fields, components, s=s, **kw)[0], theory, flags=['smooth', 'fftlog'], return_type='list')
        for cov, cov_fftlog in zip(covs, covs_fftlog):
            assert_close(cov_fftlog.value(), cov.value(), rtol=1e-3)


def test_unified_fftlog():
    # Windows in the bessel basis, interpolated, and fftlog, as desi-clustering does
    mattrs, pattrs = get_test_attrs()
    theory = get_poles(np.arange(0., mattrs.knyq.max(), 0.01))
    kw = dict(edges={'step': mattrs.cellsize.min()}, basis='bessel', los='local', resampler='tsc', interlacing=3, compensate=True)
    coords = np.logspace(-2, 8, 8 * 1024)

    def interpolate(windows):
        return windows.map(lambda window: interpolate_window_function(window, coords=coords), level=1)

    fkp = get_test_fkp(mattrs, pattrs, seed=42)
    ids = jnp.arange(fkp.randoms.size)
    ylims = {'A': (-250., 80.), 'B': (-80., 250.)}
    bins = [select(fkp, ylim) for ylim in ylims.values()]
    fields = list(ylims)
    ref = compute_spectrum2_covariance(interpolate(compute_fkp2_covariance_window(bins, fields=fields, shared=[('A', 'B')], split=[(42, ids), (43, ids)], **kw)),
                                       ObservableTree([theory] * 4, fields=[('A', 'A'), ('A', 'B'), ('B', 'A'), ('B', 'B')]), flags=['smooth', 'fftlog'], return_type='list')
    windows = interpolate(compute_fkp2_unified_covariance_window([[fkp] for fkp in bins], fields=fields, split=[(42, ids)], **kw))
    covs = compute_unified_spectrum2_covariance(windows, theory, flags=['smooth', 'fftlog'], return_type='list')
    nells, nk = len(theory.ells), len(theory.get(0).coords('k'))
    shape = (len(fields), nells, nk) * 2
    for name, cov, cov_ref in zip(['WW', 'WS', 'SS'], covs, ref):
        cov, cov_ref = cov.value().reshape(shape), cov_ref.at.observable.get(fields=[('A', 'A'), ('B', 'B')]).value().reshape(shape)
        for (ifield1, ifield2), (ill1, ill2) in itertools.product(itertools.product(range(len(fields)), repeat=2), itertools.product(range(nells), repeat=2)):
            block, block_ref = cov[ifield1, ill1, :, ifield2, ill2, :], cov_ref[ifield1, ill1, :, ifield2, ill2, :]
            if name == 'WW' and ill2 != ill1:
                # jaxpower.cov2 averages the clustering term with its transpose in (k, k'), whatever the multipoles: see test_unified_multipoles
                assert not np.allclose(block, block.T, rtol=1e-3, atol=0.)
                block = (block + block.T) / 2.
            assert_close(block, block_ref)
    cov = compute_unified_spectrum2_covariance(windows, theory, flags=['smooth', 'fftlog'])
    assert np.allclose(cov.value(), cov.value().T, rtol=1e-12, atol=0.)
    assert cov.at.observable.select(k=slice(0, None, 2)).value().shape == (cov.shape[0] // 2,) * 2


class UnifiedMocks(object):
    r"""
    Mocks of a unified tracer (arXiv:2608.27830), to validate its covariance: three tracers of different biases, densities
    and footprints in a box of side :attr:`L`, weighted by :math:`b \, w_\mathrm{FKP}(z)`, and two overlapping bins A, B
    along the (global) line of sight.

    The field of each bin is :math:`\sum_i W_i (b_i \delta + f \mu^2 \delta)`, with :math:`\delta` Gaussian, plus the shot noise
    of unclustered points: the two-point function is that of the model, and the four-point function is Gaussian, up to the
    non-Gaussian part of the shot noise, of the order of the number of modes over the number of objects.
    """
    L, f, boost, ialpha = 1000., 0.8, 0.1, 10
    tracers = {'LRG': dict(bias=2.0, nbar=1.5e-3), 'ELG': dict(bias=1.2, nbar=3e-3), 'QSO': dict(bias=2.1, nbar=2e-4)}
    bins = {'A': (0., 0.6), 'B': (0.4, 1.)}
    ells = (0, 2, 4)
    kw_paint = dict(resampler='tsc', interlacing=2, compensate=True)
    los = 'z'
    kedges = np.arange(0., 0.205, 0.01)

    def __init__(self):
        self.mattrs = MeshAttrs(boxsize=2000., boxcenter=[0., 0., 0.], meshsize=160)
        self.pk = get_pk(boost=self.boost)
        self.pk0 = float(self.pk(0.14))

    def radial_density(self, tracer, u):
        # Density along the line of sight, u in [0, 1], in units of nbar
        if tracer == 'LRG': return (1. - 0.8 * u) * (u < 0.75)
        if tracer == 'ELG': return 0.3 + 0.7 * u
        return jnp.ones_like(u)

    def density(self, tracer, x, u):
        toret = self.radial_density(tracer, u)
        if tracer == 'ELG': toret = toret * (x > -300.)  # smaller footprint
        return toret

    def weight(self, tracer, u):
        # arXiv:2608.27830: w = b * w_FKP, w_FKP = 1 / (1 + nbar_eff(z) P_0(z)) (eq. 1, 2, 5, 6, 7)
        nbars = {tracer: self.tracers[tracer]['nbar'] * self.radial_density(tracer, u) for tracer in self.tracers}
        num = sum(self.tracers[tracer]['bias'] * nbars[tracer] for tracer in self.tracers)
        den = sum(self.tracers[tracer]['bias']**2 * nbars[tracer] for tracer in self.tracers)
        nbar_eff, bias_eff = num**2 / den, den / num
        p0 = (bias_eff**2 + 2. / 3. * self.f * bias_eff + 1. / 5. * self.f**2) * self.pk0
        return self.tracers[tracer]['bias'] / (1. + nbar_eff * p0)

    def catalog(self, tracer, key, factor=1):
        """Unclustered positions, weights, and line-of-sight coordinate u."""
        size = int(factor * self.tracers[tracer]['nbar'] * self.L**3)
        key1, key2 = random.split(key)
        positions = self.L * (random.uniform(key1, (size, 3)) - 0.5)
        x, u = positions[..., 0], positions[..., 2] / self.L + 0.5
        accept = random.uniform(key2, (size,)) < self.density(tracer, x, u)
        return positions, accept * self.weight(tracer, u), u

    def in_bin(self, u, name):
        return (u >= self.bins[name][0]) & (u < self.bins[name][1])

    def get_randoms(self):
        return {tracer: self.catalog(tracer, random.key(10000000 + itracer), factor=self.ialpha) for itracer, tracer in enumerate(self.tracers)}

    def get_fkps(self, seed=20000000):
        """FKP fields ``{bin: {tracer: fkp}}`` for the covariance: parent catalogs, with zero weights outside of each bin."""
        randoms = self.get_randoms()
        toret = {name: {} for name in self.bins}
        for itracer, tracer in enumerate(self.tracers):
            data = self.catalog(tracer, random.key(seed + itracer))
            for name in self.bins:
                toret[name][tracer] = FKPField(*[ParticleField(positions, weights * self.in_bin(u, name), attrs=self.mattrs) for positions, weights, u in [data, randoms[tracer]]])
        return toret

    def get_window(self, tracer, nchunks=50):
        """
        Mean weighted density of the tracer in each bin (painted, per cell, in units of the data), from ``nchunks * ialpha`` times
        more points than the data. A noisy window modulating the clustering adds white power: 2% at k = 0.17 with ``ialpha = 10``.
        """
        meshes = {name: 0. for name in self.bins}
        for ichunk in range(nchunks):
            positions, weights, u = self.catalog(tracer, random.key(30000000 + 1000 * list(self.tracers).index(tracer) + ichunk), factor=self.ialpha)
            for name in self.bins:
                meshes[name] += ParticleField(positions, weights * self.in_bin(u, name), attrs=self.mattrs).paint(**self.kw_paint, out='real')
        return {name: mesh / (nchunks * self.ialpha) for name, mesh in meshes.items()}

    def get_spectrum(self):
        """
        Same as ``compute_mesh2_spectrum(mesh, bin=kbin, los=los)`` (auto power, global line of sight), returning the mean
        of :math:`|F(k)|^2` (times legendre) in each bin, of shape (ells, k). Its bincount (a scatter-add) takes seconds on GPU,
        sums over masks take milliseconds.
        """
        from jaxpower.utils import get_legendre
        mattrs = self.mattrs
        kbin = BinMesh2SpectrumPoles(mattrs, edges=self.kedges, ells=self.ells)
        shape = tuple(int(n) for n in mattrs.meshsize)
        assert kbin.wmodes is None and len(kbin.ibin) == 1
        ibin = kbin.ibin[0].reshape(shape)
        kvec = mattrs.kcoords(sparse=True)
        mu = kvec['xyz'.index(self.los)] / jnp.sqrt(sum(kk**2 for kk in kvec)).at[(0,) * 3].set(1.)
        legendre = jnp.stack([(2 * ell + 1) * get_legendre(ell)(mu) * jnp.ones(shape) for ell in self.ells])
        legendre = legendre.at[1:, 0, 0, 0].set(0.)  # remove_zero for ell > 0
        nbins = len(kbin.xavg)

        def spectrum(mesh):
            mesh = mesh.r2c()
            power = mesh.real**2 + mesh.imag**2
            return jax.lax.map(lambda ib: jnp.sum(jnp.where(ibin == ib + 1, power * legendre, 0.), axis=(1, 2, 3)), jnp.arange(nbins)).T / kbin.nmodes

        return kbin, spectrum

    def run(self, imocks, mode='dense'):
        """
        Return the power spectrum (mean of :math:`|F(k)|^2`, to be divided by the normalization) and shot noise of the two bins.
        ``mode = 'dense'``: the mean density subtracted from the data has no noise (randoms infinitely dense).
        ``mode = 'fixed'``: it is that of one catalog of randoms, :attr:`ialpha` times denser than the data, the same for all mocks.
        """
        assert mode in ['dense', 'fixed']
        mattrs, tracers, bins = self.mattrs, self.tracers, self.bins
        ktab = np.logspace(-4, 1, 2048)
        logk, logpk = jnp.log(ktab), jnp.log(self.pk(ktab))

        def power(kvec):
            knorm = jnp.sqrt(sum(kk**2 for kk in kvec))
            return jnp.where(knorm > 0., jnp.exp(jnp.interp(jnp.log(jnp.maximum(knorm, 1e-6)), logk, logpk)), 0.)

        kvec = mattrs.kcoords(sparse=True)
        knorm2 = sum(kk**2 for kk in kvec)
        mu2 = kvec['xyz'.index(self.los)]**2 / jnp.where(knorm2 > 0., knorm2, 1.)
        kbin, spectrum = self.get_spectrum()
        # Windows that modulate the clustering
        wmesh, wsum = {}, {}
        for tracer in tracers:
            for name, mesh in self.get_window(tracer).items():
                wmesh[tracer, name], wsum[tracer, name] = mesh, mesh.sum()
        # Fixed randoms
        rmesh, rsum, rsum2 = {}, {}, {}
        if mode == 'fixed':
            for tracer, (positions, weights, u) in self.get_randoms().items():
                for name in bins:
                    w = weights * self.in_bin(u, name)
                    rmesh[tracer, name] = ParticleField(positions, w, attrs=mattrs).paint(**self.kw_paint, out='real')
                    rsum[tracer, name], rsum2[tracer, name] = w.sum(), (w**2).sum()

        @jax.jit
        def mock(key):
            keys = random.split(key, 1 + len(tracers))
            delta = generate_gaussian_mesh(mattrs, power=power, seed=keys[0])
            eta = (delta.r2c() * mu2).c2r()
            meshes, shotnoise = {name: 0. for name in bins}, {name: 0. for name in bins}
            for itracer, tracer in enumerate(tracers):
                deltag = tracers[tracer]['bias'] * delta + self.f * eta
                positions, weights, u = self.catalog(tracer, keys[1 + itracer])
                for name in bins:
                    w = weights * self.in_bin(u, name)
                    if mode == 'fixed':
                        alpha = w.sum() / rsum[tracer, name]
                        mean = alpha * rmesh[tracer, name]
                        shotnoise[name] += (w**2).sum() + alpha**2 * rsum2[tracer, name]
                    else:
                        mean = w.sum() / wsum[tracer, name] * wmesh[tracer, name]
                        shotnoise[name] += (w**2).sum()
                    # clustering + shot noise
                    meshes[name] += wmesh[tracer, name] * deltag + ParticleField(positions, w, attrs=mattrs).paint(**self.kw_paint, out='real') - mean
            return jnp.stack([spectrum(meshes[name]) for name in bins]), jnp.stack([shotnoise[name] for name in bins])

        values, shotnoises = [], []
        for imock in imocks:
            value, shotnoise = mock(random.key(imock))
            values.append(np.asarray(value))
            shotnoises.append(np.asarray(shotnoise))
        return dict(raw=np.array(values), shotnoise=np.array(shotnoises), k=np.asarray(kbin.xavg), imocks=np.array(imocks))

    def get_theory(self, edges=None):
        """Power spectrum multipoles of all pairs of tracers, and of the components (b, f): P_ij = (b_i + f mu^2) (b_j + f mu^2) P_m."""
        if edges is None: edges = self.kedges
        tracers, f = list(self.tracers), self.f
        pairs = [(tracer1, tracer2) for itracer1, tracer1 in enumerate(tracers) for tracer2 in tracers[itracer1:]]
        theory = ObservableTree([get_poles(edges, get_kaiser(self.tracers[tracer1]['bias'], self.tracers[tracer2]['bias'], f=f), pk=self.pk) for tracer1, tracer2 in pairs], fields=pairs)
        components = {'b': [self.tracers[tracer]['bias'] for tracer in tracers], 'f': [1.] * len(tracers)}
        kaiser = ObservableTree([get_poles(edges, coeffs, pk=self.pk) for coeffs in [[1., 0., 0.], [f / 3., 2. * f / 3., 0.], [f**2 / 5., 4. * f**2 / 7., 8. * f**2 / 35.]]],
                                fields=[('b', 'b'), ('b', 'f'), ('f', 'f')])
        return theory, components, kaiser


def unified_mock_fn(mode='dense'):
    return dirname / 'unified' / f'mocks_{mode}.npz'


def save_unified_mocks(imocks=None, mode='dense'):
    # About 0.1 s per mock on a GPU
    if imocks is None: imocks = list(range(2000))
    fn = unified_mock_fn(mode)
    fn.parent.mkdir(parents=True, exist_ok=True)
    np.savez(fn, **UnifiedMocks().run(imocks, mode=mode))


def test_unified_mock_spectrum():
    # The power spectrum estimator of the mocks is that of compute_mesh2_spectrum
    setup = UnifiedMocks()
    mattrs = setup.mattrs
    mesh = generate_gaussian_mesh(mattrs, power=lambda kvec: 1e4 + 0. * kvec[0], seed=random.key(5))
    mesh = mesh * (1. + 0.5 * jnp.cos(mattrs.xcoords(sparse=True)[2] / 200.))
    kbin, spectrum = setup.get_spectrum()
    ref = np.array([pole.value() for pole in compute_mesh2_spectrum(mesh, bin=kbin, los=setup.los)]) * float(mattrs.meshsize.prod(dtype=float) / mattrs.cellsize.prod())
    assert_close(jax.jit(spectrum)(mesh), ref)


def test_unified_covariance_mocks(mode='dense', klim=(0.04, 0.2), plot=False):
    # Covariance of the two overlapping bins of the unified tracer, compared to that of the mocks of save_unified_mocks()
    # klim: below, the power spectrum of the mocks departs from the theory given to the covariance, which has no window convolution
    fn = unified_mock_fn(mode)
    if not fn.exists():
        import pytest
        pytest.skip(f'{fn} not found: run save_unified_mocks(mode="{mode}")')
    setup = UnifiedMocks()
    mocks = np.load(fn)
    k, nmocks = mocks['k'], len(mocks['raw'])
    fields, tracers, ells = list(setup.bins), list(setup.tracers), list(setup.ells)
    kw = dict(edges={'step': float(setup.mattrs.cellsize.min()), 'max': 1750.}, basis='bessel', los=setup.los, split=42, shotnoise_randoms=mode == 'fixed', **setup.kw_paint)
    coords = np.logspace(-2, 8, 8 * 1024)

    def interpolate(windows):
        return windows.map(lambda window: interpolate_window_function(window, coords=coords), level=1)

    fkps = setup.get_fkps()
    theory, components, kaiser = setup.get_theory()
    windows = compute_fkp2_unified_covariance_window(fkps, **kw)
    cov_terms = compute_unified_spectrum2_covariance(interpolate(windows), theory, flags=['smooth', 'fftlog'], return_type='list')
    assert cov_terms[0].observable.fields == [(field, field) for field in fields]
    cov_terms = [cov.value() for cov in cov_terms]  # WW, WS, SS
    cov = sum(cov_terms)
    # Linear bias and redshift-space distortions: two components do the same as the three tracers
    cov_components = compute_unified_spectrum2_covariance(interpolate(compute_fkp2_unified_covariance_window(fkps, components=components, **kw)), kaiser, flags=['smooth', 'fftlog'])
    assert_close(cov_components.value(), cov, rtol=1e-3)

    # The unified catalog as one tracer, with the theory power spectrum of each bin (their mean for the cross)
    def concatenate(fkps):
        return FKPField(ParticleField.concatenate([fkp.data for fkp in fkps]), ParticleField.concatenate([fkp.randoms for fkp in fkps]))

    kw_single = {name: value for name, value in kw.items() if name not in ['split', 'shotnoise_randoms']}
    windows_single = compute_fkp2_covariance_window([concatenate(list(fkps[field].values())) for field in fields], fields=fields, shared=[tuple(fields)], split=[42, 43], **kw_single)
    unified = compute_unified_spectrum2_theory(windows, theory)
    cross = unified.get(fields=(fields[0],) * 2)
    cross = cross.clone(value=(cross.value() + unified.get(fields=(fields[1],) * 2).value()) / 2.)
    theory_single = ObservableTree([unified.get(fields=(fields[0],) * 2), cross, cross, unified.get(fields=(fields[1],) * 2)],
                                   fields=[(fields[0], fields[0]), (fields[0], fields[1]), (fields[1], fields[0]), (fields[1], fields[1])])
    covs = compute_spectrum2_covariance(interpolate(windows_single), theory_single, flags=['smooth', 'fftlog'], return_type='list')
    factor = 1. + (mode == 'fixed') / setup.ialpha  # shot noise of the randoms: same alpha for all tracers
    cov_single = sum(factor**i * cov_single.at.observable.get(fields=[(field, field) for field in fields]).value() for i, cov_single in enumerate(covs))

    # Mocks
    norm = windows.attrs['norm']
    spectrum = mocks['raw'] / norm[:, None, None]  # (mocks, fields, ells, k)
    cov_mocks = np.cov(spectrum.reshape(nmocks, -1), rowvar=False)
    mean = spectrum.mean(axis=0)
    mean[:, 0] -= (mocks['shotnoise'].mean(axis=0) / norm)[:, None]
    mask = (k >= klim[0]) & (k < klim[1])
    # The power spectrum of each bin: no window convolution in the theory
    unified = unified.value().reshape(len(fields), len(ells), len(k))
    assert np.allclose(mean[:, 0, mask], unified[:, 0, mask], rtol=0.04)

    def diag(cov, field1, ell1, field2, ell2):
        index1, index2 = [(fields.index(field) * len(ells) + ells.index(ell)) * len(k) + np.flatnonzero(mask) for field, ell in [(field1, ell1), (field2, ell2)]]
        return cov[index1, index2]

    def ratio(cov, *block):
        # Mean over k of model / mocks, and its error: Var[S_ij] = (C_ij^2 + C_ii C_jj) / (N - 1)
        ref = diag(cov_mocks, *block)
        var = (ref**2 + diag(cov_mocks, *block[:2], *block[:2]) * diag(cov_mocks, *block[2:], *block[2:])) / (nmocks - 1)
        return np.mean(diag(cov, *block) / ref), np.sqrt(np.sum(var / ref**2)) / len(ref)

    def corrcoef(cov, ell):
        return np.mean(diag(cov, 'A', ell, 'B', ell) / np.sqrt(diag(cov, 'A', ell, 'A', ell) * diag(cov, 'B', ell, 'B', ell)))

    for block in [('A', 0, 'A', 0), ('A', 2, 'A', 2), ('B', 0, 'B', 0), ('B', 2, 'B', 2), ('A', 0, 'B', 0), ('A', 2, 'B', 2)]:
        (value, sigma), (value_single, _) = ratio(cov, *block), ratio(cov_single, *block)
        print(f'{block}: unified / mocks = {value:.3f}, single tracer / mocks = {value_single:.3f} +- {sigma:.3f}')
        assert abs(value - 1.) < 0.02 + 4. * sigma, (block, value, sigma)
    for ell in [0, 2]:
        ref, sigma = corrcoef(cov_mocks, ell), (1. - corrcoef(cov_mocks, ell)**2) / np.sqrt((nmocks - 1) * mask.sum())
        print(f'correlation of P^A and P^B, ell = {ell}: mocks {ref:.4f} +- {sigma:.4f}, unified {corrcoef(cov, ell):.4f}, single tracer {corrcoef(cov_single, ell):.4f}')
        assert abs(corrcoef(cov, ell) - ref) < 0.004 + 4. * sigma

    # Different multipoles at different k: D = (Cov[P_l(k_i), P_l'(k_j)] - Cov[P_l(k_j), P_l'(k_i)]) / 2, which vanishes if l = l'.
    # jaxpower.cov2 averages the clustering term of the two (see test_unified_multipoles): compare to that too
    shape = (len(fields), len(ells), len(k)) * 2
    cov_symmetrized = cov_terms[0].reshape(shape).copy()
    for (ifield1, ifield2), (ill1, ill2) in itertools.product(itertools.product(range(len(fields)), repeat=2), itertools.product(range(len(ells)), repeat=2)):
        cov_symmetrized[ifield1, ill1, :, ifield2, ill2, :] = (cov_symmetrized[ifield1, ill1, :, ifield2, ill2, :] + cov_symmetrized[ifield1, ill1, :, ifield2, ill2, :].T) / 2.
    cov_symmetrized = cov_symmetrized + (cov_terms[1] + cov_terms[2]).reshape(shape)
    chi2, ndof, index = {'unified': 0., 'symmetrized': 0.}, 0, np.flatnonzero(mask)
    for (ifield1, ifield2), (ill1, ill2), lag in itertools.product([(0, 0), (1, 1), (0, 1)], itertools.combinations(range(len(ells)), 2), [1, 2]):
        i, j = index[:-lag], index[lag:]
        a, b, c, d = (ifield1, ill1, i), (ifield2, ill2, j), (ifield1, ill1, j), (ifield2, ill2, i)  # D = (S_ab - S_cd) / 2

        def get(matrix, x, y):
            return matrix.reshape(shape)[x[0], x[1], x[2], y[0], y[1], y[2]]

        # Cov[S_ab, S_cd] = (C_ac C_bd + C_ad C_bc) / (N - 1) for the covariance S of N mocks
        var = (get(cov, a, b)**2 + get(cov, a, a) * get(cov, b, b) + get(cov, c, d)**2 + get(cov, c, c) * get(cov, d, d)
               - 2. * (get(cov, a, c) * get(cov, b, d) + get(cov, a, d) * get(cov, b, c))) / (4. * (nmocks - 1))
        for name, model in [('unified', cov), ('symmetrized', cov_symmetrized)]:
            chi2[name] += np.sum(((get(cov_mocks, a, b) - get(cov_mocks, c, d)) / 2. - (get(model, a, b) - get(model, c, d)) / 2.)**2 / var)
        ndof += len(i)
    print(f'different multipoles at different k, {ndof} elements: chi2 = {chi2["unified"]:.1f}; {chi2["symmetrized"]:.1f} with the clustering term symmetrized in (k, k\')')
    assert chi2['unified'] < ndof + 4. * np.sqrt(2. * ndof)

    if plot:
        from matplotlib import pyplot as plt
        blocks = [('A', 0, 'A', 0), ('B', 0, 'B', 0), ('A', 0, 'B', 0), ('A', 2, 'A', 2), ('B', 2, 'B', 2), ('A', 2, 'B', 2)]
        fig, lax = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
        for ax, block in zip(lax.flat, blocks):
            ref = diag(cov_mocks, *block)
            err = np.sqrt((ref**2 + diag(cov_mocks, *block[:2], *block[:2]) * diag(cov_mocks, *block[2:], *block[2:])) / (nmocks - 1)) / np.abs(ref)
            ax.fill_between(k[mask], 1. - err, 1. + err, color='k', alpha=0.15, label='mocks')
            ax.plot(k[mask], diag(cov, *block) / ref, color='C0', label='unified tracer')
            ax.plot(k[mask], diag(cov_single, *block) / ref, color='C1', linestyle='--', label='single tracer')
            ax.set_title('Cov[$P^{{{}}}_{}$, $P^{{{}}}_{}$]'.format(*block))
            ax.grid(True)
        for ax in lax[-1]: ax.set_xlabel(r'$k$ [$h/\mathrm{Mpc}$]')
        for ax in lax[:, 0]: ax.set_ylabel('model / mocks')
        lax[0, 0].set_ylim(0.85, 1.15)
        lax[0, 0].legend()
        plt.savefig(dirname / 'unified' / f'covariance_{mode}.png')
        plt.close(fig)


if __name__ == '__main__':

    from jax import config
    #config.update('jax_enable_x64', True)

    test_unified_single_tracer()
    test_unified_tracers()
    test_unified_components()
    test_unified_overlapping_bins()
    test_unified_multipoles()
    test_unified_fftlog()
    test_unified_mock_spectrum()
    #save_unified_mocks(mode='dense')
    #save_unified_mocks(mode='fixed')
    #test_unified_covariance_mocks(mode='dense', plot=True)
    #test_unified_covariance_mocks(mode='fixed', plot=True)
