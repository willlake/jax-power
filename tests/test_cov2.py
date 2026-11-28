from pathlib import Path

import numpy as np
import jax
from jax import jit, random
from jax import numpy as jnp
from matplotlib import pyplot as plt

from jaxpower import (MeshAttrs, compute_mesh2_covariance_window, compute_fkp2_covariance_window, compute_spectrum2_covariance,
                      generate_anisotropic_gaussian_mesh, generate_uniform_particles, BinMesh2SpectrumPoles, BinMesh2CorrelationPoles, Mesh2SpectrumPole, Mesh2SpectrumPoles,
                      read, compute_mesh2_spectrum, compute_mesh2_correlation, interpolate_window_function, Mesh2CorrelationPole, Mesh2CorrelationPoles)
from jaxpower.cov2 import matrix_spline_interp, matrix_rebin
from jaxpower.types import ObservableTree, read


dirname = Path('_tests')


def export_sympy():
    import itertools
    from jaxpower.utils import export_legendre_product, compute_sympy_bessel_tophat_integral, compute_sympy_bessel, compute_sympy_legendre

    #print(export_sympy_legendre_product(ellmax=8, n=3))
    for ell in range(6): print('_registered_bessel_tophat_integral[{:d}] = lambda x: {}'.format(ell, compute_sympy_bessel_tophat_integral(ell)))
    #for ell in range(11): print('_registered_bessel[{:d}] = lambda x: {}'.format(ell, compute_sympy_bessel(ell)))
    #for ell in range(11): print('_registered_legendre[{:d}] = lambda x: {}'.format(ell, compute_sympy_legendre(ell)))


def get_theory(kmax=0.3, dk=0.005, smax=200., ds=1., return_correlation=False):
    from cosmoprimo.fiducial import DESI

    cosmo = DESI(engine='eisenstein_hu')
    pk1d = cosmo.get_fourier().pk_interpolator().to_1d(z=0.)
    ellsin = (0, 2, 4)
    edgesin = np.arange(0., kmax, dk)
    edgesin = np.column_stack([edgesin[:-1], edgesin[1:]])
    kin = np.mean(edgesin, axis=-1)
    f, b = 0.8, 2.
    #f = 0.
    beta = f / b
    #pk = jnp.full(kin.shape, pk(0.1))
    shotnoise = (1e-4)**(-1)
    boost = 5

    def get_pk(k):
        return np.array([(1. + 2. / 3. * beta + 1. / 5. * beta ** 2) * boost * pk1d(k) + shotnoise,
                          0.99 * (4. / 3. * beta + 4. / 7. * beta ** 2) * boost * pk1d(k),
                          8. / 35 * beta ** 2 * boost * pk1d(k)])

    def get_xi(s):
        return np.array([(1. + 2. / 3. * beta + 1. / 5. * beta ** 2) * boost * pk1d.to_xi(fftlog_kwargs={'ell': 0})(s),
                        0.99 * (4. / 3. * beta + 4. / 7. * beta ** 2) * boost * pk1d.to_xi(fftlog_kwargs={'ell': 2})(s),
                        8. / 35 * beta ** 2 * boost * pk1d.to_xi(fftlog_kwargs={'ell': 4})(s)])

    spectrum = []
    for ell, value in zip(ellsin, get_pk(kin)):
        spectrum.append(Mesh2SpectrumPole(k=kin, k_edges=edgesin, num_raw=value, num_shotnoise=shotnoise * np.ones_like(kin) * (ell == 0), ell=ell))
    spectrum = Mesh2SpectrumPoles(spectrum)

    if not return_correlation:
        return spectrum


    edgesin = np.arange(0., smax, ds)
    edgesin = np.column_stack([edgesin[:-1], edgesin[1:]])
    sin = np.mean(edgesin, axis=-1)
    correlation = []
    for ell, value in zip(ellsin, get_xi(sin)):
        correlation.append(Mesh2CorrelationPole(s=sin, s_edges=edgesin, num_raw=value, ell=ell))
    correlation = Mesh2CorrelationPoles(correlation)

    return spectrum, correlation



def mock_fn(basename='box', imock=None):
    fn = dirname / basename / 'poles_{:d}.h5'
    fn = str(fn)
    if imock is None:
        imock = list(range(100))
    if isinstance(imock, list):
        return [fn.format(i) for i in imock]
    return fn.format(imock)


def save_box_mocks():
    mattrs = MeshAttrs(boxsize=500., boxcenter=[0., 0., 1200], meshsize=128)
    theory = get_theory(kmax=mattrs.knyq.max())
    bin = BinMesh2SpectrumPoles(mattrs, edges=theory.get(ells=0).edges('k'), ells=(0, 2, 4))
    los = 'z'

    @jit
    def mock(seed):
        mesh = generate_anisotropic_gaussian_mesh(mattrs, poles=theory, los=los, seed=seed)
        return compute_mesh2_spectrum(mesh, bin=bin, los=los)

    for i, fn in enumerate(mock_fn(basename='box')):
        print(i, end=" ", flush=True)
        poles = mock(random.key(i))
        poles.write(fn)
    print()


def test_box2_covariance(plot=False):

    mattrs = MeshAttrs(boxsize=500., boxcenter=[0., 0., 1200], meshsize=128)
    theory = get_theory(kmax=mattrs.knyq.max())
    bin = BinMesh2SpectrumPoles(mattrs, edges=theory.get(0).edges('k'))
    theory = theory.clone(nmodes=[bin.nmodes] * len(theory.ells))

    cov_mocks = Mesh2SpectrumPoles.cov(list(map(read, mock_fn(basename='box'))))

    if plot:
        observable = cov_mocks.observable
        fig = observable.plot()
        theory.plot(fig=fig, show=True)

    observable = cov_mocks.observable
    cov_smooth = compute_spectrum2_covariance(mattrs, theory, flags=('smooth',))
    cov_mesh = compute_spectrum2_covariance(mattrs, theory, flags=tuple())

    cov_mocks, cov_smooth, cov_mesh = [cov.at.observable.select(k=slice(0, None, 2)) for cov in (cov_mocks, cov_smooth, cov_mesh)]

    if plot:
        #cov_mesh.plot(corrcoef=True, show=True)
        ytransform = lambda x, y: x**4 * y
        kw = dict(ytransform=ytransform)
        fig = cov_smooth.plot_diag(**kw, color='C0')
        cov_mesh.plot_diag(**kw, color='C1', fig=fig)
        cov_mocks.plot_diag(**kw, color='C2', fig=fig, show=True)


def survey_selection(size=int(1e7), seed=random.key(42), scale=0.25, paint=True):
    from jaxpower import ParticleField
    mattrs = MeshAttrs(boxsize=2000., boxcenter=[0., 0., 2200], meshsize=128)
    if False:
        xvec = mattrs.xcoords(kind='position', sparse=False)
        limits = mattrs.boxcenter - mattrs.boxsize / 4., mattrs.boxcenter + mattrs.boxsize / 4.
        mask = True
        for i, xx in enumerate(xvec): mask &= (xx >= limits[0][i]) & (xx < limits[1][i])
        return mattrs.create(kind='real', fill=0.).clone(value=1. * mask)
    # Generate Gaussian-distributed positions
    positions = scale * random.normal(seed, shape=(size, mattrs.ndim))
    #positions = scale * (2 * random.uniform(seed, shape=(size, mattrs.ndim)) - 1.)
    bscale = scale  # cut at 1 sigmas
    mask = jnp.all((positions > -bscale) & (positions < bscale), axis=-1)
    positions = positions * mattrs.boxsize + mattrs.boxcenter
    toret = ParticleField(positions, weights=1. * mask, attrs=mattrs)
    if paint: toret = toret.paint(resampler='cic', interlacing=0, compensate=False)
    return toret


def save_cutsky_mocks():
    from jaxpower import compute_normalization

    selection = survey_selection()
    mattrs = selection.attrs
    theory = get_theory(kmax=np.sqrt(3) * mattrs.knyq.max(), dk=0.001)
    kbin = BinMesh2SpectrumPoles(mattrs, edges=theory.select(k=slice(0, None, 5)).select(k=(0., mattrs.knyq.max())).get(ells=0).edges('k'), ells=(0, 2, 4))
    sbin = BinMesh2CorrelationPoles(mattrs, edges={'step': 5.}, ells=(0, 2, 4))
    los = 'local'

    norm = [compute_normalization(selection, selection)] * len(kbin.ells)

    @jit
    def mock(seed):
        mesh = generate_anisotropic_gaussian_mesh(mattrs, poles=theory, los=los, seed=seed) * selection
        spectrum = compute_mesh2_spectrum(mesh, bin=kbin, los=los).clone(norm=norm)
        correlation = compute_mesh2_correlation(mesh, bin=sbin, los=los).clone(norm=norm)
        return spectrum, correlation

    for imock in range(100):
        spectrum_fn, correlation_fn = [mock_fn(basename=basename, imock=imock) for basename in ['cutsky_spectrum', 'cutsky_correlation']]
        spectrum, correlation = mock(random.key(imock))
        spectrum.write(spectrum_fn)
        correlation.write(correlation_fn)
    print()


def test_cutsky2_spectrum_covariance(plot=False):

    selection = survey_selection(paint=False)
    selection = selection.clone(attrs=selection.attrs.clone(boxsize=3000.)).paint(resampler='cic', interlacing=0, compensate=False)
    mattrs = selection.attrs
    theory = get_theory(kmax=mattrs.knyq.max(), dk=0.001)

    if False:
        cov_mocks = Mesh2SpectrumPoles.cov(list(map(read, mock_fn(basename='cutsky'))))
        #cov_mocks = cov_mocks.select(xlim=klim)
        fig = cov_mocks.observable.plot()
        theory.plot(fig=fig, show=True)
        cov_mocks.plot(corrcoef=True, show=True)
        exit()

    delta = 0.08

    from jaxpower.utils import plotter

    @plotter
    def plot(self, fig=None):
        from matplotlib import pyplot as plt
        if fig is None:
            fig, ax = plt.subplots()
        else:
            ax = fig.axes[0]
        for ill, ell in enumerate(self.ells):
            pole = self.get(ell)
            ax.plot(pole.coords('s'), pole.value())
        ax.legend()
        ax.grid(True)
        #ax.set_xscale('log')
        return fig

    kw_window = dict(edges=None, basis=None, los='local')
    windows = compute_mesh2_covariance_window(selection, **kw_window)

    def smooth_window(windows, xmin):
        num = []
        for window in windows:
            for ell in window.ells:
                _num = window.get(ells=ell).value()
                if ell != 0:
                    _num = jnp.where(window.get(ells=ell).coords('s') >= xmin, _num, 0.)
                num.append(_num)
        return windows.clone(value=np.concatenate(num))

    windows = smooth_window(windows, 4 * mattrs.cellsize.min())
    if False: #plot:
        plot(windows.get(fields=(0, 0, 0, 0)), show=True)

    klim = (0., mattrs.knyq.max())
    cov = compute_spectrum2_covariance(windows, theory, delta=delta).at.observable.select(k=slice(0, None, 5)).at.observable.select(k=klim)

    kw_window = dict(edges={'step': mattrs.cellsize.min()}, basis='bessel', los='local')
    #windows = compute_mesh2_covariance_window(selection, **kw_window)
    coords = jnp.logspace(-2., 4., 1024)
    windows = interpolate_window_function(windows, coords)
    cov_fftlog = compute_spectrum2_covariance(windows, theory, delta=delta, flags=['smooth', 'fftlog']).at.observable.select(k=slice(0, None, 5)).at.observable.select(k=klim)
    cov_mocks = Mesh2SpectrumPoles.cov(list(map(read, mock_fn(basename='cutsky_spectrum')))).at.observable.select(k=klim)
    #pattrs = mattrs.clone(boxsize=2. * 0.25 * mattrs.boxsize)
    #cov_smooth = compute_spectrum2_covariance(pattrs, theory, delta=delta).at.observable.select(k=slice(0, None, 5))at.observable.select(k=klim)

    #cov, cov_smooth, cov_mocks = (cov.at.observable.get(ells=0) for cov in [cov, cov_smooth, cov_mocks])

    if plot:
        ytransform = lambda x, y: x**4 * y
        #ytransform = lambda x, y: x**2 * y
        kw = dict(ytransform=ytransform, offset=np.arange(3))
        #cov.plot(corrcoef=True, show=True)
        cov_fftlog.plot(corrcoef=True, show=True)
        #cov_mocks.plot(corrcoef=True, show=True)
        #fig = None
        fig = cov.plot_diag(**kw, color='C0')
        fig = cov_fftlog.plot_diag(**kw, color='C1', fig=fig)
        #fig = cov_smooth.plot_diag(**kw, color='C2', fig=fig)
        fig = cov_mocks.plot_diag(**kw, color='C3', fig=fig)
        fig.axes[0].get_legend().remove()
        plt.show()



def test_cutsky2_correlation_covariance(plot=False):
    import scipy as sp

    selection = survey_selection(paint=False)
    selection = selection.clone(attrs=selection.attrs.clone(boxsize=3000.)).paint(resampler='cic', interlacing=0, compensate=False)
    mattrs = selection.attrs
    theory, correlation = get_theory(kmax=mattrs.knyq.max(), dk=0.002, return_correlation=True)

    #kw_window = dict(edges={'step': mattrs.cellsize.min()}, basis='bessel', los='local')
    kw_window = dict()
    window_fn = dirname / 'window.h5'
    spectrum_covariance_fn = dirname / 'spectrum_covariance.h5'

    if window_fn.exists():
        windows = read(window_fn)
    else:
        windows = compute_mesh2_covariance_window(selection, **kw_window)
        windows.write(window_fn)

    if spectrum_covariance_fn.exists():
        spectrum_covariance = read(spectrum_covariance_fn)
    else:
        #coords = jnp.logspace(-2., 4., 1024)
        #windows = interpolate_window_function(windows, coords)
        spectrum_covariance = compute_spectrum2_covariance(windows, theory) #, flags=['smooth', 'fftlog'])
        spectrum_covariance.write(spectrum_covariance_fn)

    spectrum_covariance = spectrum_covariance.at.observable.select(k=(0., mattrs.knyq.max() * 0.8))

    from jaxpower.cov2 import project_to_spectrum, project_to_correlation
    k = spectrum_covariance.observable.get(ells=0).coords('k')

    kedges = np.linspace(k[0], k[-1], 300)
    kedges = np.column_stack([kedges[:-1], kedges[1:]])
    #kedges = spectrum_covariance.observable.get(ells=0).edges('k')
    observable = spectrum_covariance.observable
    matrix = project_to_spectrum(kedges, observable)
    observable_fine = observable.select(k=kedges)
    observable_fine = observable_fine.map(lambda pole: pole.clone(k=np.mean(kedges, axis=-1)))
    value_fine = matrix.dot(spectrum_covariance.value()).dot(matrix.T)
    spectrum_covariance_fine = spectrum_covariance.clone(value=value_fine, observable=observable_fine)

    cov_mocks = Mesh2CorrelationPoles.cov(list(map(read, mock_fn(basename='cutsky_spectrum')))).at.observable.select(k=(0., mattrs.knyq.max() * 0.8))

    if False: #plot:
        #spectrum_covariance_fine.plot(corrcoef=True, show=True)
        ytransform = lambda x, y: x**4 * y
        kw = dict(ytransform=ytransform, offset=np.arange(3))
        fig = spectrum_covariance.plot_diag(**kw, color='k')
        fig = cov_mocks.plot_diag(**kw, color='C1', fig=fig)
        fig.axes[0].get_legend().remove()
        plt.show()
        spectrum_covariance_fine.plot_diag(**kw, color='k', show=True)

    cov_mocks = Mesh2CorrelationPoles.cov(list(map(read, mock_fn(basename='cutsky_correlation')))).at.observable.select(s=(20., 200.))

    if False:
        observable = cov_mocks.observable
        ax = plt.gca()
        for ill, ell in enumerate(observable.ells):
            color = f'C{ill:d}'
            pole = observable.get(ells=ell)
            ax.plot(s:=pole.coords('s'), s**2 * pole.value(), color=color, label=rf'$\ell = {ell:d}$')
            pole = correlation.get(ells=ell)
            ax.plot(s:=pole.coords('s'), s**2 * pole.value(), color=color, linestyle='--')
        plt.show()


    sedges = cov_mocks.observable.get(ells=0).edges('s')
    s = np.mean(sedges, axis=-1)
    nmodes = 4 * np.pi / 3. * (sedges[:, 1]**3 - sedges[:, 0]**3)
    matrix = project_to_correlation(sedges, observable_fine)
    ells = observable_fine.ells
    observable_correlation = Mesh2CorrelationPoles([Mesh2CorrelationPole(s=s, s_edges=sedges, num_raw=np.zeros_like(s), nmodes=nmodes, ell=ell) for ell in ells])
    value_correlation = matrix.dot(spectrum_covariance_fine.value()).dot(matrix.T)
    correlation_covariance = spectrum_covariance_fine.clone(value=value_correlation, observable=observable_correlation)
    if plot:
        correlation_covariance.plot(corrcoef=True, show=True)
        ytransform = lambda x, y: x**2 * y
        kw = dict(ytransform=ytransform, offset=np.arange(3))
        fig = correlation_covariance.plot_diag(**kw, color='k')
        #fig = cov_smooth.plot_diag(**kw, color='C2', fig=fig)
        fig = cov_mocks.plot_diag(**kw, color='C1', fig=fig)
        fig.axes[0].get_legend().remove()
        plt.show()


def test_pre_post_covariance(plot=False):

    selection = survey_selection(paint=False)
    selection = selection.clone(attrs=selection.attrs.clone(boxsize=3000.)).paint(resampler='cic', interlacing=0, compensate=False)
    mattrs = selection.attrs
    kmax = mattrs.knyq.max()
    pre_pre = get_theory(kmax=kmax, dk=0.01)
    pre_post = pre_pre.clone(value=pre_pre.value() * 0.5)
    post_post = pre_pre.clone(value=pre_pre.value() * 1.)

    from cosmoprimo import PowerSpectrumBAOFilter
    from scipy import special, integrate

    def get_post_recon_spectrum(cosmo, k=None, z=1., b1=1., smoothing_radius=15., ells=(0, 2, 4), fields=('post', 'post')):
        if k is None:
            k = np.linspace(0.01, 0.2, 100)
        def weights_leggauss(nx, sym=True):
            """Return weights for Gauss-Legendre integration."""
            x, wx = np.polynomial.legendre.leggauss((1 + sym) * nx)
            if sym:
                x, wx = x[nx:], (wx[nx:] + wx[nx - 1::-1]) / 2.
            return x, wx

        mu, wmu = weights_leggauss(8)
        q = cosmo.rs_drag
        klin = np.logspace(-3., 2., 1000)
        pklin = cosmo.get_fourier().pk_interpolator(of='delta_cb').to_1d(z=z)
        pknow = PowerSpectrumBAOFilter(pklin, engine='wallish2018').smooth_pk_interpolator()
        k = k[:, None]
        wiggles = pklin(k) - pknow(k)
        f = cosmo.growth_rate(z)
        wmu = np.array([wmu * (2 * ell + 1) * special.legendre(ell)(mu) for ell in ells])
        if fields == ('post', 'post'):
            j0 = special.jn(0, q * klin)
            sk = jnp.exp(-1. / 2. * (klin * smoothing_radius)**2)
            skc = 1. - sk
            sigma = 1. / (3. * np.pi**2) * integrate.simpson((1. - j0) * skc**2 * pklin(klin), klin)
            ksq = (1 + f * (f + 2) * mu**2) * k**2
            resummed_wiggles = (b1 + f * mu**2)**2 * jnp.exp(-1. / 2. * ksq * sigma) * wiggles
            pkmu = (b1 + f * mu**2)**2 * pknow(k) + resummed_wiggles
        elif fields == ('pre', 'post'):
            sk = jnp.exp(-1. / 2. * (klin * smoothing_radius)**2)
            sigma = 1. / (6. * np.pi**2) * integrate.simpson(sk * pklin(klin), klin)
            ksq = (1 + (1 + f)**2 * mu**2) * k**2
            pkmu = (b1 + f * mu**2)**2 * np.exp(- 1. / 2. * ksq * sigma) * pklin(k)
        poles = np.sum(pkmu * wmu[:, None, :], axis=-1)
        return poles

    from cosmoprimo.fiducial import DESI
    cosmo = DESI()
    k = pre_pre.get(ells=0).coords('k')
    kw = dict(k=k, z=1., b1=1.5, ells=pre_pre.ells, smoothing_radius=15.)
    post_post = get_post_recon_spectrum(cosmo, fields=('post', 'post'), **kw)
    post_post = pre_pre.clone(value=post_post.ravel())

    pre_post = get_post_recon_spectrum(cosmo, fields=('pre', 'post'), **kw)
    pre_post = pre_pre.clone(value=pre_post.ravel())

    if plot:
        ax = plt.gca()
        for ill, ell in enumerate(pre_pre.ells):
            color = f'C{ill:d}'
            pole = post_post.get(ells=ell)
            ax.plot(k:=pole.coords('k'), k * pole.value(), color=color, linestyle='-')
            pole = pre_post.get(ells=ell)
            ax.plot(k:=pole.coords('k'), k * pole.value(), color=color, linestyle='--')
        plt.show()


    theory = ObservableTree([pre_pre, pre_post, post_post], fields=[('pre', 'pre'), ('pre', 'post'), ('post', 'post')])

    #kw_window = dict(edges={'step': mattrs.cellsize.min()}, basis='bessel', los='local')
    kw_window = dict()
    window_fn = dirname / 'window.h5'

    if window_fn.exists():
        windows = read(window_fn)
    else:
        windows = compute_mesh2_covariance_window(selection, **kw_window)
        windows.write(window_fn)

    fields = [('pre',) * 4, ('post',) * 4, ('pre', 'post') * 2, ('post', 'pre') * 2]
    windows = ObservableTree([windows.get(fields=(0, 0, 0, 0))] * len(fields), fields=fields)
    covariance = compute_spectrum2_covariance(windows, theory)
    value = covariance.value()
    assert np.allclose(value, value.T)
    ytransform = lambda x, y: x**4 * y
    kw = dict(ytransform=ytransform, offset=np.arange(3))
    #covariance.plot(show=True)
    #fig = covariance.plot_diag(**kw, color='C1')
    #fig.axes[0].get_legend().remove()
    #plt.show()

    sedges = np.arange(50., 150., 4)
    sedges = np.column_stack([sedges[:-1], sedges[1:]])
    s = np.mean(sedges, axis=-1)
    nmodes = 4 * np.pi / 3. * (sedges[:, 1]**3 - sedges[:, 0]**3)
    from jaxpower.cov2 import project_to_correlation
    spectrum_pre = covariance.observable.get(fields=('pre', 'pre'))
    spectrum_post = covariance.observable.get(fields=('post', 'post'))
    # project spectrum_post to xi
    projector = project_to_correlation(sedges, spectrum_post)
    correlation_post = Mesh2CorrelationPoles([Mesh2CorrelationPole(s=s, s_edges=sedges, num_raw=np.zeros_like(s), nmodes=nmodes, ell=ell) for ell in spectrum_post.ells])
    rotation = [np.eye(spectrum_pre.size), projector]
    from scipy.linalg import block_diag
    rotation = block_diag(*rotation)
    observable = ObservableTree([spectrum_pre, correlation_post], labels=[('pre', 'pre'), ('post', 'post')])
    covariance = covariance.clone(value=rotation.dot(covariance.value()).dot(rotation.T), observable=observable)
    #covariance = covariance.at.observable.at(fields=('post', 'post')).get(ells=[0, 2])
    value = covariance.value()
    assert np.allclose(value, value.T)
    if plot:
        covariance.plot(corrcoef=True, show=True)
        fig = covariance.plot_diag(**kw, color='C1')
        fig.axes[0].get_legend().remove()
        plt.show()


def save_fkp_mocks():
    from jaxpower import FKPField, compute_fkp2_normalization, compute_fkp2_shotnoise
    mattrs = MeshAttrs(boxsize=2000., boxcenter=[0., 0., 1200], meshsize=128)
    pattrs = mattrs.clone(boxsize=1000., meshsize=64)
    theory = get_theory(kmax=np.sqrt(3) * mattrs.knyq.max())
    bin = BinMesh2SpectrumPoles(mattrs, edges=theory.select(k=(0., mattrs.knyq.max())).get(0).edges('k'), ells=(0, 2, 4))
    los = 'local'

    size = int(1e-4 * pattrs.boxsize.prod())

    @jit
    def mock_shotnoise(seed):
        seeds = random.split(seed)
        #mesh = generate_anisotropic_gaussian_mesh(attrs, poles=theory, los=los, seed=seed)
        data = generate_uniform_particles(pattrs, size, seed=seeds[0]).clone(attrs=mattrs)
        #data = data.clone(weights=1. + mesh.read(data.positions, resampler='cic', compensate=True))
        randoms = generate_uniform_particles(pattrs, 5 * size, seed=seeds[1]).clone(attrs=mattrs)
        fkp = FKPField(data, randoms)
        mesh = fkp.paint(resampler='tsc', interlacing=3, compensate=True, out='complex')
        norm = (size / pattrs.boxsize.prod())**2 * pattrs.boxsize.prod()
        #norm = compute_fkp2_normalization(fkp, cellsize=None)
        num_shotnoise = compute_fkp2_shotnoise(fkp, bin=bin)
        return compute_mesh2_spectrum(mesh, bin=bin, los=los).clone(norm=[norm] * len(bin.ells), num_shotnoise=num_shotnoise)

    @jit
    def mock(seed):
        seeds = random.split(seed)
        mesh = generate_anisotropic_gaussian_mesh(mattrs, poles=theory, los=los, seed=seed)
        data = generate_uniform_particles(pattrs, size, seed=seeds[0]).clone(attrs=mattrs)
        data = data.clone(weights=1. + mesh.read(data.positions, resampler='cic', compensate=True))
        randoms = generate_uniform_particles(pattrs, 5 * size, seed=seeds[1]).clone(attrs=mattrs)
        fkp = FKPField(data, randoms)
        mesh = fkp.paint(resampler='tsc', interlacing=3, compensate=True, out='complex')
        norm = (size / pattrs.boxsize.prod())**2 * pattrs.boxsize.prod()
        #norm = compute_fkp2_normalization(fkp, cellsize=None)
        num_shotnoise = compute_fkp2_shotnoise(fkp, bin=bin)
        return compute_mesh2_spectrum(mesh, bin=bin, los=los).clone(norm=[norm] * len(bin.ells), num_shotnoise=num_shotnoise)

    for i, fn in enumerate(mock_fn(basename='fkp_shotnoise')):
        print(i, end=" ", flush=True)
        poles = mock_shotnoise(random.key(i))
        poles.write(fn)

    for i, fn in enumerate(mock_fn(basename='fkp')):
        print(i, end=" ", flush=True)
        poles = mock(random.key(i))
        poles.write(fn)
    print()


def test_fkp2_window(plot=False):

    from cosmoprimo.fiducial import DESI
    mattrs = MeshAttrs(boxsize=2000., boxcenter=[0., 0., 1200], meshsize=128)
    pattrs = mattrs.clone(boxsize=1000., meshsize=64)

    size = int(1e5)
    randoms = generate_uniform_particles(pattrs, size, seed=32).clone(attrs=mattrs)
    windows = compute_fkp2_covariance_window(randoms, edges={'step': mattrs.cellsize.min()}, interlacing=2, resampler='tsc', los='z')

    from jaxpower.utils import plotter

    @plotter
    def plot(self, fig=None):
        from matplotlib import pyplot as plt
        if fig is None:
            fig, ax = plt.subplots()
        else:
            ax = fig.axes[0]
        for ill, ell in enumerate(self.ells):
            pole = self.get(ell)
            ax.plot(pole.coords('s'), pole.value())
        ax.legend()
        ax.grid(True)
        #ax.set_xscale('log')
        return fig

    if plot:
        plot(windows[0].get((0, 0, 0, 0)), show=True)


def test_fkp2_covariance(plot=False):
    mattrs = MeshAttrs(boxsize=2000., boxcenter=[0., 0., 1200], meshsize=128)
    pattrs = mattrs.clone(boxsize=1000., meshsize=64)

    theory = get_theory(kmax=mattrs.knyq.max())
    size = int(1e-4 * pattrs.boxsize.prod())

    randoms = generate_uniform_particles(pattrs, size, seed=32).clone(attrs=mattrs)
    #edges = {'step': attrs.cellsize.min()}
    edges = None

    window_fn = dirname / 'window_fkp.h5'

    if window_fn.exists():
        windows = list(read(window_fn))
    else:
        windows = compute_fkp2_covariance_window(randoms, edges=edges, interlacing=2, resampler='tsc', los='local')
        windows.write(window_fn)

    covs = compute_spectrum2_covariance(windows, theory, delta=0.2)
    for cov in covs:
        cov = cov.value()
        assert np.allclose(cov, cov.T)

    klim = (0., mattrs.knyq.max())
    covs = [cov.at.observable.select(k=klim) for cov in covs]

    cov_mocks = Mesh2SpectrumPoles.cov(list(map(read, mock_fn(basename='fkp')))).at.observable.select(k=klim)
    cov_mocks_shotnoise = Mesh2SpectrumPoles.cov(list(map(read, mock_fn(basename='fkp_shotnoise')))).at.observable.select(k=klim)

    ratio_shotnoise = cov_mocks.observable.get(ells=0).values('shotnoise')[0] / cov_mocks_shotnoise.observable.get(ells=0).values('shotnoise')[0]
    print(ratio_shotnoise)
    print([np.isnan(cov.value()).any() for cov in covs])

    if plot:
        ytransform = lambda x, y: x**2 * y
        kw = dict(ytransform=ytransform)
        fig = covs[2].plot_diag(**kw, color='C0')
        cov_mocks_shotnoise.plot_diag(**kw, color='C1', fig=fig, show=True)
    if plot:
        ytransform = lambda x, y: x**2 * y
        kw = dict(ytransform=ytransform)
        cov_ws = covs[1].clone(value=ratio_shotnoise * covs[1].value())
        cov_ss = covs[2].clone(value=ratio_shotnoise**2 * covs[2].value())
        fig = covs[0].clone(value=covs[0].value() + cov_ws.value() + cov_ss.value()).plot_diag(**kw, color='C0')
        cov_mocks.plot_diag(**kw, color='C1', fig=fig, show=True)


def test_multitracer_covariance(plot=False):
    boxcenter = np.array([0., 0., 1200])
    mattrs = MeshAttrs(boxsize=1000., boxcenter=boxcenter, meshsize=64)
    pattrs = mattrs.clone(boxsize=500.)

    theory = get_theory(kmax=mattrs.knyq.max(), dk=0.04)
    size = int(1e-4 * pattrs.boxsize.prod())

    ialpha = 5
    randoms1 = generate_uniform_particles(pattrs, size * ialpha, seed=32).clone(attrs=mattrs)
    randoms2 = generate_uniform_particles(pattrs, size * ialpha, seed=42).clone(attrs=mattrs)
    #edges = {'step': attrs.cellsize.min()}
    edges = None

    window_fn = dirname / 'window_fkp_multitracer.h5'

    if window_fn.exists():
        windows = read(window_fn)
    else:
        windows = compute_fkp2_covariance_window([randoms1, randoms2], edges=edges, interlacing=2, resampler='tsc', los='local', fields=['a', 'b'])
        windows.write(window_fn)

    #pole = windows.get(types='WW', fields=('a', 'a', 'b', 'b'), ells=0)
    #pole2 = windows.get(types='WW', fields=('b', 'b', 'a', 'a'), ells=0)
    #assert np.allclose(pole.value(), pole2.value())

    #windows = windows.map(lambda pole, label: pole.clone(value=(label['ells'] == 0) * pole.value()), input_label=True)
    #windows = list(windows)
    #for i, window in enumerate(windows):
    #    windows[i] = ObservableTree([next(iter(window))] * len(window.fields), fields=window.fields)

    #theory = ObservableTree([theory] * 4, fields=[('a', 'a'), ('a', 'b'), ('b', 'a'), ('b', 'b')])
    theory = ObservableTree([theory, theory.clone(value=0.8 * theory.value()), theory.clone(value=0.8 * theory.value()), theory.clone(value=0.9 * theory.value())],
                            fields=[('a', 'a'), ('a', 'b'), ('b', 'a'), ('b', 'b')])
    #theory = theory.get(ells=[0])
    covs = compute_spectrum2_covariance(windows, theory, return_type='list', delta=0.1)
    #covs[0].write(dirname / 'cov_ww.h5')
    assert covs[0].observable.fields == [('a', 'a'), ('a', 'b'), ('b', 'a'), ('b', 'b')]
    scov = 0.
    for name, cov in zip(['WW', 'WS', 'SS'], covs):
        block = cov.at.observable.get(fields=('a', 'b')).value()
        block2 = cov.at.observable.get(fields=('b', 'a')).value()
        assert np.allclose(block, block2.T), name
        sub = cov.at.observable.get(fields=[('a', 'b'), ('b', 'a')])
        size = sub.observable.get(fields=('a', 'b')).size
        assert np.allclose(np.diag(sub.value()[size:, size:]), np.diag(sub.value()[:size, :size]))
        assert np.allclose(np.diag(sub.value()[:size, size:]), np.diag(sub.value()[:size, :size]))
        cov = cov.value()
        assert np.allclose(cov, cov.T), name
        scov += cov

    cov = compute_spectrum2_covariance(windows, theory, delta=0.1)
    assert np.allclose(cov.value(), scov)


def test_overlapping_bins_covariance():
    # Two overlapping redshift (here distance) bins A, B of one catalog share the objects of their intersection:
    # Cov[P^AA, P^BB] gets the shot noise of the shared objects, S_AB = nbar_cap w_A w_B, on top of the clustering
    # of all A-B pairs (arXiv:1811.05714 eq. A.10 with (a, b, c, d) = (A, A, B, B))
    from jaxpower import FKPField
    mattrs = MeshAttrs(boxsize=1000., boxcenter=[0., 0., 1200], meshsize=32)
    pattrs = mattrs.clone(boxsize=500.)
    theory = get_theory(kmax=mattrs.knyq.max(), dk=0.02).get(ells=[0])
    size = int(1e-4 * pattrs.boxsize.prod())
    data = generate_uniform_particles(pattrs, size, seed=42).clone(attrs=mattrs)
    randoms = generate_uniform_particles(pattrs, 20 * size, seed=84).clone(attrs=mattrs)

    def distance(particles):
        return jnp.sqrt(jnp.sum(particles.positions**2, axis=-1))

    dlim = np.quantile(np.asarray(distance(randoms)), [1. / 3., 2. / 3.])

    def get_fkp(dmin, dmax):
        # Each bin is the parent catalog, with zero weight outside the bin
        return FKPField(*[particles.clone(weights=particles.weights * ((distance(particles) >= dmin) & (distance(particles) < dmax)))
                          for particles in [data, randoms]])

    fields = [('A', 'A'), ('A', 'B'), ('B', 'A'), ('B', 'B')]
    theories = ObservableTree([theory] * 4, fields=fields)

    def get_covs(fkps, shared):
        windows = compute_fkp2_covariance_window(fkps, fields=['A', 'B'], shared=shared, ells=(0,), interlacing=2, resampler='tsc', los='local')
        covs = compute_spectrum2_covariance(windows, theories, return_type='list', delta=0.06)
        return windows, [cov.value().reshape(4, len(theory.get(0).coords('k')), 4, -1) for cov in covs]  # WW, WS, SS

    def assert_close(a, b, rtol=1e-5):
        assert np.all(np.isfinite(a)) and np.all(np.isfinite(b))
        assert np.max(np.abs(a - b)) <= rtol * max(np.max(np.abs(b)), np.max(np.abs(a))), (a, b)

    # Half-overlapping bins: A = lower 2/3, B = upper 2/3 in distance
    overlap = [get_fkp(0., dlim[1]), get_fkp(dlim[0], np.inf)]
    windows, covs_shared = get_covs(overlap, shared=[('A', 'B')])
    for name in ['WS', 'SW', 'SS']:
        assert ('A', 'B', 'A', 'B') in windows.get(types=name).fields, name
    _, covs_distinct = get_covs(overlap, shared=None)
    for i in range(3):
        # Auto covariances and the clustering term are unchanged
        assert_close(covs_shared[i][0, :, 0], covs_distinct[i][0, :, 0])
        assert_close(covs_shared[i][3, :, 3], covs_distinct[i][3, :, 3])
    assert_close(covs_shared[0][0, :, 3], covs_distinct[0][0, :, 3])
    # Distinct samples have no shot noise in the cross-covariance; shared objects do
    for i in [1, 2]:
        assert np.all(covs_distinct[i][0, :, 3] == 0.)
        assert np.all(np.diag(covs_shared[i][0, :, 3]) > 0.)
    # Broad-band correlation of P^AA and P^BB: V_cap / sqrt(V_A V_B) = 1 / 2
    cov = sum(covs_shared)
    weight = theory.get(0).coords('k')**2
    weight = np.where(theory.get(0).coords('k') > 0.02, weight, 0.) / weight.sum()
    corr = weight.dot(cov[0, :, 3]).dot(weight) / np.sqrt(weight.dot(cov[0, :, 0]).dot(weight) * weight.dot(cov[3, :, 3]).dot(weight))
    assert abs(corr - 0.5) < 0.1, corr

    # Identical bins: the two estimators coincide, Cov[P^AA, P^BB] = Var[P^AA]
    _, covs = get_covs([get_fkp(0., np.inf)] * 2, shared=[('A', 'B')])
    for i in range(3):
        assert_close(covs[i][0, :, 3], covs[i][0, :, 0])
        assert_close(covs[i][3, :, 3], covs[i][0, :, 0])

    # Disjoint bins: no object in common, so no shot noise in the cross-covariance (and no 0 / 0)
    _, covs = get_covs([get_fkp(0., dlim[0]), get_fkp(dlim[1], np.inf)], shared=[('A', 'B')])
    for i in [1, 2]:
        assert np.all(covs[i][0, :, 3] == 0.)

    # Shared fields must be given as the same parent catalog
    import pytest
    from jaxpower import ParticleField

    def cut(particles, dmax):
        mask = np.asarray(distance(particles) < dmax)
        return ParticleField(particles.positions[mask], particles.weights[mask], attrs=mattrs)

    cut = [FKPField(*[cut(particles, dmax) for particles in [data, randoms]]) for dmax in dlim]
    with pytest.raises(ValueError):
        compute_fkp2_covariance_window(cut, fields=['A', 'B'], shared=[('A', 'B')], ells=(0,))


def test_fkp2_window_split():
    # Randoms given without data, split into disjoint subsamples for the window factors: each subsample stands for all the randoms
    from jaxpower import FKPField, ParticleField
    mattrs = MeshAttrs(meshsize=8, boxsize=80., boxcenter=[40.] * 3)
    positions = np.repeat((np.moveaxis(np.indices((8,) * 3), 0, -1).reshape(-1, 3) + 0.1) * 10., 256, axis=0)
    randoms = ParticleField(positions, attrs=mattrs)
    kw = dict(edges={'step': 5., 'max': 30.}, ells=(0,), los='z', resampler='ngp', interlacing=0)
    names = ['WW', 'WS', 'SW', 'SS']

    def zero_lag(windows):
        return np.array([float(next(iter(windows.get(types=name))).get(0).value()[0]) for name in names])

    ref = compute_fkp2_covariance_window(randoms, **kw)
    # As with data = randoms, which is scaled by the sum of the weights of the data
    windows = [compute_fkp2_covariance_window(fkp, split=42, **kw) for fkp in [randoms, FKPField(randoms, randoms)]]
    for name in names:  # nan: separation bins without any mesh separation
        assert np.allclose(windows[0].get(types=name).value(), windows[1].get(types=name).value(), rtol=1e-6, atol=0., equal_nan=True), name
    # With many randoms per cell, the subsamples give what all the randoms give (the WS and SS windows used to be 4 and 16 times larger)
    assert np.allclose(zero_lag(windows[0]), zero_lag(ref), rtol=3e-2), zero_lag(windows[0]) / zero_lag(ref)
    # Nothing changes without split
    for name in names:
        assert np.allclose(compute_fkp2_covariance_window(FKPField(randoms, randoms), **kw).get(types=name).value(), ref.get(types=name).value(), rtol=1e-6, atol=0., equal_nan=True)


def get_gaussian_window(rperp, rpar, amplitude=1., ells=tuple(range(0, 17, 2))):
    r"""
    Multipoles of the window correlation :math:`A \exp[-s_\perp^2 / (4 R_\perp^2) - s_\parallel^2 / (4 R_\parallel^2)]`,
    and its Fourier transform, a function of :math:`(q_\perp^2, q_\parallel)`.
    """
    from scipy.special import eval_legendre
    s = np.arange(0.25, 500., 0.5)
    mu, wmu = np.polynomial.legendre.leggauss(256)  # the correlation is peaked along the line of sight at large separations
    value = amplitude * np.exp(-s[:, None]**2 * ((1. - mu**2) / (4. * rperp**2) + mu**2 / (4. * rpar**2)))
    poles = Mesh2CorrelationPoles([Mesh2CorrelationPole(s=s, num_raw=(2 * ell + 1) / 2. * value @ (wmu * eval_legendre(ell, mu)), norm=np.ones_like(s),
                                                        volume=4. * np.pi * s**2 * 0.5, ell=ell) for ell in ells])

    def fourier(qperp2, qpar):
        return amplitude * (4. * np.pi)**1.5 * rperp**2 * rpar * np.exp(-rperp**2 * qperp2 - rpar**2 * qpar**2)

    return poles, fourier


def test_multipoles_covariance():
    r"""
    The clustering term of the covariance of all multipoles, for one and two fields, against the angular average of its definition:
    Cov[P^ab_l(k), P^cd_l'(k')] = (2l + 1) (2l' + 1) < L_l(mu) L_l'(mu') [T^{ac,bd}(k, k') + T^{ad,bc}(k, k')] >, over the directions of k and k'
    (mu, mu' their cosines to the line of sight), T^{ac,bd}(k, k') = [P^ac(k) P^bd(k') + P^bd(k) P^ac(k')] / 2 FT[Q^{ac,bd}](k - k'), Q the window correlations.
    This involves none of the algebra (Legendre products, Bessel functions) of the implementation.
    In particular, l goes with k and l' with k': for l != l', the covariance is not symmetric in (k, k').
    """
    import itertools
    from scipy.special import eval_legendre
    k = np.array([0.04, 0.06, 0.09])
    edges = np.column_stack([k - 0.005, k + 0.005])
    mu, wmu = np.polynomial.legendre.leggauss(96)
    phi = (np.arange(192) + 0.5) * 2. * np.pi / 192
    mu1, mu2 = mu[:, None, None], mu[None, :, None]

    def sort(wfield):
        return tuple(sorted(wfield[:2])) + tuple(sorted(wfield[2:]))

    # jaxpower's Legendre products stop at ell = 8, so that window multipoles above are dropped: the multipoles (0, 2) of the covariance
    # and of the power spectrum only involve those up to 8; with 4, up to 16, of a few 1e-5 for a moderate anisotropy of the window
    for ells, list_fields, rperp, rpar, rtol in [((0, 2), [['a'], ['a', 'b']], (15., 25.), (25., 40.), 1e-7), ((0, 2, 4), [['a']], (19., 21.), (23., 27.), 1e-4)]:
        legendre = np.array([eval_legendre(ell, mu) for ell in ells])
        for fields in list_fields:
            rng = np.random.RandomState(seed=42)
            pairs = list(itertools.combinations_with_replacement(fields, 2))
            windows, fourier = {}, {}
            for wfield in [pair1 + pair2 for pair1, pair2 in itertools.product(pairs, pairs)]:
                windows[wfield], fourier[wfield] = get_gaussian_window(rng.uniform(*rperp), rng.uniform(*rpar), amplitude=rng.uniform(0.5, 1.5))
            pk = {}
            for ipair, pair in enumerate(pairs):
                pk[pair] = pk[pair[::-1]] = [(1. + 0.3 * ipair) * amplitude * (k / 0.05)**(-1. + 0.2 * ill - 0.1 * ipair) for ill, amplitude in zip(range(len(ells)), [1., 0.6, 0.2])]
            observables = list(itertools.product(fields, repeat=2))
            poles = ObservableTree([Mesh2SpectrumPoles([Mesh2SpectrumPole(k=k, k_edges=edges, num_raw=value, ell=ell) for ell, value in zip(ells, pk[pair])]) for pair in observables], fields=observables)
            cov = compute_spectrum2_covariance(ObservableTree(list(windows.values()), fields=list(windows)), poles)
            assert cov.observable.fields == observables
            cov = cov.value().reshape((len(observables), len(ells), len(k)) * 2)

            def get_pk(pair, ik):
                return sum(pole[ik] * leg for pole, leg in zip(pk[pair], legendre))

            for (io1, (a, b)), (io2, (c, d)) in itertools.combinations_with_replacement(enumerate(observables), 2):
                # The two Wick pairings; they are the same for auto spectra
                if b != a or d != c: pairings = [(1., [(a, c), (b, d)]), (1., [(a, d), (b, c)])]
                else: pairings = [(2., [(a, c), (b, d)])]
                ref = np.zeros((len(ells), len(k)) * 2)
                for (ik1, k1), (ik2, k2) in itertools.product(enumerate(k), repeat=2):
                    qperp2 = (k1 * np.sqrt(1. - mu1**2) - k2 * np.sqrt(1. - mu2**2) * np.cos(phi))**2 + (k2 * np.sqrt(1. - mu2**2) * np.sin(phi))**2
                    qpar = k1 * mu1 - k2 * mu2
                    value = 0.
                    for factor, (pair1, pair2) in pairings:
                        # < FT[Q] > over the azimuth, for the window symmetrized over the order of its two factors
                        window = sum(fourier[sort(wfield)](qperp2, qpar).mean(axis=-1) for wfield in [pair1 + pair2, pair2 + pair1]) / 2.
                        value += factor * (get_pk(pair1, ik1)[:, None] * get_pk(pair2, ik2)[None, :] + get_pk(pair2, ik1)[:, None] * get_pk(pair1, ik2)[None, :]) / 2. * window
                    for ill1, ill2 in itertools.product(range(len(ells)), repeat=2):
                        ref[ill1, ik1, ill2, ik2] = (2 * ells[ill1] + 1) * (2 * ells[ill2] + 1) * (wmu * legendre[ill1] / 2.).dot(value).dot(wmu * legendre[ill2] / 2.)
                assert np.abs(cov[io1, :, :, io2] - ref).max() < rtol * np.abs(ref).max(), ((a, b), (c, d), np.abs(cov[io1, :, :, io2] - ref).max() / np.abs(ref).max())
                # The covariance of different multipoles is not symmetric in (k, k')
                assert not np.allclose(ref[0, :, 1, :], ref[0, :, 1, :].T, rtol=1e-1, atol=0.)


def test_fftlog2():
    # Taken from https://github.com/eelregit/covdisc
    from mcfit import P2xi, xi2P
    # We want matching s for different l, but lowring=False with an even N is
    # problematic, because the forward and backward transformation matrix are no
    # longer inverse of each other -- their product is the identity matrix with
    # some huge corner oscillations
    # Therefore, I use Odd N (powers of 3) here
    lowring = False
    lgkmin, lgkmax = -6, 2
    Nk = 3645
    k = np.logspace(lgkmin, lgkmax, num=Nk, endpoint=False)

    def get_ell(l_max):
        return np.arange(0, l_max+1, 2)

    def get_H(k, l_max=8, lowring=False):
        """Return Hankel circulant matrix for all (l, k, k')"""
        ell = get_ell(l_max)
        return np.stack([P2xi(k, l=l, N=len(k), lowring=lowring).matrix(full=False)[2] for l in ell], axis=0)

    H = get_H(k)

    from cosmoprimo.fiducial import DESI

    cosmo = DESI(engine='eisenstein_hu')
    pk = cosmo.get_fourier().pk_interpolator().to_1d(z=0.)(k)

    from jaxpower.fftlog import SpectrumToCorrelation, CorrelationToSpectrum

    fftlog = SpectrumToCorrelation(k, ell=0, lowring=lowring, minfolds=False).fftlog

    H0 = jax.jacfwd(lambda fun: fftlog(fun, ignore_prepostfactor=True)[1])(jnp.zeros_like(k))

    class Correlation2Spectrum(object):

        def __init__(self, s, ells):
            from jaxpower.fftlog import CorrelationToSpectrum
            fftlog = CorrelationToSpectrum(s, ell=ells[0], lowring=False, minfolds=False).fftlog
            self._H = jax.jacfwd(lambda fun: fftlog(fun, extrap=False, ignore_prepostfactor=True)[1])(jnp.zeros_like(s))
            self._fftlog = CorrelationToSpectrum(s, ell=ells[1], lowring=False, minfolds=False).fftlog
            k = self._fftlog.y
            dlnk = jnp.diff(jnp.log(k)).mean()
            self._postfactor = 2 * np.pi**2 / dlnk / (k[..., None] * k)**1.5
            self.k = k
            self.s = s

        def __call__(self, fun):
            fun = self._H * fun
            _, fun = self._fftlog(fun, extrap=False, ignore_prepostfactor=True)
            return self.k, self._postfactor * fun


    def rescale_kk(k, power):
        return k[:, None]**power * k**power

    def get_s(k, lowring=False):
        return P2xi(k, N=len(k), lowring=lowring).y


    def get_Qlls(s, l_max, lp_max):
        ell = get_ell(l_max)
        ell_prime = get_ell(lp_max)
        Q = np.zeros((len(ell), len(ell_prime), len(s)))
        for j, lp in enumerate(ell_prime):
            for i, l in enumerate(ell):
                Q[i, j] = (2 * lp + 1) * (2 * l + 1) * np.exp(-(s / 100)**2)
        return Q


    def get_Qllkk(k, l_max=8, lp_max=8):
        """Return Q_ll(k, k) for all (l, l', k, k')"""
        s = get_s(k)

        ell = get_ell(l_max)
        ell_prime = get_ell(lp_max)

        Qlls = get_Qlls(s, l_max, lp_max)

        Q = H[:len(ell), None, ...] * Qlls[..., None, :]

        for j, lp in enumerate(ell_prime):
            for i, l in enumerate(ell):
                #Q[i, j] = Q[i, j] @ H[j]
                _, Q[i, j] = P2xi(k, l=lp, N=len(k),
                                lowring=lowring)(Q[i, j], axis=1,
                                                extrap=False, convonly=True)

        dlnk = np.diff(np.log(k)).mean()
        Q *= 2 * np.pi**2 / dlnk / rescale_kk(k, 1.5)
        return Q

    def get_Qllkk2(k, l_max=8, lp_max=8):
        """Return Q_ll(k, k) for all (l, l', k, k')"""
        s = get_s(k)

        ell = get_ell(l_max)
        ell_prime = get_ell(lp_max)

        Qll = get_Qlls(s, l_max, lp_max)
        Q = np.zeros((len(ell), len(ell_prime), len(k), len(k)))

        for j, lp in enumerate(ell_prime):
            for i, l in enumerate(ell):
                #Q[i, j] = Q[i, j] @ H[j]
                #fftlog = Correlation2SpectrumK(k, (l, lp))
                #assert np.allclose(fftlog.s, s)
                fftlog = Correlation2Spectrum(s, (l, lp))
                assert np.allclose(fftlog.k, k)
                _, Q[i, j] = fftlog(Qll[i, j])

        return Q

    Qref = get_Qllkk(k, l_max=2, lp_max=2)
    Q = get_Qllkk2(k, l_max=2, lp_max=2)
    assert np.allclose(Q, Qref)
    #ax = plt.gca()
    #ax.pcolormesh(d[0])
    #plt.show()


def test_bspline():

    def f(x):
        return np.sin(x)

    k = 3
    xt = np.linspace(0., 2. * np.pi, 10)
    xo = np.linspace(0., 2. * np.pi, 50)
    y = f(xt)

    matrix = matrix_spline_interp(xt, xo, k=k)
    yinterp = matrix.dot(y)
    bspl = make_interp_spline(x, y, k=k)

    ax = plt.gca()
    ax.plot(x, y, color='k', linestyle='--')
    ax.plot(xo, yinterp, color='k', linestyle='-')
    ax.plot(xo, bspl(xo), color='k', linestyle=':')
    plt.show()


def test_matrix_spline_integral_polynomial(degree=3):
    xt = np.linspace(0.0, 1.0, 9)
    xo = np.array([0.0, 0.2, 0.5, 0.8, 1.0])

    yt = xt**degree

    # Exact antiderivative of x**degree, with constant chosen to be 0 at x=0
    expected = xo**(degree + 1) / (degree + 1)

    mat = matrix_spline_interp(xt, xo, deriv=-1, interp_order=3)
    got = mat @ yt

    assert np.allclose(got, expected, rtol=1e-11, atol=1e-11)


def test_rebin2d():
    x = np.linspace(0.1, 0.9, 5)   # output bin centers
    y = np.linspace(0.2, 1.8, 6)   # output bin centers

    xp = np.linspace(0.0, 1.0, 9)   # input sample points
    yp = np.linspace(0.0, 2.0, 11)  # input sample points

    fx = xp**2
    gy = 1.0 + yp
    fp = np.outer(fx, gy)  # f(x, y) = x^2 (1 + y), shape (len(xp), len(yp))

    def _edges_from_centers(x):
        x = np.asarray(x)
        edges = np.empty(len(x) + 1, dtype=x.dtype)
        edges[1:-1] = 0.5 * (x[:-1] + x[1:])
        edges[0] = x[0] - 0.5 * (x[1] - x[0])
        edges[-1] = x[-1] + 0.5 * (x[-1] - x[-2])
        return edges

    xe = _edges_from_centers(x)
    ye = _edges_from_centers(y)

    Mx = matrix_rebin(xe, xp, wt=xp**2, interp_order=3)
    My = matrix_rebin(ye, yp, wt=yp**2, interp_order=3)

    got = Mx @ fp @ My.T

    # Expected result using the same convention as matrix_rebin:
    # numerator = integral of spline-interpolated sampled product
    # denominator = integral of spline-interpolated sampled weight

    expected_x = Mx @ fx
    expected_y = My @ gy
    expected = np.outer(expected_x, expected_y)

    assert np.allclose(got, expected, rtol=1e-11, atol=1e-11)



if __name__ == '__main__':

    from jax import config
    config.update('jax_enable_x64', True)

    #export_sympy()
    #save_box_mocks()
    #test_box2_covariance(plot=True)
    #save_cutsky_mocks()
    #test_cutsky2_spectrum_covariance(plot=True)
    #test_cutsky2_correlation_covariance(plot=True)
    #test_pre_post_covariance()
    test_multitracer_covariance()
    test_overlapping_bins_covariance()
    test_fkp2_window_split()
    test_multipoles_covariance()
    #save_fkp_mocks()
    #test_fkp2_window(plot=True)
    #test_fkp2_covariance(plot=True)
    #test_bspline()
    #test_matrix_spline_integral_polynomial(degree=3)
    #test_rebin2d()