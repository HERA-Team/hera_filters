import numpy as np
import pytest
import scipy.sparse as sparse
import scipy.sparse.linalg as spla
from scipy.signal.windows import dpss

from ..lsqr import _lsqr, _sym_ortho, lsqr


def _dense(m, n, is_complex, cond=1e3, seed=0):
    """An m x n matrix with singular values spaced logarithmically from 1 down to 1 / cond, and a right-hand side."""
    rng = np.random.default_rng(seed)

    def gaussian(*shape):
        return rng.normal(size=shape) + (1j * rng.normal(size=shape) if is_complex else 0)

    k = min(m, n)
    U = np.linalg.qr(gaussian(m, k))[0]
    V = np.linalg.qr(gaussian(n, k))[0]
    return (U * np.logspace(0, -np.log10(cond), k)) @ V.conj().T, gaussian(m)


def _kron_operator(xp=np, LinearOperator=spla.LinearOperator, nt=60, nf=80, kt=6, kf=16, seed=0):
    """A weighted 2D DPSS model on a time x frequency grid with flagged channels and times, as a LinearOperator on
    `xp`'s arrays, and noisy data for it."""
    rng = np.random.default_rng(seed)
    T = xp.asarray(dpss(nt, 3, kt).T.astype(complex))
    F = xp.asarray(dpss(nf, 8, kf).T.astype(complex))
    sqrt_w = np.ones((nt, nf))
    sqrt_w[:, 30:40] = 0
    sqrt_w[20:25] = 0
    coefficients = rng.normal(size=(kt, kf)) + 1j * rng.normal(size=(kt, kf))
    noise = 0.1 * (rng.normal(size=(nt, nf)) + 1j * rng.normal(size=(nt, nf)))
    sqrt_w = xp.asarray(sqrt_w)
    b = (sqrt_w * (T @ xp.asarray(coefficients) @ F.T + xp.asarray(noise))).ravel()
    A = LinearOperator((nt * nf, kt * kf), dtype=complex,
                       matvec=lambda x: (sqrt_w * (T @ x.reshape(kt, kf) @ F.T)).ravel(),
                       rmatvec=lambda y: (T.T.conj() @ (sqrt_w * y.reshape(nt, nf)) @ F.conj()).ravel())
    return A, b


def _port(A, b, **kwargs):
    """The port of SciPy's LSQR that lsqr runs on CuPy arrays, run on NumPy arrays."""
    return _lsqr(np, spla.aslinearoperator(A), b, **kwargs)


def _assert_identical(ours, scipys):
    assert len(ours) == len(scipys) == 10
    for name, a, b in zip(["x", "istop", "itn", "r1norm", "r2norm", "anorm", "acond", "arnorm", "xnorm", "var"],
                          ours, scipys):
        if name in ("x", "var"):
            assert a.dtype == b.dtype, name
        np.testing.assert_array_equal(a, b, err_msg=name)


@pytest.mark.parametrize("is_complex", [False, True])
@pytest.mark.parametrize("damp", [0.0, 0.05])
@pytest.mark.parametrize("shape", [(120, 40), (40, 120)])
def test_port_matches_scipy_dense(is_complex, damp, shape):
    A, b = _dense(*shape, is_complex)
    _assert_identical(_port(A, b, damp=damp), spla.lsqr(A, b, damp=damp))


@pytest.mark.parametrize("damp", [0.0, 0.05])
def test_port_matches_scipy_operator(damp):
    A, b = _kron_operator()
    result = _port(A, b, damp=damp, atol=1e-8, btol=1e-8)
    assert result[2] > 20
    _assert_identical(result, spla.lsqr(A, b, damp=damp, atol=1e-8, btol=1e-8))


def test_port_matches_scipy_sparse():
    rng = np.random.default_rng(1)
    A = sparse.csr_matrix(np.where(rng.random((200, 60)) < 0.1, rng.normal(size=(200, 60)), 0))
    b = rng.normal(size=200)
    _assert_identical(_port(A, b), spla.lsqr(A, b))


@pytest.mark.parametrize("kwargs", [dict(calc_var=True), dict(x0=np.full(40, 0.1 + 0.1j)), dict(iter_lim=5),
                                    dict(atol=0, btol=0, conlim=10), dict(atol=0, btol=0, conlim=0)])
def test_port_matches_scipy_options(kwargs):
    A, b = _dense(120, 40, True, cond=1e6)
    result = _port(A, b, **kwargs)
    _assert_identical(result, spla.lsqr(A, b, **kwargs))
    if "iter_lim" in kwargs:
        assert result[1] == 7
    if kwargs.get("conlim") == 10:
        assert result[1] == 3


@pytest.mark.parametrize("consistent", [False, True])
def test_port_matches_scipy_machine_precision(consistent):
    # with no tolerances, LSQR stops when its tests reach machine precision: at the least-squares solution (istop 5),
    # or at the exact solution of a consistent system (istop 4)
    A, b = _dense(120, 40, True, cond=10)
    if consistent:
        b = A @ np.ones(40)
    result = _port(A, b, atol=0, btol=0)
    _assert_identical(result, spla.lsqr(A, b, atol=0, btol=0))
    assert result[1] == (4 if consistent else 5)


@pytest.mark.parametrize("seed", range(4))
def test_port_matches_scipy_tiny_damp(seed):
    # a consistent system with a damp far below its singular values, where the estimate of ||b - A x||^2 rounds to
    # below zero (a negative r1norm) for about half of all seeds
    A, _ = _dense(20, 20, False, cond=3, seed=seed)
    b = A @ np.ones(20)
    _assert_identical(_port(A, b, damp=1e-12, atol=0, btol=0), spla.lsqr(A, b, damp=1e-12, atol=0, btol=0))


def test_sym_ortho_zero_inputs():
    assert _sym_ortho(-3.0, 0) == (-1.0, 0, 3.0)
    assert _sym_ortho(0, 2.0) == (0, 1.0, 2.0)


def test_port_matches_scipy_zero_rhs():
    A, _ = _dense(50, 20, False)
    result = _port(A, np.zeros(50))
    assert result[1:3] == (0, 0)
    _assert_identical(result, spla.lsqr(A, np.zeros(50)))


def test_port_column_rhs():
    A, b = _dense(50, 20, False)
    _assert_identical(_port(A, b[:, None]), spla.lsqr(A, b[:, None]))


def test_lsqr_numpy_is_scipy(monkeypatch):
    scipy_lsqr = spla.lsqr
    calls = []

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return scipy_lsqr(*args, **kwargs)

    monkeypatch.setattr(spla, "lsqr", spy)
    A, b = _dense(50, 20, True)
    kwargs = dict(damp=0.05, iter_lim=7, calc_var=True)
    _assert_identical(lsqr(A, b, **kwargs), scipy_lsqr(A, b, **kwargs))
    assert calls == [dict(damp=0.05, atol=1e-6, btol=1e-6, conlim=1e8, iter_lim=7, calc_var=True, x0=None)]


def test_lsqr_cupy_matches_scipy():  # pragma: no cover (CI has no GPU)
    # the GPU sums in a different order, and those rounding differences grow with A's condition number
    cupy = pytest.importorskip("cupy")
    try:
        if cupy.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("no CUDA device")
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA device")

    A, b = _dense(300, 100, True)
    expected = spla.lsqr(A, b, damp=0.05, atol=1e-10, btol=1e-10)
    result = lsqr(cupy.asarray(A), cupy.asarray(b), damp=0.05, atol=1e-10, btol=1e-10)
    assert isinstance(result[0], cupy.ndarray)
    assert result[1:3] == expected[1:3]
    np.testing.assert_allclose(cupy.asnumpy(result[0]), expected[0], rtol=0, atol=1e-8 * np.linalg.norm(expected[0]))

    expected = spla.lsqr(*_kron_operator(np), atol=1e-8, btol=1e-8)
    from cupyx.scipy.sparse.linalg import LinearOperator
    result = lsqr(*_kron_operator(cupy, LinearOperator), atol=1e-8, btol=1e-8)
    assert result[1] == expected[1]
    np.testing.assert_allclose(cupy.asnumpy(result[0]), expected[0], rtol=0, atol=1e-8 * np.linalg.norm(expected[0]))
