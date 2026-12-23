"""LSQR on NumPy or CuPy arrays."""
from math import sqrt

import numpy as np
import scipy.sparse.linalg

eps = np.finfo(np.float64).eps


def _norm(xp, a):
    return float(xp.linalg.norm(a))


def _sym_ortho(a, b):
    """Stable Givens rotation: c, s and r with ``[c s; -s c] [a; b] = [r; 0]``."""
    if b == 0:
        return np.sign(a), 0, abs(a)
    elif a == 0:
        return 0, np.sign(b), abs(b)
    elif abs(b) > abs(a):
        tau = a / b
        s = np.sign(b) / sqrt(1 + tau * tau)
        c = s * tau
        r = b / s
    else:
        tau = b / a
        c = np.sign(a) / sqrt(1 + tau * tau)
        s = c * tau
        r = a / c
    return c, s, r


def lsqr(A, b, damp=0.0, atol=1e-6, btol=1e-6, conlim=1e8, iter_lim=None, *, calc_var=False, x0=None):
    """
    Solve ``A x = b``, or ``min ||A x - b||^2 + damp^2 ||x - x0||^2``, by LSQR, on NumPy or CuPy arrays. `x0` is zero
    unless given.

    On NumPy arrays without `calc_var` this is :func:`scipy.sparse.linalg.lsqr`. Otherwise it is a port of SciPy's LSQR
    (SciPy 1.18) that, on CuPy arrays, keeps the vectors on the GPU, and brings back to the host only the scalars LSQR's
    recurrences need, a few per iteration. The port follows SciPy's step for step: on NumPy arrays it returns exactly
    what SciPy's does, except for `var` when `A`, `b` or `x0` is complex.

    Parameters:
    -----------
    A : array, sparse matrix or LinearOperator
        The m x n matrix or operator, on the same device as `b`: anything ``aslinearoperator`` accepts, from
        :mod:`scipy.sparse.linalg` when `b` is a NumPy array and from :mod:`cupyx.scipy.sparse.linalg` when it is a
        CuPy array. Each iteration applies ``A.matvec`` and ``A.rmatvec`` once.
    b : numpy.ndarray or cupy.ndarray
        Right-hand side, of length m.
    damp, atol, btol, conlim, iter_lim, calc_var, x0
        As in :func:`scipy.sparse.linalg.lsqr`.

    Returns:
    --------
    x, istop, itn, r1norm, r2norm, anorm, acond, arnorm, xnorm, var
        As in :func:`scipy.sparse.linalg.lsqr`, except that `var` is always real, and estimates the diagonal of
        ``(A^H A + damp^2 I)^-1`` for complex problems as well as real ones. `x` and `var` are arrays of `b`'s module,
        the rest scalars on the host.
    """
    if type(b).__module__.split(".")[0] == "cupy":  # pragma: no cover (CI has no GPU)
        import cupy
        from cupyx.scipy.sparse.linalg import aslinearoperator
        return _lsqr(cupy, aslinearoperator(A), b, damp=damp, atol=atol, btol=btol, conlim=conlim, iter_lim=iter_lim,
                     calc_var=calc_var, x0=x0)
    if calc_var:
        return _lsqr(np, scipy.sparse.linalg.aslinearoperator(A), b, damp=damp, atol=atol, btol=btol, conlim=conlim,
                     iter_lim=iter_lim, calc_var=True, x0=x0)
    return scipy.sparse.linalg.lsqr(A, b, damp=damp, atol=atol, btol=btol, conlim=conlim, iter_lim=iter_lim, x0=x0)


def _lsqr(xp, A, b, damp=0.0, atol=1e-6, btol=1e-6, conlim=1e8, iter_lim=None, calc_var=False, x0=None):
    """:func:`scipy.sparse.linalg.lsqr` (SciPy 1.18) step for step, without its printing and with a real `var`, on
    `xp`'s arrays (NumPy or CuPy). `A` is a LinearOperator from `xp`'s ``scipy.sparse.linalg``; the rest are as in
    :func:`lsqr`."""
    b = xp.atleast_1d(b)
    if b.ndim > 1:
        b = b.squeeze()

    m, n = A.shape
    if iter_lim is None:
        iter_lim = 2 * n
    var = xp.zeros(n)

    itn = 0
    istop = 0
    ctol = 0
    if conlim > 0:
        ctol = 1 / conlim
    anorm = 0
    acond = 0
    dampsq = damp**2
    ddnorm = 0
    res2 = 0
    xnorm = 0
    xxnorm = 0
    z = 0
    cs2 = -1
    sn2 = 0

    # Set up the first vectors u and v for the bidiagonalization.
    # These satisfy  beta*u = b - A@x,  alfa*v = A'@u.
    u = b
    bnorm = _norm(xp, b)

    if x0 is None:
        x = xp.zeros(n)
        beta = bnorm
    else:
        x = xp.asarray(x0)
        u = u - A.matvec(x)
        beta = _norm(xp, u)

    if beta > 0:
        u = (1 / beta) * u
        v = A.rmatvec(u)
        alfa = _norm(xp, v)
    else:
        v = x.copy()
        alfa = 0

    if alfa > 0:
        v = (1 / alfa) * v
    w = v.copy()

    rhobar = alfa
    phibar = beta
    rnorm = beta
    r1norm = rnorm
    r2norm = rnorm

    arnorm = alfa * beta
    if arnorm == 0:
        return x, istop, itn, r1norm, r2norm, anorm, acond, arnorm, xnorm, var

    while itn < iter_lim:
        itn = itn + 1
        # Perform the next step of the bidiagonalization to obtain the
        # next  beta, u, alfa, v. These satisfy the relations
        #     beta*u  =  A@v   -  alfa*u,
        #     alfa*v  =  A'@u  -  beta*v.
        u = A.matvec(v) - alfa * u
        beta = _norm(xp, u)

        if beta > 0:
            u = (1 / beta) * u
            anorm = sqrt(anorm**2 + alfa**2 + beta**2 + dampsq)
            v = A.rmatvec(u) - beta * v
            alfa = _norm(xp, v)
            if alfa > 0:
                v = (1 / alfa) * v

        # Use a plane rotation to eliminate the damping parameter.
        # This alters the diagonal (rhobar) of the lower-bidiagonal matrix.
        if damp > 0:
            rhobar1 = sqrt(rhobar**2 + dampsq)
            cs1 = rhobar / rhobar1
            sn1 = damp / rhobar1
            psi = sn1 * phibar
            phibar = cs1 * phibar
        else:
            # cs1 = 1 and sn1 = 0
            rhobar1 = rhobar
            psi = 0.

        # Use a plane rotation to eliminate the subdiagonal element (beta)
        # of the lower-bidiagonal matrix, giving an upper-bidiagonal matrix.
        cs, sn, rho = _sym_ortho(rhobar1, beta)

        theta = sn * alfa
        rhobar = -cs * alfa
        phi = cs * phibar
        phibar = sn * phibar
        tau = sn * phi

        # Update x and w.
        t1 = phi / rho
        t2 = -theta / rho
        dk = (1 / rho) * w

        x = x + t1 * w
        w = v + t2 * w
        ddnorm = ddnorm + _norm(xp, dk)**2

        if calc_var:
            var = var + abs(dk)**2  # SciPy's dk**2 is wrong for complex dk

        # Use a plane rotation on the right to eliminate the
        # super-diagonal element (theta) of the upper-bidiagonal matrix.
        # Then use the result to estimate norm(x).
        delta = sn2 * rho
        gambar = -cs2 * rho
        rhs = phi - delta * z
        zbar = rhs / gambar
        xnorm = sqrt(xxnorm + zbar**2)
        gamma = sqrt(gambar**2 + theta**2)
        cs2 = gambar / gamma
        sn2 = theta / gamma
        z = rhs / gamma
        xxnorm = xxnorm + z**2

        # Test for convergence.
        # First, estimate the condition of the matrix  Abar,
        # and the norms of  rbar  and  Abar'rbar.
        acond = anorm * sqrt(ddnorm)
        res1 = phibar**2
        res2 = res2 + psi**2
        rnorm = sqrt(res1 + res2)
        arnorm = alfa * abs(tau)

        # Distinguish between
        #    r1norm = ||b - Ax|| and
        #    r2norm = rnorm in current code
        #           = sqrt(r1norm^2 + damp^2*||x - x0||^2).
        #    Estimate r1norm from
        #    r1norm = sqrt(r2norm^2 - damp^2*||x - x0||^2).
        if damp > 0:
            r1sq = rnorm**2 - dampsq * xxnorm
            r1norm = sqrt(abs(r1sq))
            if r1sq < 0:
                r1norm = -r1norm
        else:
            r1norm = rnorm
        r2norm = rnorm

        # Now use these norms to estimate certain other quantities,
        # some of which will be small near a solution.
        test1 = rnorm / bnorm
        test2 = arnorm / (anorm * rnorm + eps)
        test3 = 1 / (acond + eps)
        t1 = test1 / (1 + anorm * xnorm / bnorm)
        rtol = btol + atol * anorm * xnorm / bnorm

        # The following tests guard against extremely small values of
        # atol, btol  or  ctol.  (The user may have set any or all of
        # the parameters  atol, btol, conlim  to 0.)
        # The effect is equivalent to the normal tests using
        # atol = eps,  btol = eps,  conlim = 1/eps.
        if itn >= iter_lim:
            istop = 7
        if 1 + test3 <= 1:
            istop = 6
        if 1 + test2 <= 1:
            istop = 5
        if 1 + t1 <= 1:
            istop = 4

        # Allow for tolerances set by the user.
        if test3 <= ctol:
            istop = 3
        if test2 <= atol:
            istop = 2
        if test1 <= rtol:
            istop = 1

        if istop != 0:
            break

    return x, istop, itn, r1norm, r2norm, anorm, acond, arnorm, xnorm, var
