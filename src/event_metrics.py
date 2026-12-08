"""Exact balanced quadratic Wasserstein distances between paired particle clouds."""

import numpy as np


def exact_w2_batch(xa, wa, xb, wb):
    """Balanced unregularized W2. Positions (...,N,d); normalized weights (...,N)."""
    xa, wa, xb, wb = (np.asarray(v, dtype=np.float64) for v in (xa, wa, xb, wb))
    batch = np.broadcast_shapes(xa.shape[:-2], xb.shape[:-2], wa.shape[:-1], wb.shape[:-1])
    dim = xa.shape[-1]
    if dim != xb.shape[-1] or xa.shape[-2] != wa.shape[-1] or xb.shape[-2] != wb.shape[-1]:
        raise ValueError("Position and weight shapes are inconsistent")
    xa = np.broadcast_to(xa, batch + xa.shape[-2:])
    xb = np.broadcast_to(xb, batch + xb.shape[-2:])
    wa = np.broadcast_to(wa, batch + wa.shape[-1:])
    wb = np.broadcast_to(wb, batch + wb.shape[-1:])
    out = np.empty(batch)
    if dim == 1:
        from ot.lp.emd_wrap import emd_1d_sorted

        sa = np.argsort(xa[..., 0], axis=-1)
        sb = np.argsort(xb[..., 0], axis=-1)
        xa = np.take_along_axis(xa[..., 0], sa, axis=-1)
        xb = np.take_along_axis(xb[..., 0], sb, axis=-1)
        wa = np.take_along_axis(wa, sa, axis=-1)
        wb = np.take_along_axis(wb, sb, axis=-1)
        wa = wa / wa.sum(axis=-1, keepdims=True)
        wb = wb / wb.sum(axis=-1, keepdims=True)
        for i in np.ndindex(batch):
            _, _, cost = emd_1d_sorted(wa[i], wb[i], xa[i], xb[i], "sqeuclidean", 2.0)
            out[i] = np.sqrt(max(0.0, cost))
    elif dim == 2:
        from replay_transport import exact_w2

        for i in np.ndindex(batch):
            out[i] = exact_w2(xa[i], wa[i], xb[i], wb[i])
    else:
        raise ValueError("Expected one or two spatial coordinates")
    return out
