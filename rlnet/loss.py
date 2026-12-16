"""Training-only Radar Differential Distribution Regularization (RDDR)."""

import torch.nn.functional as F


def _js_divergence(p, q, eps=1e-8):
    """
    p, q: [N, D], each row sums to 1
    return: scalar
    """
    m = 0.5 * (p + q)
    js = 0.5 * (
        (p * ((p + eps).log() - (m + eps).log())).sum(dim=-1) +
        (q * ((q + eps).log() - (m + eps).log())).sum(dim=-1)
    )
    return js.mean()


def _to_mass_prob(x, pool=1, eps=1e-8):
    """
    x: [B, T-1, C, H, W], non-negative
    """

    B, Tm1, C, H, W = x.shape
    x = x.reshape(B * Tm1, C, H, W)

    if pool > 1:
        x = F.max_pool2d(x, kernel_size=pool, stride=pool)

    x = x.flatten(1)           # [B*(T-1), D]
    x = x + eps                # avoid all-zero distribution
    x = x / x.sum(dim=-1, keepdim=True)
    return x


def radar_diff_div_reg(pred_y, batch_y, scales=(1, 2), alpha=0.5, eps=1e-8):
    """Match multi-scale growth and decay distributions across lead times.

    Each lead-time difference is normalized independently over C, H, and W.
    The Jensen-Shannon divergences are then averaged over the batch and the
    T-1 adjacent prediction pairs, and finally averaged over ``scales``.
    """
    if pred_y.shape != batch_y.shape or pred_y.ndim != 5:
        raise ValueError("Expected matching [B, T, C, H, W] tensors")
    T = pred_y.shape[1]
    if T <= 1:
        return pred_y.new_tensor(0.0)

    # RDDR regularizes transitions entirely inside the generated sequence.
    # The observed-to-first-prediction transition is intentionally excluded:
    # the observed endpoint is a conditioning frame with different noise and
    # uncertainty characteristics from a model-generated predecessor.
    d_pred = pred_y[:, 1:] - pred_y[:, :-1]
    d_true = batch_y[:, 1:] - batch_y[:, :-1]

    grow_pred = F.relu(d_pred)
    grow_true = F.relu(d_true)

    decay_pred = F.relu(-d_pred)
    decay_true = F.relu(-d_true)

    loss_grow = pred_y.new_tensor(0.0)
    loss_decay = pred_y.new_tensor(0.0)

    for s in scales:
        pg = _to_mass_prob(grow_pred, pool=s, eps=eps)
        qg = _to_mass_prob(grow_true, pool=s, eps=eps)

        pd = _to_mass_prob(decay_pred, pool=s, eps=eps)
        qd = _to_mass_prob(decay_true, pool=s, eps=eps)

        loss_grow = loss_grow + _js_divergence(pg, qg, eps=eps)
        loss_decay = loss_decay + _js_divergence(pd, qd, eps=eps)

    loss_grow = loss_grow / len(scales)
    loss_decay = loss_decay / len(scales)

    return alpha * loss_grow + (1 - alpha) * loss_decay
