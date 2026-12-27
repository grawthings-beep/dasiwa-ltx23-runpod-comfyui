"""Bounded CPU analysis at the two cuts. Output stays at input resolution/precision."""
import cv2
import numpy as np


def _proxy(frame):
    h, w = frame.shape[:2]
    scale = min(1., 160 / max(h, w))
    rgb = cv2.resize(frame.detach().cpu().float().numpy(),
                     (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    if not np.isfinite(rgb).all():
        raise ValueError("Non-finite WAN frame at loop seam")
    return np.clip(rgb * 255., 0, 255)


def _flow(a, b):
    def gray(x):
        return cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return cv2.calcOpticalFlowFarneback(gray(a), gray(b), None, .5, 3, 15, 3, 5, 1.2, 0)


def _distance(a, b):
    return float(np.mean(np.abs(a - b)))


def _edge(a, b):
    # Signed displacement, not just speed: a reversal at the same pose must
    # score differently from a feature moving through it in one direction.
    return _flow(a, b), _distance(a, b)


def _jerk(before, after):
    delta = before[0] - after[0]
    return (float(np.sqrt(np.mean(delta * delta))) * 5.
            + abs(before[1] - after[1]) + .15 * max(before[1], after[1]))


def _score(edges):
    changes = [_jerk(a, b) for a, b in zip(edges, edges[1:])]
    return max(changes) + .5 * np.mean(changes)


def _edges(frames):
    return [_edge(a, b) for a, b in zip(frames, frames[1:])]


def _warp(a, coords):
    return cv2.remap(a, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _grid(h, w):
    return np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0)


def _motion(a, b):
    """Reject low-confidence, occluded and large displacements; never dissolve a cut."""
    fwd, back = _flow(a, b), _flow(b, a)
    h, w = a.shape[:2]
    grid = _grid(h, w)
    moving = np.max(abs(a - b), axis=2) > 8
    if moving.mean() < .004:
        return None
    error = np.linalg.norm(fwd + _warp(back, grid + fwd), axis=2)
    if (np.percentile(error[moving], 85) > 1.4
            or np.percentile(np.linalg.norm(fwd[moving], axis=1), 95) > .12 * min(h, w)):
        return None
    aligned = _warp(b, grid + fwd)
    if _distance(a, aligned) > .65 * _distance(a, b):
        return None
    return fwd, back


def _between(a, b, motion, t):
    h, w = a.shape[:2]
    fwd, back = motion
    scale = np.float32([w / fwd.shape[1], h / fwd.shape[0]])
    grid = _grid(h, w)
    left = _warp(a, grid - cv2.resize(fwd, (w, h)) * scale * t)
    right = _warp(b, grid - cv2.resize(back, (w, h)) * scale * (1. - t))
    return cv2.addWeighted(left, 1. - t, right, t, 0)


def _smooth(body, endpoint):
    """Search small windows across the wrap and replace (never drop) skipped times."""
    import torch
    window = [body[i] for i in range(-5, 6)]
    proxy = [_proxy(frame) for frame in window]
    edges = _edges(proxy)
    original = best = _score(edges)
    choice = None
    # The generated 81st frame is a second estimate for time zero, not an
    # extra time step. It can also be better than the generated first frame.
    alt = _proxy(endpoint)
    if _distance(alt, proxy[5]) <= 18:
        cost = _score(edges[:4] + _edges([proxy[4], alt, proxy[6]]) + edges[6:])
        if cost < best:
            best, choice = cost, (4, 6, None)
    for l in (4, 3, 2):
        for r in (5, 6, 7):
            if not 2 <= r - l <= 4:
                continue
            motion = _motion(proxy[l], proxy[r])
            if motion is None:
                continue
            patch = [_between(proxy[l], proxy[r], motion, k / (r-l)) for k in range(1, r-l)]
            if max(_distance(a, b) for a, b in zip(patch, proxy[l+1:r])) > 18:
                continue
            cost = _score(edges[:l] + _edges([proxy[l], *patch, proxy[r]]) + edges[r:])
            if cost < best:
                best, choice = cost, (l, r, motion)
    if choice is None or best >= .97 * original:
        return {}, "circular"
    l, r, motion = choice
    if motion is None:
        return {0: endpoint}, "endpoint"
    a, b = (window[i].detach().cpu().float().numpy() for i in (l, r))
    patch = {i-5: torch.from_numpy(_between(a, b, motion, (i-l)/(r-l))).to(body)
             for i in range(l+1, r)}
    return patch, f"flow[{l-5}:{r-5}]"


def _cast(old, new):
    # Estimate per-channel bias on time-aligned context, not a moving edge.
    diff = np.concatenate([a[::3, ::3] - b[::3, ::3] for a, b in zip(old, new)], axis=0)
    bias = np.median(diff, axis=(0, 1))
    if abs(bias).max() <= 14 and (np.max(abs(diff-bias), axis=2) < 9).mean() > .7:
        return bias
    return np.zeros(3, dtype=np.float32)


def _cut(old, new, original, generated, choices, entering):
    """Index of the first frame from the next clip in the shared timeline."""
    a, b = (old, new) if entering else (new, old)
    before, after = (original, generated) if entering else (generated, original)

    def score(i):
        transition = _edge(a[i-1], b[i])
        error = _jerk(before[i-2], transition) + _jerk(transition, after[i])
        # Prefer a short overlap when scores tie.
        mismatch = _distance(old[i-1 if entering else i], new[i-1 if entering else i])
        return error + .35 * mismatch + .05 * (9-i if entering else i-25)

    return min(choices, key=score)


def _align(old, new, i):
    # Small same-instant displacements only. Fade the warp over the first
    # three frames of the patch; never turn a real pan into a still.
    motion = _motion(old[i], new[i])
    if motion is None:
        return None
    flow = motion[0]
    if np.percentile(np.linalg.norm(flow, axis=2), 99) > 2.5:
        return None
    return flow


def _shift(frame, flow, weight):
    h, w = frame.shape[:2]
    scale = np.float32([w / flow.shape[1], h / flow.shape[0]])
    return _warp(frame, _grid(h, w) + cv2.resize(flow, (w, h)) * scale * weight)


def _splice(body, bridge, fallback):
    import torch
    if bridge.shape != (33, *body.shape[1:]):
        raise ValueError("Unexpected WAN bridge shape (expected 33 frames at source resolution)")
    old = [_proxy(body[i]) for i in range(-16, 17)]
    new = [_proxy(frame) for frame in bridge]
    left = _cast(old[3:9], new[3:9])
    right = _cast(old[25:31], new[25:31])
    colors = np.linspace(left, right, len(new), dtype=np.float32)
    new = [np.clip(frame + bias, 0, 255) for frame, bias in zip(new, colors)]
    original, generated = _edges(old), _edges(new)
    l = _cut(old, new, original, generated, range(4, 10), True)
    r = _cut(old, new, original, generated, range(25, 31), False)
    # Don't introduce a new subject, a hard cut, or an unrelated shot.
    mismatch = [_distance(a, b) for a, b in zip(old, new)]
    # Keep both handoffs strict. Inside the synthesized gap, same-time RGB
    # error alone confuses a newly corrected trajectory with an identity
    # change. Accept a large move only if it closely matches a nearby actual
    # pose (within 3 original frames). Never use that pose as output.
    drift = any(mismatch[i] > 42 and min(_distance(new[i], frame) for frame in old[i-3:i+4]) > 18
                for i in range(9, 25))
    if max(mismatch[l-1:9] + mismatch[25:r+1]) > 24 or drift:
        return None, "rejected=appearance"
    # A frozen replacement can score perfectly on acceleration. Don't let it
    # win just by erasing a whole second of otherwise sustained movement.
    prior_motion = np.median([edge[1] for edge in original[8:25]])
    new_motion = np.median([edge[1] for edge in generated[8:25]])
    if prior_motion > .5 and new_motion < .15 * prior_motion:
        return None, "rejected=freeze"
    ref = old.copy()
    for i, frame in fallback.items():
        ref[16+i] = _proxy(frame)
    baseline = _score(_edges(ref)) if fallback else _score(original)
    proposal = old[:l] + new[l:r] + old[r:]
    warped = proposal.copy()
    corrections = {}
    for i, step in ((l, 1), (r-1, -1)):
        flow = _align(old, new, i)
        if flow is not None:
            for k, weight in enumerate((.85, .5, .15)):
                j = i + k * step
                corrections[j] = (flow, weight)
                warped[j] = _shift(new[j], flow, weight)
    score = _score(_edges(proposal))
    if corrections:
        adjusted = _score(_edges(warped))
        if adjusted < score:
            score = adjusted
        else:
            corrections.clear()
    report = f"cuts={l}:{r} score={baseline:.3f}->{score:.3f}"
    if score >= baseline:
        return None, f"rejected=motion {report}"
    patch = {}
    for i in range(l, r):
        frame = bridge[i].detach().cpu().float().numpy()
        frame = np.clip(frame + colors[i] / 255., 0, 1)
        if i in corrections:
            frame = _shift(frame, *corrections[i])
        patch[i-16] = torch.from_numpy(frame).to(body)
    return patch, report


def close_loop(images, bridge=None):
    """Return N unique time slots and one temporary RIFE endpoint, never N+1 saved frames."""
    if len(images) < 17 or (bridge is not None and len(images) < 37):
        raise ValueError("Loop too short for nonoverlapping motion context")
    body = images[:-1]
    patch, method = _smooth(body, images[-1])
    detail = ""
    if bridge is not None:
        better, detail = _splice(body, bridge, patch)
        if better is not None:
            method, patch = "bridge", better
    result = images.clone()
    for offset, frame in patch.items():
        result[offset % len(body)].copy_(frame)
    # RIFE(loop=True) uses this only as its last right-hand neighbour and
    # drops it once, even when interpolation is disabled.
    result[-1].copy_(result[0])
    return result, f"selected={method} {detail}".strip()
