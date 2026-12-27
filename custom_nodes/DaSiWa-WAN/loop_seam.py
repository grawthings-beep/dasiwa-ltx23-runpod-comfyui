"""Bounded CPU analysis at the two cuts. Output stays at input resolution/precision."""
import cv2
import numpy as np

from . import loop_rhythm as rhythm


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


def _reference(body):
    # Never let the defective seam set its own target. Bound both CPU work
    # and proxy storage on longer clips. Edges span source indices [12,N-12).
    start = max(12, (len(body)-96)//2)
    if len(body) - 2*start < 12:
        return None, None
    frames = [_proxy(frame) for frame in body[start:len(body)-start+1]]
    edges = _edges(frames)
    motion = rhythm.vectors(edges)
    changes = [_jerk(a, b) for a, b in zip(edges, edges[1:])]
    profile = rhythm.detect(motion, changes)
    return (profile, (start, frames, edges)) if profile else (None, None)


def _window(body, patch):
    return [_proxy(patch.get(i, body[i])) for i in range(-16, 17)]


def _ratios(profile, edges):
    speed, amplitude = profile.windows(rhythm.vectors(edges)).min(axis=0)
    return f"speed={speed:.2f} amplitude={amplitude:.2f}"


def _recover(body, old, original, profile, source):
    """Last resort for a weak original AND no usable WAN bridge.

    Match a continuous passage from this very shot to BOTH joins. No
    playback reversal, repeated endpoint, retiming or new diffusion pass.
    """
    start, frames, interior = source
    p = profile.period
    # Scan on subsampled RGB. Rank each side independently for a given phase.
    # Only the best few pairs need fresh optical flow across the joins.
    candidates = []
    small = np.stack([f[::4, ::4] for f in frames])
    span = range(max(4, p-2), min(12, p+4)+1)
    for mid in range(p, len(frames)-p):
        cuts = []
        for side in (-1, 1):
            options = []
            for size in span:
                j = mid + side*size
                if j < 1 or j+1 >= len(frames):
                    continue
                # Compare both position and movement immediately at the cut.
                error = sum(_distance(small[j+k], old[16+side*size+k][::4, ::4])
                            for k in (-1, 0, 1)) / 3
                if error < 10:
                    options.append((error, size))
            cuts.append(sorted(options)[:2])
        for a, left in cuts[0]:
            for b, right in cuts[1]:
                candidates.append((a+b, mid, left, right))

    best = None
    for mismatch, mid, left, right in sorted(candidates)[:10]:
        l, r = 16-left, 16+right
        take = frames[mid-left+1:mid+right]
        # The weak interval can lack the excursion altogether. Compare with
        # poses within one beat as well as the same instant, never relax cuts.
        if any(_distance(old[i], y) > 20 and
               min(_distance(x, y) for x in old[max(0, i-p):i+p+1]) > 10
               for i, y in enumerate(take, l+1)):
            continue
        # Only two transitions changed; reuse all the other measured flows.
        edges = (original[:l] + [_edge(old[l], take[0])]
                 + interior[mid-left+1:mid+right-1]
                 + [_edge(take[-1], old[r])] + original[r:])
        # Guard the separate handoffs as well as the velocity across t=0.
        joins = [_jerk(edges[i-1], edges[i]) for i in (l, l+1, r-1, r)]
        if (max(joins) > 1.35 * profile.jerk_limit
                or not profile.accepts(rhythm.vectors(edges))):
            continue
        score = mismatch + np.mean(joins) + .5 * max(joins)
        if best is None or score < best[0]:
            best = score, mid, left, right, edges
    if best is None:
        return None, "repair=unmatched"
    _, mid, left, right, edges = best
    patch = {i: body[start+mid+i] for i in range(1-left, right)}
    return patch, f"source={start+mid} interval={1-left}:{right} {_ratios(profile, edges)}"


def _splice(body, bridge, fallback, profile):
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
    ref_edges = _edges(ref) if fallback else original
    baseline = _score(ref_edges)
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
    edges = _edges(proposal)
    score = _score(edges)
    if corrections:
        warped_edges = _edges(warped)
        adjusted = _score(warped_edges)
        if adjusted < score and (profile is None or profile.accepts(rhythm.vectors(warped_edges))):
            score, edges = adjusted, warped_edges
        else:
            corrections.clear()
    report = f"cuts={l}:{r} score={baseline:.3f}->{score:.3f}"
    if profile is not None:
        report += f" bridge({_ratios(profile, edges)})"
        if not profile.accepts(rhythm.vectors(edges)):
            return None, f"rejected=rhythm {report}"
        # A pause can look smoother to a jerk-only score. Allow normal
        # acceleration at a real turnaround, but never excuse a hard cut.
        if not profile.accepts(rhythm.vectors(ref_edges)):
            baseline = max(baseline, 1.45 * profile.jerk_limit)
        if max(_jerk(edges[i-1], edges[i]) for i in (l-1, l, r-1, r)) > 1.5 * profile.jerk_limit:
            return None, f"rejected=join {report}"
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


def _auto_reason(profile, source, body, patch):
    """Return a reason to pay for another WAN pass. Uncertain is not a pass."""
    if profile is None or profile.confidence < .70:
        return "uncertain_period"
    edges = _edges(_window(body, patch))
    motion = rhythm.vectors(edges)
    ratios = profile.windows(motion)
    if (ratios < .75).any() or (ratios > 1.35).any() or not profile.accepts(motion):
        return "rhythm"

    # Check the wrap itself and BOTH ends of any repair (including a cycle
    # copied from the middle). A period average can hide a bad single cut.
    center = len(edges) // 2
    lo = center + min(-profile.period, min(patch, default=0)-1)
    hi = center + max(profile.period, max(patch, default=0))
    if max(_jerk(edges[i-1], edges[i]) for i in range(lo, hi+2)) > 1.20 * profile.jerk_limit:
        return "join"
    limit = np.percentile([error for _, error in source[2]], 95)
    if max(error for _, error in edges[lo:hi+1]) > 1.25 * limit + .5:
        return "appearance"
    return None


def _try_cycle(body, profile, source):
    window = _window(body, {})
    edges = _edges(window)
    if profile.accepts(rhythm.vectors(edges)):
        return None, ""
    repair, info = _recover(body, window, edges, profile, source)
    return repair, f"original({_ratios(profile, edges)}) {info}"


def close_loop(images, bridge=None, *, auto_bridge=None):
    """Return N unique time slots and one temporary RIFE endpoint, never N+1 saved frames."""
    if bridge is not None and auto_bridge is not None:
        raise ValueError("Provide either a generated bridge or a lazy AUTO callback, not both")
    if len(images) < 17 or ((bridge is not None or auto_bridge is not None) and len(images) < 37):
        raise ValueError("Loop too short for nonoverlapping motion context")
    body = images[:-1]
    patch, method = _smooth(body, images[-1])
    profile, source = _reference(body)
    detail = []
    if profile is not None and patch:
        if not profile.accepts(rhythm.vectors(_edges(_window(body, patch)))):
            patch, method = {}, "circular"
            detail.append("smooth_rejected=rhythm")
    # Run the inexpensive cycle repair before sampling only in AUTO. Keep
    # the original fallback for _splice so that a failed gate matches PRO.
    fallback = patch
    cycle_info = ""
    if auto_bridge is not None:
        if profile and method == "circular":
            repair, cycle_info = _try_cycle(body, profile, source)
            if repair is not None:
                method, patch = "cycle", repair
        reason = _auto_reason(profile, source, body, patch)
        if reason:
            detail.append(f"auto=pro reason={reason}")
            bridge = auto_bridge()
        else:
            detail.append("auto=skip")
    if bridge is not None:
        better, reason = _splice(body, bridge, fallback, profile)
        detail.append(reason)
        if better is not None:
            method, patch = "bridge", better
    if profile is not None:
        detail.insert(0, f"period={profile.period} confidence={profile.confidence:.2f}")
        if method == "circular" and auto_bridge is None:
            repair, cycle_info = _try_cycle(body, profile, source)
            if repair is not None:
                method, patch = "cycle", repair
        if cycle_info and method != "bridge":
            detail.append(cycle_info)
    else:
        detail.append("period=none")
    result = images.clone()
    for offset, frame in patch.items():
        result[offset % len(body)].copy_(frame)
    # RIFE(loop=True) uses this only as its last right-hand neighbour and
    # drops it once, even when interpolation is disabled.
    result[-1].copy_(result[0])
    return result, " ".join([f"selected={method}", *detail])
