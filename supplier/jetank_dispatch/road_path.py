"""Select one coherent path through the road bands (near to far)."""
from itertools import product


def select_straight_path(bands, previous):
    # Independent per-band tracking can combine a floor artifact with a branch.
    # Compare complete paths; prefer the continuation with the least bending.
    active = [(i, b) for i, b in enumerate(bands) if b['blobs']]
    if not active:
        return [None] * len(bands)
    choices = [sorted(b['blobs'], key=lambda p: abs(p['x']))[:8]
               for _, b in active]
    near_index = active[0][0]
    prior = previous[near_index] if near_index < len(previous) else None
    if prior is not None and len(choices[0]) > 1:
        continuous = [p for p in choices[0] if abs(p['x']-prior) <= .25]
        if continuous:
            choices[0] = continuous
    def score(path):
        xs = [p['x'] for p in path]
        ys = [(b['y0'] + b['y1']) / 2.0 for _, b in active]
        scale = max(1.0, max(ys) - min(ys))
        slopes = [(xs[j+1] - xs[j]) * scale / max(1.0, ys[j]-ys[j+1])
                  for j in range(len(xs)-1)]
        bending = sum(abs(slopes[j+1]-slopes[j]) for j in range(len(slopes)-1))
        heading = sum(abs(s) for s in slopes)
        near_index = active[0][0]
        prior = previous[near_index] if near_index < len(previous) else None
        continuity = abs(xs[0]-prior) if prior is not None else abs(xs[0])
        return 2.0*bending + .5*heading + .2*abs(xs[0]) + .15*continuity
    best = min(product(*choices), key=score)
    result = [None] * len(bands)
    for (i, _), blob in zip(active, best):
        result[i] = blob['x']
    return result


def limit_steer(requested, previous, speed, dt, rate=.8):
    """Forward road following: no wheel reversal and bounded turn changes."""
    bound = max(0.0, speed) * .85
    target = max(-bound, min(bound, requested))
    step = rate * max(0.0, min(.1, dt))
    value = max(previous-step, min(previous+step, target))
    return max(-bound, min(bound, value))
