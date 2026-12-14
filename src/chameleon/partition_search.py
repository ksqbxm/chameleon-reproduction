"""Exact balanced stage selection for a heterogeneous FIFO 1F1B pipeline."""
from math import isfinite
from typing import NamedTuple

from .estimators import estimate_pipeline_time


class _Slice(NamedTuple):
    used: int
    start: int
    end: int
    forward: int
    backward: int
    lower: int


def _stage_bound(warmup, forward, backward, prefix, suffix, batch):
    """Relax the schedule to one stage and the minimum round trip through its suffix."""
    warmup = min(warmup, batch)
    end = forward * warmup
    ready = [(j + 1) * forward + suffix for j in range(warmup)]
    for j in range(batch):
        if j + warmup < batch:
            end += forward
            ready.append(end + suffix)
        end = max(end, ready[j]) + backward
    return prefix + end


def pipeline_duration(forward, backward, batch):
    """Eq. 11 without a per-operation trace. Slot j pairs F[j+warmup] with B[j]."""
    pp = len(forward)
    f, b = [0] * pp, [0] * pp
    for j in range(1-pp, batch):
        # Reverse order preserves the preceding stage's *previous* slot for F,
        # and consumes the next stage's *current* slot for B.
        for i in range(min(pp-1, j+pp-1), -1, -1):
            has_forward = j+pp-1-i < batch
            if has_forward:
                f[i] = max(f[i] if j <= 0 else b[i], f[i-1] if i else 0) + forward[i]
            if j >= 0:
                b[i] = max(f[i] if has_forward else b[i], b[i+1] if i+1 < pp else 0) + backward[i]
    return b[0]


def best_split(order, blocks, pp, batch, durations, fits, limit=float("inf")):
    """A path through (stage, extras used) selects one contiguous slice per stage.

    Minimize a necessary stage-time bound first. If that does not certify the
    result, use critical paths from the canonical schedule to eliminate choices.
    All bounds use integer ticks so equal paths can be pruned exactly.
    """
    # Binary floating-point denominators are powers of two, so the largest is a common scale.
    ratios = [[t.as_integer_ratio() for t in pair] for pair in durations]
    scale = max(d for pair in ratios for _, d in pair)
    durations = [(f * (scale // df), b * (scale // db)) for ((f, df), (b, db)) in ratios]
    if isfinite(limit):
        n, d = limit.as_integer_ratio()
        limit = -(-n * scale // d)  # integer times strictly below the given cutoff
    base, remainder = divmod(blocks, pp)
    edges = {}
    prefix = [0]
    for f, b in durations:
        prefix.append(prefix[-1] + f + b)
    for i in range(pp):
        for used in range(max(0, remainder - (pp - i)), min(i, remainder) + 1):
            start = 0 if i == 0 else 1 + i * base + used
            choices = []
            for extra in (0, 1):
                left = remainder - used - extra
                if not 0 <= left <= pp - i - 1:
                    continue
                end = len(order) if i == pp - 1 else 1 + (i + 1) * base + used + extra
                if start == end or not fits(i, base + extra):
                    continue
                f, b = map(sum, zip(*durations[start:end]))
                bound = _stage_bound(pp-i-1, f, b, prefix[start], prefix[-1] - prefix[end], batch)
                if bound < limit:
                    choices.append(_Slice(used + extra, start, end, f, b, bound))
            edges[i, used] = choices

    # A node only needs the cheapest attainable bottleneck in its suffix.
    suffix = {(pp, remainder): (0, ())}
    for (i, used), choices in reversed(edges.items()):
        best = (float("inf"), ())
        for edge in choices:
            tail, path = suffix[i + 1, edge.used]
            bound = max(edge.lower, tail)
            if bound < best[0]:
                best = bound, (edge, *path)
        suffix[i, used] = best
    lower, path = suffix[0, 0]
    if not path:
        return None

    def evaluate(path):
        return estimate_pipeline_time(tuple(e.forward for e in path), tuple(e.backward for e in path), batch)

    best = pipeline_duration(tuple(e.forward for e in path), tuple(e.backward for e in path), batch)
    chosen = path
    upper = min(limit, best)
    cuts = []
    while lower < upper:
        estimate = evaluate(path)
        cuts.append(_critical_path(estimate.trace, pp))
        path = _find_improvement(edges, pp, upper, cuts)
        if not path:
            break
        value = pipeline_duration(tuple(e.forward for e in path), tuple(e.backward for e in path), batch)
        if value < best:
            best, chosen = value, path
            upper = min(limit, best)
    if best >= limit:
        return None
    return best / scale, tuple(order[e.start:e.end] for e in chosen)


def _critical_path(trace, pp):
    ops = {(r["pipeline"], r["stage"], r["micro_batch"], r["kind"]): r for r in trace}
    row = max(trace, key=lambda r: r["end_s"])
    weights = [[0, 0] for _ in range(pp)]
    while True:
        weights[row["stage"]][row["kind"] == "backward"] += 1
        if not row["dependencies"]:
            return weights
        row = max((ops[key] for key in row["dependencies"]), key=lambda r: r["end_s"])


def _find_improvement(edges, pp, upper, cuts):
    """Find a path satisfying every necessary strict bound, or prove none exists.

    For each critical path, a reverse pass computes its cheapest possible
    suffix. At a shared node discard prefixes dominated on every path cost.
    """
    zeros = (0,) * len(cuts)
    suffix = {}
    options = {}
    for (i, u), choices in reversed(edges.items()):
        viable = []
        for e in choices:
            if e.lower >= upper:
                continue
            tail = zeros if i + 1 == pp else suffix.get((i + 1, e.used))
            if tail is not None:
                cost = tuple(c[i][0] * e.forward + c[i][1] * e.backward for c in cuts)
                bound = tuple(a + b for a, b in zip(cost, tail))
                viable.append((e, cost, bound))
        if viable:
            suffix[i, u] = tuple(map(min, zip(*(b for _, _, b in viable))))
            options[i, u] = viable
    labels = {}

    def visit(i, u, prefix):
        if i == pp:
            return ()
        if (i, u) not in options:
            return None
        seen = labels.setdefault((i, u), [])
        if any(all(a <= b for a, b in zip(old, prefix)) for old in seen):
            return None
        seen[:] = [old for old in seen if not all(a <= b for a, b in zip(prefix, old))]
        seen.append(prefix)
        for e, cost, bound in sorted(options[i, u], key=lambda opt: max(a + b for a, b in zip(prefix, opt[2]))):
            if all(a + b < upper for a, b in zip(prefix, bound)):
                path = visit(i + 1, e.used, tuple(a + b for a, b in zip(prefix, cost)))
                if path is not None:
                    return (e, *path)
        return None

    return visit(0, 0, zeros)
