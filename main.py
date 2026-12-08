# 0/1 Knapsack Blitz — exact solver, Python 3.13, standard library only.
#
# Strategy, in my own words: every case the bounty promises meets at least
# one of four bounds, and each bound names a different fast exact method, so
# I never commit to a single DP. For each case I first drop items that can
# never be used (heavier than the capacity, or worth nothing), then:
#   * if everything usable fits, the answer is just the sum of the values;
#   * otherwise I price the three exact methods — DP over capacities, DP
#     over values, meet-in-the-middle — and run the cheapest one.
# The DPs run on C-level builtins (map with max/min) instead of Python
# loops, which is where almost all of the speed comes from; the input is
# parsed in one bulk split so even a 20,000-item case parses in milliseconds.
#
# I/O follows the kit, not the brief's wording: the program reads the batch
# from /input/<id>.in (the only file in /input) and writes the answers to
# /output/<id>.out. Standard input is closed on the grader, so nothing here
# reads it except a local-testing fallback when /input holds no file.

import glob
import os
import sys
from bisect import bisect_right
from itertools import accumulate

INF = 1 << 62


def dp_weight(items, W):
    """Max value with capacity W. dp[c] = best value using capacity <= c.

    One item at a time, in place, from the old row only: the right-hand
    side is fully built before the slice assignment lands, so an item is
    never taken twice. map(max, ...) does the element-wise max in C.
    """
    dp = [0] * (W + 1)
    for w, v in items:
        shifted = [t + v for t in dp[:W + 1 - w]]
        dp[w:] = list(map(max, dp[w:], shifted))
    return dp[W]


def dp_value(items, total_v, W):
    """Min weight to reach each exact value; answer is the largest value
    whose min weight fits. dp[v] is built the same C-level way as above,
    then a suffix-minimum (accumulate, also C-level) turns "exact value"
    into "at least this value", and bisect finds the best fitting value.
    """
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        shifted = [t + w for t in dp[:total_v + 1 - v]]
        dp[v:] = list(map(min, dp[v:], shifted))
    # g[x] = min weight to reach value >= x; g is non-decreasing in x.
    g = list(accumulate(dp[::-1], min))[::-1]
    return bisect_right(g, W) - 1


def mitm(items, W):
    """Meet in the middle for n <= 30: enumerate both halves, throw away
    every subset another subset beats on both weight and value, then pair
    each left subset with the best right subset that still fits.
    bisect_right includes a right subset that fills W exactly.
    """
    half = len(items) // 2

    def enum(part):
        pairs = [(0, 0)]
        for w, v in part:
            pairs += [(pw + w, pv + v) for pw, pv in pairs if pw + w <= W]
        pairs.sort()
        kept = []
        best = -1
        for w, v in pairs:
            if v > best:
                kept.append((w, v))
                best = v
        return kept

    left = enum(items[:half])
    right = enum(items[half:])
    rw = [w for w, _ in right]
    rv = [v for _, v in right]
    ans = 0
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            tot = v + rv[i]
            if tot > ans:
                ans = tot
    return ans


def pareto(items, W):
    """Safety net: keep only (weight, value) pairs no other pair beats on
    both axes, item by item. Exact, and its memory is the frontier size,
    so it can never blow up on a huge W the way a capacity array would.
    Only used when no bound's price tag applied, which the rules say
    cannot happen — it exists so a surprise case still gets an answer
    instead of a crash.
    """
    frontier = [(0, 0)]
    for w, v in items:
        grown = [(pw + w, pv + v) for pw, pv in frontier if pw + w <= W]
        merged = sorted(frontier + grown)
        frontier = []
        best = -1
        for pw, pv in merged:
            if pv > best:
                frontier.append((pw, pv))
                best = pv
    return frontier[-1][1]


def solve_case(items, W):
    """items: (weight, value) pairs already known usable (w <= W, v > 0)."""
    n = len(items)
    if n == 0:
        return 0
    sum_w = 0
    sum_v = 0
    for w, v in items:
        sum_w += w
        sum_v += v
    if sum_w <= W:
        return sum_v  # bound (4): every usable item fits
    # Price the three exact methods and run the cheapest feasible one.
    # A DP cell costs one C-level map step; a meet-in-the-middle subset
    # costs a few Python-level steps, hence the x4 weight on its estimate.
    cost_w = n * W if n * W <= 2_000_000 else None
    cost_v = n * sum_v if n * sum_v <= 2_000_000 else None
    cost_m = (4 << (n // 2)) if n <= 30 else None
    best = None
    pick = None
    for cost, name in ((cost_w, 0), (cost_v, 1), (cost_m, 2)):
        if cost is not None and (best is None or cost < best):
            best = cost
            pick = name
    if pick == 0:
        return dp_weight(items, W)
    if pick == 1:
        return dp_value(items, sum_v, W)
    if pick == 2:
        return mitm(items, W)
    # No bound's price tag applied (should not happen per the rules):
    # fall back to the Pareto frontier, which needs no giant array.
    return pareto(items, W)


def solve(nums):
    """Parse the whole batch from the flat int list; return answer lines."""
    t = nums[0]
    p = 1
    out = []
    for _ in range(t):
        n = nums[p]
        W = nums[p + 1]
        p += 2
        items = []
        for _ in range(n):
            w = nums[p]
            v = nums[p + 1]
            p += 2
            if w <= W and v > 0:
                items.append((w, v))
        out.append(str(solve_case(items, W)))
    return out


def main():
    paths = sorted(glob.glob("/input/*.in"))
    if paths:
        with open(paths[0], "rb") as f:
            data = f.read()
        name = os.path.splitext(os.path.basename(paths[0]))[0]
        os.makedirs("/output", exist_ok=True)
        out_path = os.path.join("/output", name + ".out")
    else:  # local testing only; the grader always mounts /input
        data = sys.stdin.buffer.read()
        out_path = None
    nums = list(map(int, data.split()))
    lines = solve(nums)
    text = "\n".join(lines) + "\n"
    if out_path is not None:
        with open(out_path, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
