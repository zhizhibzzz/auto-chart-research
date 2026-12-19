"""Pure finite-state voice-path dynamic programming for protocol 126.

No file I/O, no labels, no timestamps, no case metadata. The only inputs to
the solver are the ordered N and F sequences of pitch pairs.
"""

STATE_COSTS = {"N": 0, "F": 2, "RN": 2, "RF": 4}
METHODS = ("N", "F", "dp_all", "dp_nr", "dp_nf", "dp_notime")
DP_SPECS = {
    "dp_all": (("N", "F", "RN", "RF"), True),
    "dp_nr": (("N", "RN"), True),
    "dp_nf": (("N", "F"), True),
    "dp_notime": (("N", "F", "RN", "RF"), False),
}


def _validate_pair(pair):
    if (not isinstance(pair, (tuple, list))) or len(pair) != 2:
        raise ValueError("pitch pair must have length 2")
    a, b = pair
    if type(a) is not int or type(b) is not int:
        raise ValueError("pitch pair values must be integers")
    return (a, b)


def _validate_sequences(n_seq, f_seq):
    n = tuple(_validate_pair(p) for p in n_seq)
    f = tuple(_validate_pair(p) for p in f_seq)
    if len(n) != len(f):
        raise ValueError("N and F sequences must have equal length")
    return n, f


def reverse_pair(pair):
    a, b = _validate_pair(pair)
    return (b, a)


def frame_options(n_pair, f_pair, state_names):
    """Return sorted (ordered_pair, minimum_state_cost) for one frame."""
    n_pair = _validate_pair(n_pair)
    f_pair = _validate_pair(f_pair)
    pairs = {
        "N": n_pair,
        "F": f_pair,
        "RN": reverse_pair(n_pair),
        "RF": reverse_pair(f_pair),
    }
    best = {}
    for state in state_names:
        if state not in STATE_COSTS:
            raise ValueError("unknown state: %r" % (state,))
        pair = pairs[state]
        cost = STATE_COSTS[state]
        old = best.get(pair)
        if old is None or cost < old:
            best[pair] = cost
    return tuple(sorted(best.items(), key=lambda item: item[0]))


def transition_cost(prev_pair, next_pair):
    p = _validate_pair(prev_pair)
    q = _validate_pair(next_pair)
    return 2 * min(6, abs(q[0] - p[0])) + 2 * min(6, abs(q[1] - p[1]))


def dp_solve(n_seq, f_seq, state_names, use_jump=True):
    """Globally minimize (total_cost, full_ordered_pair_sequence).

    First frame has no transition term. At each frame duplicate ordered pairs
    keep their minimum state cost. Ties are broken by the lexicographically
    smallest complete sequence of ordered pitch pairs.
    """
    n, f = _validate_sequences(n_seq, f_seq)
    if not n:
        return ()
    first_opts = frame_options(n[0], f[0], state_names)
    # endpoint ordered pair -> (minimum cost, lexicographically smallest path)
    current = {pair: (cost, (pair,)) for pair, cost in first_opts}
    for idx in range(1, len(n)):
        opts = frame_options(n[idx], f[idx], state_names)
        nxt = {}
        for prev_pair, (prev_cost, prev_path) in current.items():
            for pair, state_cost in opts:
                total = prev_cost + state_cost
                if use_jump:
                    total += transition_cost(prev_pair, pair)
                path = prev_path + (pair,)
                old = nxt.get(pair)
                if old is None or (total, path) < (old[0], old[1]):
                    nxt[pair] = (total, path)
        current = nxt
    best_cost, best_path = min(current.values(), key=lambda item: (item[0], item[1]))
    return best_path


def solve_method(n_seq, f_seq, method):
    if method == "N":
        n, _ = _validate_sequences(n_seq, f_seq)
        return n
    if method == "F":
        _, f = _validate_sequences(n_seq, f_seq)
        return f
    if method not in DP_SPECS:
        raise ValueError("unknown method: %r" % (method,))
    states, use_jump = DP_SPECS[method]
    return dp_solve(n_seq, f_seq, states, use_jump=use_jump)


def solve_methods(n_seq, f_seq):
    """Solve every fixed method for one anonymous case.

    This is the only solver entry called by the builder. It receives exactly
    the two ordered sequences N and F, never times, labels, names or factors.
    """
    n, f = _validate_sequences(n_seq, f_seq)
    result = {
        "N": n,
        "F": f,
    }
    for method in ("dp_all", "dp_nr", "dp_nf", "dp_notime"):
        result[method] = solve_method(n, f, method)
    if result["dp_notime"] != n:
        raise AssertionError("dp_notime must reproduce N exactly")
    return result
