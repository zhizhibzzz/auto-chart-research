"""Pure evaluation rules for study 118 (no I/O, no chart parsing, no PCM).

Matching, dedupe, phase/block strata and aggregation mirror study 102 exactly.
Generic feature names let the same code verify the study-102 baseline and
score the study-118 pure-mix features and privileged diagnostics separately.
"""
from __future__ import annotations

import hashlib
import math
from fractions import Fraction

import numpy as np

MATCH_THRESHOLD_MS = 25.0
PHASE_BINS = (0, 1, 2)
SCOPES = ("SM5", "FoF", "Sectoid", "Muldjord", "ALL")

MAIN_FEATURES = (
    "start_score",
    "end_score",
    "activity_sum",
    "ctrl_flux_sum",
    "ctrl_rms",
)
MAIN_SHORT = {
    "start_score": "start",
    "end_score": "end",
    "activity_sum": "activity",
    "ctrl_flux_sum": "ctrl_flux_sum",
    "ctrl_rms": "ctrl_rms",
}
FEATURES_102 = (
    "main_recurrence",
    "ctrl_35beat",
    "ctrl_flux_sum",
    "ctrl_rms",
)
SHORT_102 = {
    "main_recurrence": "main",
    "ctrl_35beat": "ctrl_35beat",
    "ctrl_flux_sum": "ctrl_flux_sum",
    "ctrl_rms": "ctrl_rms",
}
PRIVILEGED_FEATURES = ("gap", "gap_neg")
PRIVILEGED_SHORT = {"gap": "gap", "gap_neg": "gap_neg"}


def norm_zero(value):
    if value is None:
        return None
    v = float(value)
    return 0.0 if v == 0.0 else v


def _json_float(v):
    if v is None:
        return None
    v = float(v)
    if not math.isfinite(v):
        raise ValueError(f"non-finite float: {v}")
    return 0.0 if v == 0.0 else v


def series_sha(times) -> str:
    payload = "\n".join(format(float(t), ".17g") for t in times).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def dedupe_tiers(raw_tiers: list[dict]) -> tuple[list[dict], list[dict]]:
    """Deduplicate raw tiers in given (ascending difficulty) order, keep first."""
    series_list: list[dict] = []
    tier_rows: list[dict] = []
    by_times: dict[tuple[float, ...], dict] = {}
    for raw_index, entry in enumerate(raw_tiers):
        times = tuple(float(t) for t in entry["times"])
        if not times:
            raise ValueError(f"Empty chart series for tier {entry['tier']}")
        if any(not math.isfinite(t) for t in times):
            raise ValueError(f"Non-finite chart time for tier {entry['tier']}")
        if any(a > b for a, b in zip(times, times[1:])):
            raise ValueError(f"Unsorted chart times for tier {entry['tier']}")
        if times in by_times:
            ser = by_times[times]
            ser["tiers"].append(entry["tier"])
            tier_rows.append(
                {
                    "raw_index": raw_index,
                    "tier": entry["tier"],
                    "tier_base": entry.get("tier_base", ""),
                    "series_id": ser["series_id"],
                    "is_duplicate": 1,
                    "duplicate_of_tier": ser["canonical_tier"],
                    "series_hash": ser["series_hash"],
                    "n_events": len(times),
                }
            )
        else:
            ser = {
                "series_id": f"s{len(series_list) + 1}",
                "canonical_tier": entry["tier"],
                "tiers": [entry["tier"]],
                "times": times,
                "series_hash": series_sha(times),
                "n_events": len(times),
            }
            by_times[times] = ser
            series_list.append(ser)
            tier_rows.append(
                {
                    "raw_index": raw_index,
                    "tier": entry["tier"],
                    "tier_base": entry.get("tier_base", ""),
                    "series_id": ser["series_id"],
                    "is_duplicate": 0,
                    "duplicate_of_tier": "",
                    "series_hash": ser["series_hash"],
                    "n_events": len(times),
                }
            )
    return series_list, tier_rows


def adjacent_unique_pairs(series_list: list[dict]) -> list[dict]:
    pairs = []
    for k in range(len(series_list) - 1):
        low = series_list[k]
        high = series_list[k + 1]
        pairs.append(
            {
                "pair_index": k,
                "low_series_id": low["series_id"],
                "high_series_id": high["series_id"],
                "low_tier": low["canonical_tier"],
                "high_tier": high["canonical_tier"],
                "low_series": low,
                "high_series": high,
            }
        )
    return pairs


def match_points(high_times, low_times, threshold_ms: float = MATCH_THRESHOLD_MS) -> dict:
    """One-to-one matching: max pairs, min total |diff|, fixed tie rule.

    Allowed edges: |H_i-L_j| <= threshold_ms. Exact dyadic scaling of float
    times makes threshold and total-cost comparisons exact. Non-crossing DP
    over sorted sequences is sufficient. At each state ties prefer:
    match(i,j) > skip H_i > skip L_j.
    """
    H = [float(t) for t in high_times]
    L = [float(t) for t in low_times]
    if any(not math.isfinite(t) for t in H + L):
        raise ValueError("non-finite time in matching")
    if not (math.isfinite(threshold_ms) and threshold_ms >= 0.0):
        raise ValueError("bad match threshold")
    n, m = len(H), len(L)
    if n == 0 or m == 0:
        return {
            "labels": [False] * n,
            "pairs": [],
            "n_high": n,
            "n_low": m,
            "n_common": 0,
            "n_high_only": n,
            "n_low_only": m,
            "max_pairs": 0,
            "total_abs_diff_ms": 0.0,
        }
    scale = 1
    ratios = []
    for t in H + L:
        num, den = t.as_integer_ratio()
        ratios.append((num, den))
        if den > scale:
            scale = den
    H_int = []
    L_int = []
    idx = 0
    for _ in range(n):
        num, den = ratios[idx]
        idx += 1
        if scale % den != 0:
            raise ValueError("unexpected non-dyadic denominator")
        H_int.append(num * (scale // den))
    for _ in range(m):
        num, den = ratios[idx]
        idx += 1
        if scale % den != 0:
            raise ValueError("unexpected non-dyadic denominator")
        L_int.append(num * (scale // den))
    t_num, t_den = float(threshold_ms).as_integer_ratio()

    next_c = [0] * (m + 1)
    next_k = [0] * (m + 1)
    choices: list[bytearray] = [bytearray(m) for _ in range(n)]
    for i in range(n - 1, -1, -1):
        cur_c = [0] * (m + 1)
        cur_k = [0] * (m + 1)
        cho = choices[i]
        hi = H_int[i]
        for j in range(m - 1, -1, -1):
            best_c = next_c[j]
            best_k = next_k[j]
            best_ch = 1
            c2 = cur_c[j + 1]
            k2 = cur_k[j + 1]
            if c2 > best_c or (c2 == best_c and k2 < best_k):
                best_c = c2
                best_k = k2
                best_ch = 2
            ad = hi - L_int[j]
            if ad < 0:
                ad = -ad
            if ad * t_den <= t_num * scale:
                c3 = next_c[j + 1] + 1
                k3 = next_k[j + 1] + ad
                if c3 > best_c or (c3 == best_c and k3 <= best_k):
                    best_c = c3
                    best_k = k3
                    best_ch = 0
            cur_c[j] = best_c
            cur_k[j] = best_k
            cho[j] = best_ch
        next_c = cur_c
        next_k = cur_k
    max_pairs = next_c[0]
    total_cost_int = next_k[0]
    labels = [False] * n
    pairs = []
    i = j = 0
    while i < n and j < m:
        ch = choices[i][j]
        if ch == 0:
            labels[i] = True
            pairs.append((i, j, abs(H[i] - L[j])))
            i += 1
            j += 1
        elif ch == 1:
            i += 1
        else:
            j += 1
    if len(pairs) != max_pairs:
        raise AssertionError("matching reconstruction count mismatch")
    total_ms = float(Fraction(total_cost_int, scale))
    return {
        "labels": labels,
        "pairs": pairs,
        "n_high": n,
        "n_low": m,
        "n_common": int(max_pairs),
        "n_high_only": int(n - max_pairs),
        "n_low_only": int(m - max_pairs),
        "max_pairs": int(max_pairs),
        "total_abs_diff_ms": _json_float(total_ms),
    }


def match_summary(high_times, low_times, threshold_ms: float = MATCH_THRESHOLD_MS) -> dict:
    res = match_points(high_times, low_times, threshold_ms)
    common = res["n_common"]
    high_only = res["n_high_only"]
    low_only = res["n_low_only"]
    n_low = res["n_low"]
    n_high = res["n_high"]
    union = common + high_only + low_only

    def ratio(a, b):
        return None if b == 0 else _json_float(a / b)

    res["ratios"] = {
        "common_over_low": ratio(common, n_low),
        "common_over_high": ratio(common, n_high),
        "high_only_over_high": ratio(high_only, n_high),
        "low_only_over_low": ratio(low_only, n_low),
        "common_over_union": ratio(common, union),
        "high_only_over_union": ratio(high_only, union),
        "low_only_over_union": ratio(low_only, union),
    }
    res["union"] = int(union)
    res["mean_abs_diff_ms"] = (
        None if common == 0 else _json_float(res["total_abs_diff_ms"] / common)
    )
    return res


def n_blocks_8s(n_samples: int, rate: int) -> int:
    if n_samples <= 0 or rate <= 0:
        raise ValueError("bad samples/rate")
    return int((int(n_samples) + 8 * int(rate) - 1) // (8 * int(rate)))


def block_index(t_ms: float) -> int:
    t = float(t_ms)
    if not math.isfinite(t) or t < 0.0:
        raise ValueError("invalid time for 8s block")
    return int(math.floor(t / 8000.0))


def beat_distance_ratio(t_ms: float, phase_ms: float, period_ms: float) -> float:
    if not (math.isfinite(period_ms) and period_ms > 0.0):
        raise ValueError("period_ms must be positive finite")
    t = float(t_ms)
    phase = float(phase_ms)
    period = float(period_ms)
    delta = ((t - phase + period / 2.0) % period) - period / 2.0
    rho = abs(delta) / period
    if rho > 0.5:
        rho = 0.5
    if rho < 0.0:
        rho = 0.0
    return float(rho)


def phase_bin(t_ms: float, phase_ms: float, period_ms: float) -> int:
    rho = beat_distance_ratio(t_ms, phase_ms, period_ms)
    if rho < 0.125:
        return 0
    if rho < 0.375:
        return 1
    return 2


def auc_counts(retained, unretained) -> dict | None:
    r = np.asarray(retained, dtype=np.float64)
    u = np.asarray(unretained, dtype=np.float64)
    if r.size == 0 or u.size == 0:
        return None
    if not (np.isfinite(r).all() and np.isfinite(u).all()):
        raise ValueError("non-finite feature value")
    wins = int(np.sum(r[:, None] > u[None, :]))
    ties = int(np.sum(r[:, None] == u[None, :]))
    total = int(r.size * u.size)
    losses = total - wins - ties
    score = (wins + 0.5 * ties) / float(total)
    return {
        "score": 0.0 if score == 0.0 else float(score),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "n_comparisons": total,
        "n_retained": int(r.size),
        "n_unretained": int(u.size),
    }


def mean_or_none(values) -> float | None:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None
    if any(not math.isfinite(v) for v in vals):
        raise ValueError("non-finite value in mean")
    v = math.fsum(vals) / len(vals)
    return 0.0 if v == 0.0 else float(v)


def pair_feature_score_from_strata(
    rows: list[dict],
    score_col: str,
    status_col: str = "status",
    status_value: str = "evaluable",
) -> float | None:
    """Equal-weight mean over valid/evaluable strata only (no imputation)."""
    vals = [
        r[score_col]
        for r in rows
        if r.get(status_col) == status_value and r.get(score_col) is not None
    ]
    return mean_or_none(vals)


def scope_pred(scope: str, meta: dict) -> bool:
    if scope == "SM5":
        return meta["group"] == "SM5"
    if scope == "FoF":
        return meta["group"] == "FoF"
    if scope == "Sectoid":
        return meta["author"] == "Sectoid"
    if scope == "Muldjord":
        return meta["author"] == "Muldjord"
    if scope == "ALL":
        return True
    raise ValueError(scope)


def aggregate_hierarchy_generic(
    song_meta: dict,
    pair_scores: dict,
    features,
) -> dict:
    """Aggregate pair->song->scope with equal weights and no imputation.

    song_meta: {song: {group, author}}
    pair_scores: {song: {pair_key: {feature: float|None}}}
    """
    out = {}
    for feature in features:
        song_scores = {}
        for song in sorted(song_meta):
            per_pair = pair_scores.get(song, {})
            vals = []
            for key in sorted(per_pair):
                v = per_pair[key].get(feature)
                if v is not None:
                    vals.append(v)
            song_scores[song] = mean_or_none(vals)
        scopes = {}
        for scope in SCOPES:
            scope_songs = sorted(
                s for s in song_meta if scope_pred(scope, song_meta[s])
            )
            eval_songs = [s for s in scope_songs if song_scores[s] is not None]
            scopes[scope] = {
                "value": mean_or_none([song_scores[s] for s in eval_songs]),
                "n_songs_total": len(scope_songs),
                "n_evaluable_songs": len(eval_songs),
                "evaluable_songs": eval_songs,
            }
        out[feature] = {
            "song_scores": song_scores,
            "scopes": scopes,
        }
    return out


def evaluate_verdict_generic(
    group_results: dict,
    main_feature: str,
    controls: tuple[str, ...],
    main_label: str,
    control_labels: tuple[str, ...],
    all_features,
    main_layer_desc: str,
    shifts_desc: str,
    extra_rules: dict | None = None,
) -> dict:
    """Apply pre-registered evidence and support criteria (generic names)."""
    if len(controls) != len(control_labels):
        raise ValueError("controls/control_labels length mismatch")
    criteria = {}
    groups_detail = {}
    for g in ("SM5", "FoF"):
        info = group_results[g]
        values = info["values"]
        song_main = info["song_main"]
        strata_counts = info["evaluable_strata_by_song"]
        multi = list(info["multi_tier_songs"])
        all_songs = list(info["all_songs"])
        main_val = values.get(main_feature)
        eval_songs = [
            s for s in sorted(all_songs) if song_main.get(s) is not None
        ]
        n_eval = len(eval_songs)
        n_gt = sum(1 for s in eval_songs if float(song_main[s]) > 0.5)
        n_ge10 = sum(
            1 for s in sorted(all_songs) if int(strata_counts.get(s, 0)) >= 10
        )
        all_multi_eval = all(int(strata_counts.get(s, 0)) >= 1 for s in multi)
        at_least_3_ge10 = n_ge10 >= 3
        group_evidence = bool(at_least_3_ge10 and all_multi_eval)
        main_gt_half = main_val is not None and main_val > 0.5
        gt_ctrl = {}
        for ctrl, label in zip(controls, control_labels):
            cval = values.get(ctrl)
            gt_ctrl[label] = bool(
                main_val is not None and cval is not None and main_val > cval
            )
        majority = n_eval > 0 and n_gt * 2 > n_eval
        support_group = bool(
            main_gt_half and all(gt_ctrl.values()) and majority
        )
        prefix = g
        criteria[f"{prefix}_at_least_3_songs_ge_10_evaluable_strata"] = at_least_3_ge10
        criteria[f"{prefix}_all_multi_tier_songs_have_evaluable_strata"] = all_multi_eval
        criteria[f"{prefix}_evidence_sufficient"] = group_evidence
        criteria[f"{prefix}_{main_label}_gt_0.5"] = main_gt_half
        for ctrl, label in zip(controls, control_labels):
            criteria[f"{prefix}_{main_label}_gt_{label}"] = gt_ctrl[label]
        criteria[f"{prefix}_strict_majority_evaluable_songs_gt_0.5"] = majority
        criteria[f"{prefix}_support_criteria_met"] = support_group
        differences = {}
        for ctrl, label in zip(controls, control_labels):
            cval = values.get(ctrl)
            differences[f"{main_label}_minus_{label}"] = (
                None
                if main_val is None or cval is None
                else _json_float(main_val - cval)
            )
        groups_detail[g] = {
            "scope": g,
            "n_songs_total": len(all_songs),
            "multi_tier_songs": multi,
            "n_multi_tier_songs": len(multi),
            "n_evaluable_songs": n_eval,
            "evaluable_songs": eval_songs,
            "n_songs_with_ge_10_evaluable_strata": n_ge10,
            "evaluable_strata_by_song": {
                s: int(strata_counts.get(s, 0)) for s in sorted(all_songs)
            },
            "values": {f: values.get(f) for f in all_features},
            "differences": differences,
            "n_evaluable_songs_gt_0.5": n_gt,
            "evidence_sufficient": group_evidence,
            "support_criteria_met": support_group,
            "song_main": {s: song_main.get(s) for s in sorted(all_songs)},
        }
    evidence_sufficient = bool(
        groups_detail["SM5"]["evidence_sufficient"]
        and groups_detail["FoF"]["evidence_sufficient"]
    )
    all_support = bool(
        groups_detail["SM5"]["support_criteria_met"]
        and groups_detail["FoF"]["support_criteria_met"]
    )
    supported = bool(evidence_sufficient and all_support)
    if not evidence_sufficient:
        status = "证据不足"
    elif supported:
        status = "支持"
    else:
        status = "不支持"
    criteria["all_songs_evidence_sufficient"] = evidence_sufficient
    criteria["all_groups_support_criteria_met"] = all_support
    criteria["supported"] = supported
    rules = {
        "match_threshold_ms": MATCH_THRESHOLD_MS,
        "ties": "within-stratum retained vs unretained: higher=1, equal=0.5, lower=0",
        "weights": "strata equal in tier pair; tier pairs equal in song; songs equal in scope; no imputation",
        "evidence": "per group: >=3 songs with >=10 evaluable strata AND all multi-tier songs have >=1 evaluable stratum",
        "support": (
            f"evidence sufficient AND both groups {main_label}>0.5 AND each group "
            f"{main_label}>each control ({','.join(control_labels)}) AND each group "
            f">half evaluable songs {main_label}>0.5"
        ),
        "main_layer": main_layer_desc,
        "snapping_and_shifts": shifts_desc,
        "phase_bins": "[0,1/8), [1/8,3/8), [3/8,1/2] of period distance to nearest pulse beat",
    }
    if extra_rules:
        rules.update(extra_rules)
    return {
        "status": status,
        "supported": supported,
        "evidence_sufficient": evidence_sufficient,
        "criteria": criteria,
        "groups": groups_detail,
        "rules": rules,
    }
