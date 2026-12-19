"""Exhaustive 10 ms grid circular-shift null for the paired hit audit.

The saved validation paths and unique flux reference sets are reused from
paired_hits/guitar_teacher. Offsets are shared by every method and reference
group. Results are descriptive negative controls, not significance tests.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

from guitar_teacher import METHODS, references
from onsets import matches
from paired_hits import (GROUPS, TITLE, TOL_MS, UNIQUE_GAP_MS,
                         circular_shift, load_paths)
from sectoid import songs

GRID_MS = 10
MARGIN_MS = 5000
MIN_RING_GAP_MS = 50.0
SAMPLE_CHECKS = 7
FIELDS = ('method', 'reference_group', 'hits', 'offsets',
          'mean', 'p05', 'p95')


def grid_length_ms(duration_ms):
    """Round a real duration up to the next whole 10 ms grid boundary."""
    duration_ms = float(duration_ms)
    if not np.isfinite(duration_ms) or duration_ms <= 0:
        raise ValueError('Expected positive finite duration')
    return int(math.ceil(duration_ms / GRID_MS) * GRID_MS)


def grid_offsets(length_ms, margin_ms=MARGIN_MS, step_ms=GRID_MS):
    """Return every inclusive shift from margin to length-margin on the grid."""
    if (not isinstance(length_ms, (int, np.integer))
            or not isinstance(margin_ms, (int, np.integer))
            or not isinstance(step_ms, (int, np.integer))):
        raise ValueError('Expected integer grid parameters')
    if length_ms <= 0 or margin_ms < 0 or step_ms <= 0:
        raise ValueError('Expected positive length and step and nonnegative margin')
    if length_ms % step_ms:
        raise ValueError(f'Length must be a multiple of {step_ms} ms')
    if margin_ms % step_ms:
        raise ValueError(f'Margin must be a multiple of {step_ms} ms')
    if length_ms <= 2 * margin_ms:
        raise ValueError('Duration is too short for the null offset range')
    start = int(margin_ms)
    stop = int(length_ms - margin_ms)
    count = (stop - start) // step_ms + 1
    offsets = start + step_ms * np.arange(count, dtype=np.int64)
    if offsets[-1] > stop:
        raise AssertionError('Grid offset exceeded closed upper bound')
    return offsets


def validate_ring_points(points, name, length_ms, min_gap=MIN_RING_GAP_MS):
    """Validate sorted ring points with strict linear and wrap gaps above min_gap."""
    length = float(length_ms)
    if not np.isfinite(length) or length <= 0:
        raise ValueError('Expected positive finite ring length')
    values = np.asarray(points, dtype=float)
    if values.ndim != 1:
        raise ValueError(f'{name}: expected one-dimensional points')
    if not len(values):
        return values
    if not np.all(np.isfinite(values)):
        raise ValueError(f'{name}: non-finite point')
    if np.any(values < 0) or np.any(values >= length):
        raise ValueError(f'{name}: points must lie in [0, {length:g})')
    if len(values) > 1:
        if np.any(np.diff(values) <= float(min_gap)):
            raise ValueError(f'{name}: linear gaps must be > {min_gap:g} ms')
        wrap = values[0] + length - values[-1]
        if wrap <= float(min_gap):
            raise ValueError(f'{name}: wrap gap must be > {min_gap:g} ms')
    return values


def shift_on_grid(times, offset, length_ms):
    """Circular-shift times by a whole grid step, preserving mod-10 residues."""
    length = float(length_ms)
    offset_value = float(offset)
    if not np.isfinite(length) or length <= 0:
        raise ValueError('Expected positive finite length')
    if not np.isfinite(offset_value):
        raise ValueError('Expected finite offset')
    if int(length) != length or int(length) % GRID_MS:
        raise ValueError(f'Length must be a multiple of {GRID_MS} ms')
    if int(offset_value) != offset_value or int(offset_value) % GRID_MS:
        raise ValueError(f'Offset must be a multiple of {GRID_MS} ms')
    times = np.asarray(times, dtype=float)
    shifted = circular_shift(times, offset_value, length)
    if len(times):
        before = np.sort(np.mod(times, GRID_MS))
        after = np.sort(np.mod(shifted, GRID_MS))
        if not np.allclose(before, after, rtol=0.0, atol=1e-9):
            raise AssertionError('Circular shift changed modulo-10 residues')
    return shifted


def grid_hit_counts(full, reference, length_ms, offsets, tol=TOL_MS):
    """Count pairs within closed +/-tol at each offset using sorted differences."""
    length = float(length_ms)
    if (not np.isfinite(length) or length <= 0
            or int(length) != length or int(length) % GRID_MS):
        raise ValueError(f'Length must be a positive multiple of {GRID_MS} ms')
    tol = float(tol)
    if not np.isfinite(tol) or tol < 0:
        raise ValueError('Expected nonnegative finite tolerance')
    offsets = np.asarray(offsets, dtype=float)
    if offsets.ndim != 1:
        raise ValueError('Expected one-dimensional offsets')
    if not np.all(np.isfinite(offsets)):
        raise ValueError('Non-finite offset')
    if len(offsets) and (np.any(offsets < tol)
                         or np.any(offsets > length - tol)):
        raise ValueError('Offset tolerance window must stay inside the ring')

    full = validate_ring_points(full, 'full', length)
    reference = validate_ring_points(reference, 'reference', length)
    # d holds every circular ref-minus-prediction difference. Offsets and the
    # ring length are multiples of 10 ms, so shifting preserves each time's
    # remainder modulo 10 rather than snapping it to the 10 ms grid.
    differences = ((reference[:, None] - full[None, :]) % length).ravel()
    differences.sort()
    lo = np.searchsorted(differences, offsets - tol, side='left')
    hi = np.searchsorted(differences, offsets + tol, side='right')
    return (hi - lo).astype(np.int64)


def _sample_indices(total, count=SAMPLE_CHECKS):
    if total <= 0:
        raise ValueError('Expected nonempty offsets')
    if count <= 0:
        raise ValueError('Expected positive sample count')
    if total <= count:
        return np.arange(total, dtype=np.int64)
    indices = np.round(np.linspace(0, total - 1, count)).astype(np.int64)
    return np.unique(indices)


def sampled_offsets(offsets, count=SAMPLE_CHECKS):
    """Choose deterministic offsets spanning both endpoints and the interior."""
    offsets = np.asarray(offsets, dtype=float)
    if offsets.ndim != 1:
        raise ValueError('Expected one-dimensional offsets')
    indices = _sample_indices(len(offsets), count)
    return offsets[indices]


def verify_grid_samples(full, reference, length_ms, offsets, counts,
                        tol=TOL_MS, count=SAMPLE_CHECKS):
    """Cross-check sampled vectorized counts against naive one-to-one matches."""
    offsets = np.asarray(offsets, dtype=float)
    counts = np.asarray(counts)
    if offsets.ndim != 1 or counts.ndim != 1 or len(offsets) != len(counts):
        raise ValueError('Offsets and counts must be equal-length vectors')
    indices = _sample_indices(len(offsets), count)
    for index in indices:
        offset = float(offsets[index])
        shifted = shift_on_grid(full, offset, length_ms)
        observed = int(matches(shifted, reference, tol))
        expected = float(counts[index])
        if not np.isfinite(expected) or not expected.is_integer():
            raise ValueError('Grid count must be an integer value')
        if observed != int(expected):
            raise AssertionError(
                f'Offset {offset:g} ms: naive matches={observed}, '
                f'grid count={int(expected)}')
    return len(indices)


def summarize_grid(counts):
    """Summarize the exhaustive grid counts descriptively."""
    values = np.asarray(counts, dtype=float)
    if values.ndim != 1 or not len(values):
        raise ValueError('Expected nonempty grid counts')
    if not np.all(np.isfinite(values)):
        raise ValueError('Non-finite grid count')
    return {
        'mean': float(values.mean()),
        'p05': float(np.percentile(values, 5)),
        'p95': float(np.percentile(values, 95)),
    }


def audit(paths, length_ms):
    """Compute actual hits and exhaustive grid-null summaries for all rows."""
    offsets = grid_offsets(length_ms)
    guitar_ref, backing_ref = references(
        paths[('flux', 'no_backing')], paths[('flux', 'no_guitar')],
        UNIQUE_GAP_MS)
    refs = {}
    for group, values in (('guitar', guitar_ref), ('backing', backing_ref)):
        values = validate_ring_points(
            values, f'{group} reference', length_ms)
        if not len(values):
            raise ValueError(f'Empty {group} reference set')
        refs[group] = values

    rows = []
    for method in METHODS:
        full = validate_ring_points(
            paths[(method, 'full')], f'{method}/full', length_ms)
        for group, _ in GROUPS:
            reference = refs[group]
            counts = grid_hit_counts(
                full, reference, length_ms, offsets, TOL_MS)
            verify_grid_samples(
                full, reference, length_ms, offsets, counts, TOL_MS)
            rows.append({
                'method': method,
                'reference_group': group,
                'hits': int(matches(full, reference, TOL_MS)),
                'offsets': int(len(offsets)),
                **summarize_grid(counts),
            })
    if len(rows) != len(METHODS) * len(GROUPS):
        raise AssertionError('Expected one row per method and reference group')
    return rows


def write_new_csv(path, rows):
    """Write rows to a new CSV and refuse to overwrite an existing path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run(archive, paths_file, output):
    """Run the validation grid-null audit and write a new CSV."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    validation = list(songs(archive, 'validation'))
    if len(validation) != 1 or validation[0][0] != TITLE:
        raise ValueError('Unexpected validation split')
    title, rate, guitar, _, _ = validation[0]
    duration_ms = len(guitar) * 1000.0 / rate
    length_ms = grid_length_ms(duration_ms)
    paths = load_paths(paths_file, expected_title=title)
    rows = audit(paths, length_ms)
    write_new_csv(output, rows)
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sectoid', type=Path)
    cli.add_argument('paths', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Refusing to overwrite existing output')
    rows = run(args.sectoid, args.paths, args.output)
    print(len(rows), 'rows', args.output)
