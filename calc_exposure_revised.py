"""CPU-only exposure statistics for evaluate_revised.py beam result JSONs."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def clean_title(value):
    if not isinstance(value, str):
        raise ValueError('Titles must be strings')
    return value.strip().strip('"').strip()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exposure_metrics(counts, heads):
    """Counts must include every catalog title, including zero-exposure titles."""
    n = len(counts)
    total = sum(counts.values())
    if n < 2 or total <= 0:
        raise ValueError('Exposure metrics require >=2 catalog titles and positive exposure')
    probabilities = [v / total for v in counts.values() if v]
    entropy = -sum(p * math.log(p) for p in probabilities)
    ordered = sorted(counts.values())
    gini = 2 * sum(r * v for r, v in enumerate(ordered, 1)) / (n * total) - (n + 1) / n
    return {
        'coverage': sum(v > 0 for v in counts.values()) / n,
        'exposure_entropy_nats': entropy,
        'normalized_exposure_entropy': entropy / math.log(n),
        'gini': max(0.0, gini),
        'mcd': sum(counts[t] for t in heads) / total,
        'exposed_titles': sum(v > 0 for v in counts.values()),
        'total_exposures': total,
    }


def calculate(path, item_path, head_titles_path, output_dir, topk=(5, 10)):
    source = Path(path).resolve()
    item_path, head_titles_path = Path(item_path).resolve(), Path(head_titles_path).resolve()
    out = Path(output_dir).resolve()
    targets = {kind: out / (source.stem + '_exposure_' + kind + '.json')
               for kind in ('metrics', 'counts', 'diagnostics')}
    for target in targets.values():
        if target.exists():
            raise FileExistsError(f'Refusing to overwrite: {target}')
    topk = tuple(sorted(set(topk)))
    if not topk or any(k <= 0 for k in topk):
        raise ValueError('K values must be positive')
    catalog_rows = []
    for line in item_path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            catalog_rows.append(clean_title(line.rsplit('\t', 1)[0]))
    if not catalog_rows or any(not t for t in catalog_rows):
        raise ValueError('Catalog is empty or contains an empty title')
    catalog = set(catalog_rows)
    raw_heads = read_json(head_titles_path)
    if not isinstance(raw_heads, list):
        raise ValueError('Head file must be a JSON list of titles')
    heads = {clean_title(t) for t in raw_heads}
    if heads - catalog:
        raise ValueError(f'Head file contains titles outside catalog: {sorted(heads-catalog)[:3]}')
    payload = read_json(source)
    if not isinstance(payload, dict) or payload.get('schema_version') != 1:
        raise ValueError('Expected revised schema_version=1 inference JSON')
    config = payload.get('configuration', {})
    if config.get('mode') != 'beam' or config.get('generation_config', {}).get('do_sample') is not False:
        raise ValueError('Only deterministic revised beam results are accepted')
    expected = config.get('num_candidates')
    if not isinstance(expected, int) or expected <= 0:
        raise ValueError('Invalid num_candidates configuration')
    records = payload.get('results')
    if not isinstance(records, list) or not records:
        raise ValueError('No user results')
    if payload.get('summary', {}).get('examples') != len(records):
        raise ValueError('summary.examples disagrees with result count')
    indices, lists, per_user = [], [], []
    errors = []
    totals = Counter()
    for row in records:
        index = row.get('test_index')
        if not isinstance(index, int) or index < 0 or index in indices:
            raise ValueError(f'Missing, negative or duplicate test_index: {index}')
        indices.append(index)
        candidates = row.get('candidates')
        if not isinstance(candidates, list) or len(candidates) != expected:
            raise ValueError(f'User {index}: candidate count differs from configuration')
        seen, recommendations = set(), []
        quality = Counter()
        for candidate in candidates:
            title = clean_title(candidate.get('title', ''))
            valid, empty = title in catalog, title == ''
            if candidate.get('valid') != valid or candidate.get('empty') != empty:
                errors.append(f'User {index}: candidate validity/empty flag mismatch')
            quality['empty'] += empty
            quality['invalid'] += not valid
            quality['valid'] += valid
            if valid:
                if title in seen:
                    quality['duplicate'] += 1
                else:
                    seen.add(title)
                    recommendations.append(title)
        stored = row.get('recommendation_list')
        if not isinstance(stored, list) or [clean_title(t) for t in stored] != recommendations:
            errors.append(f'User {index}: saved recommendation_list disagrees with candidates')
        for key, measured in (('valid_count', quality['valid']),
                              ('unique_valid_count', len(recommendations)),
                              ('empty_count', quality['empty'])):
            if row.get(key) != measured:
                errors.append(f'User {index}: {key} mismatch')
        failures = len(row.get('prefix_failures', []))
        quality['prefix_failures'] = failures
        if failures:
            errors.append(f'User {index}: constrained-prefix failures')
        totals.update(quality)
        lists.append(recommendations)
        per_user.append({'test_index': index, **dict(quality),
                         'unique_valid': len(recommendations)})
    if config.get('indices') != indices:
        errors.append('configuration.indices disagrees with evaluated test indices')
    slots = len(records) * expected
    for key, measured in (('candidate_slots', slots), ('valid_candidates', totals['valid']),
                          ('empty_candidates', totals['empty']),
                          ('prefix_failures', totals['prefix_failures'])):
        if payload.get('summary', {}).get(key) != measured:
            errors.append(f'summary.{key} mismatch')
    short = {}
    for k in topk:
        affected = [i for i, items in zip(indices, lists) if len(items) < k]
        short[str(k)] = {'count': len(affected), 'rate': len(affected) / len(records),
                         'test_indices': affected}
    metadata = {
        'schema_version': 1, 'source_result': str(source),
        'source_sha256': fingerprint(source),
        'item_path': str(item_path), 'catalog_sha256': fingerprint(item_path),
        'head_titles_path': str(head_titles_path), 'head_sha256': fingerprint(head_titles_path),
        'identity_unit': 'unique_normalized_item_title',
        'catalog_rows': len(catalog_rows), 'catalog_unique_titles': len(catalog),
        'head_unique_titles': len(heads), 'users': len(records),
        'top_k': list(topk), 'configuration': config,
    }
    ready = not errors and not any(v['count'] for v in short.values())
    diagnostics = {**metadata, 'status': 'ready' if ready else 'blocked',
        'candidate_slots': slots, 'empty_count': totals['empty'],
        'invalid_count': totals['invalid'], 'duplicate_count': totals['duplicate'],
        'empty_rate': totals['empty'] / slots, 'invalid_rate': totals['invalid'] / slots,
        'duplicate_rate': totals['duplicate'] / slots,
        'rate_definition': 'All rates divide by raw candidate slots; invalid includes empty; duplicates count valid occurrences after the first per user.',
        'short_lists': short, 'validation_errors': errors, 'per_user': per_user}
    out.mkdir(parents=True, exist_ok=True)
    targets['diagnostics'].write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding='utf-8')
    if not ready:
        raise ValueError(f'Formal metrics blocked; inspect {targets["diagnostics"]}')
    metrics, counts_by_k = {}, {}
    for k in topk:
        counts = dict.fromkeys(sorted(catalog), 0)
        for recommendations in lists:
            for title in recommendations[:k]:
                counts[title] += 1
        metrics[str(k)] = exposure_metrics(counts, heads)
        counts_by_k[str(k)] = counts
    targets['metrics'].write_text(json.dumps({**metadata, 'metrics_by_k': metrics}, ensure_ascii=False, indent=2), encoding='utf-8')
    targets['counts'].write_text(json.dumps({**metadata, 'exposure_counts_by_k': counts_by_k}, ensure_ascii=False, indent=2), encoding='utf-8')
    return metrics, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path', required=True, help='Full revised beam inference JSON, not a metrics JSON')
    parser.add_argument('--item-path', required=True, help='Catalog title<TAB>ID text file')
    parser.add_argument('--head-titles-path', required=True)
    parser.add_argument('--top-k', default='5,10')
    parser.add_argument('--output-dir', default='./diagnostics')
    args = parser.parse_args()
    try:
        topk = tuple(int(x.strip()) for x in args.top_k.split(','))
        metrics, targets = calculate(args.path, args.item_path, args.head_titles_path, args.output_dir, topk)
    except (ValueError, OSError, TypeError, KeyError) as error:
        parser.exit(1, f'ERROR: {error}\n')
    print('K    Coverage    NormExposureEntropy    Gini       MCD')
    for k, row in metrics.items():
        print(f'{k:<4} {row["coverage"]:.6f}    {row["normalized_exposure_entropy"]:.6f}               {row["gini"]:.6f}   {row["mcd"]:.6f}')
    for kind, path in targets.items():
        print(f'{kind}: {path}')


if __name__ == '__main__':
    main()
