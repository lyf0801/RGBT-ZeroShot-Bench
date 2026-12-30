"""Verify the timing-only release against the efficiency manifest."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median, quantiles

ROOT = Path(__file__).resolve().parents[1]

# The original timing bundles predate the full checkpoint names in the index.
# Accept only these exact archive-to-index renames for the corresponding slug.
ARCHIVE_NAMES = {
    'mmgdino_swin_l': ('MM-GroundingDINO-L', 'MM-GroundingDINO Swin-L'),
    'onevision2': ('LLaVA-OneVision-2-8B', 'LLaVA-OneVision-2-8B-Instruct'),
    'cogvlm': ('CogVLM-17B', 'CogVLM-grounding-generalist-17B'),
}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_csv(name):
    with (ROOT / 'results' / name).open() as f:
        return list(csv.DictReader(f))


def check(row, folder):
    slug = row['slug']

    def read(name, field):
        p = folder / slug / name
        raw = p.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == row[field + '_sha256'], str(p))
        return raw

    timed = [json.loads(b) for b in read('measure_requests.jsonl', 'request').splitlines()]
    summary = json.loads(read('measure_summary.json', 'summary'))
    profile = json.loads(read('profile_summary.json', 'profile'))
    n = len(timed)
    require(n == 2104 and summary['requests'] == n, slug)
    for obj in (summary, profile):
        require((obj['slug'], obj['dataset'], obj['split']) ==
                (slug, 'rgbtvg_flir', 'test'), slug)
    require(profile['index'] == 0 and summary['batch_size'] == 1, slug)
    require(profile['partial_tflops'] == summary['partial_tflops'] > 0, slug)
    require(all(profile[k] == summary[k] for k in ('coverage','separate_compute_run')), slug)
    ops = profile['counted_flops']
    extra = profile['estimated_tflops'] or 0
    if ops:
        # Only the separately audited part of baddbmm is included in this release.
        total = math.fsum(value for op, value in ops.items() if op != 'aten::baddbmm')
        subtotal = (total + profile['included_baddbmm_flops']) / 1e12
        require(math.isclose(subtotal, profile['operator_tflops'], rel_tol=1e-10), (slug, 'operators'))
    else:
        require(slug in ('groma', 'moondream31') and profile['operator_tflops'] is None,
                (slug, 'missing operator breakdown'))
        subtotal = profile['raw_tflops'] or 0
    require(math.isclose(subtotal + extra, summary['partial_tflops'], rel_tol=1e-10),
            (slug, 'profile total'))
    summary_fields = set('slug method dataset split modality batch_size requests parameter_count '
                         'params_b partial_tflops nvml_peak_gib p50_ms p95_ms fps mean_ms '
                         'coverage separate_compute_run'.split())
    require(set(summary) == summary_fields and set(row) == summary_fields |
            {'request_sha256', 'profile_sha256', 'summary_sha256'}, slug)
    for key, value in summary.items():
        if key == 'method' and (value, row[key]) == ARCHIVE_NAMES.get(slug):
            continue
        require(str(value) == row[key], (slug, key))
    require(set(profile) == set('slug dataset split index partial_tflops separate_compute_run '
                                'coverage note uncounted_flags counted_flops raw_tflops operator_tflops '
                                'estimated_tflops included_baddbmm_flops'.split()), slug)
    require(summary['modality'] == 'RGB' and summary['nvml_peak_gib'] > 0, slug)
    require(summary['parameter_count'] / 1e9 == summary['params_b'], slug)
    times = []
    for i, rec in enumerate(timed):
        require(set(rec) == {'index', 'request_seconds'} and rec['index'] == i, (slug, i))
        require(0 < rec['request_seconds'] < math.inf, (slug, i))
        times.append(rec['request_seconds'])
    metrics = dict(fps=n / math.fsum(times), mean_ms=math.fsum(times)*1000/n,
                   p50_ms=1000*median(times),
                   p95_ms=1000*quantiles(times, n=100, method='inclusive')[94])
    for name, value in metrics.items():
        require(math.isclose(summary[name], value, rel_tol=1e-8), (slug, name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', type=Path, default=ROOT/'artifacts')
    args = parser.parse_args()
    models = set(json.loads((ROOT / 'configs/launchers.json').read_text()))
    rows = read_csv('efficiency.csv')
    require(len(rows) == len(models) == 76 and {r['slug'] for r in rows} == models,
            'Unexpected method list')
    for row in rows:
        check(row, args.artifacts/'efficiency')
    print(f'Passed {len(rows)} profiles and {len(rows)*2104:,} timed requests')


if __name__ == '__main__':
    main()
