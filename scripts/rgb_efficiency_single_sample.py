"""Profile one fixed request separately from timing the full test set."""
import math

PROFILE_REQUESTS = 1
MAC_OPERATORS = frozenset({'aten::mm', 'aten::addmm', 'aten::bmm', 'aten::baddbmm', 'aten::conv2d'})
PROFILE_SAMPLE = dict(
    dataset='rgbtvg_flir', split='test', index=0, filename='FLIR_09254.jpg',
    caption='A silver sedan is positioned at the intersection, ready to proceed under the green traffic light.')
PROFILE_POLICY = dict(
    requests=PROFILE_REQUESTS, sample=PROFILE_SAMPLE,
    scope='single fixed image-expression request; NOT a test-set average',
    counting='1 GMAC = 1e9 MAC; 1 MAC = 2 FLOPs',
    execution='same loaded model after all timed requests are saved; no reload or extra warmup')


def validate_profile_sample(row):
    caption = row.get('caption', row.get('original_expression', row.get('actual_expression')))
    if (row.get('index') != PROFILE_SAMPLE['index']
            or row.get('filename') != PROFILE_SAMPLE['filename']
            or row.get('split', 'test') != 'test'
            or caption != PROFILE_SAMPLE['caption']):
        raise ValueError('GMACs must use the fixed FLIR/test index0 image-expression request')
    return dict(PROFILE_SAMPLE)


def single_sample_summary(rows):
    if len(rows) != PROFILE_REQUESTS:
        raise ValueError(f'Expected exactly one GMACs request, got {len(rows)}')
    row = rows[0]
    sample = validate_profile_sample(row)
    value = row.get('gmacs')
    valid = (row.get('status', 'partial') == 'partial'
             and isinstance(value, (int, float)) and math.isfinite(value) and value > 0)
    input_fields = ('width', 'height', 'original_width', 'original_height', 'original_size',
                    'processed_size', 'processor_image_shapes', 'vision_size', 'vision_calls',
                    'context_tokens', 'input_tokens', 'input_shapes')
    return dict(
        attempted=1, planned=1, successfully_traced=int(valid), complete_workload=bool(valid),
        profile_sample=sample, scope=PROFILE_POLICY['scope'],
        single_sample_partial_gmacs=value if valid else None,
        derived_single_sample_partial_gflops=2*value if valid else None,
        counting=PROFILE_POLICY['counting'],
        coverage='PARTIAL; supported matrix/convolution operations only; not certified whole-model compute',
        operator_details={key: row[key] for key in (
            'counted_mac_operators', 'other_supported_operations', 'unsupported_operations',
            'profiler_flops_by_operator', 'profiler_non_mac_flops_by_operator',
            'profiler_ops_without_flop_estimate') if key in row},
        input_metadata={key: row[key] for key in input_fields if key in row},
        generated_tokens=row.get('generated_tokens', row.get('output_tokens')),
        generated_tokens_note='native returned token count where available; otherwise unavailable',
        note='Full FLIR/test latency/FPS/memory use2104 requests; this compute count uses only the fixed index0 request')
