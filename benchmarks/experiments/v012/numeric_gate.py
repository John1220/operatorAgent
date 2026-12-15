"""Apply the production L2 ruler to an independent Qwen replay."""
import math


def compare(ref, actual, compare_arrays):
    import torch

    if (actual.dtype != ref.dtype or ref.dtype != torch.bfloat16 or actual.shape != ref.shape
            or actual.device != ref.device):
        raise ValueError('Qwen result must preserve BF16 shape and device')
    if not torch.isfinite(ref).all() or not torch.isfinite(actual).all():
        raise ValueError('Non-finite RMSNorm data')
    diff = (actual.float() - ref.float()).abs()
    bad, _ = compare_arrays(diff, ref.float().abs(), 1e-3, 1e-2)
    return dict(bad_elements=int(bad.sum()), mismatches=int((actual != ref).sum()),
                max_abs=float(diff.max()), elements=actual.numel())


def gate(replays, checks):
    """Require full regression and fresh coverage, finite logits and greedy parity."""
    if not {'regression', 'holdout'}.issubset(replays):
        return False
    for split in replays:
        for phase in ('prefill', 'decode'):
            rows = replays[split][phase]
            for arm in ('eager', 'fused', 'agent'):
                result = rows[arm]
                if (result['cases'] != 113 or result['failed'] or result['bad_elements']
                        or not math.isfinite(result['max_abs'])):
                    return False
    for length in (128, 1024, 4096):
        for backend in ('sdpa', 'math_sdpa'):
            arm = checks[length][backend]['agent']
            if arm['different_tokens'] or not math.isfinite(arm['max_abs']):
                return False
    return True


def trajectory_gate(trace, digest):
    if trace.get('source_hash') != digest:
        return False
    for length in ('128', '1024', '4096'):
        for arm in ('manual', 'agent'):
            row = trace['results'][length][arm]
            if row['cases'] != 113 * 33 or row['bad_elements'] != 0:
                return False
    return True
