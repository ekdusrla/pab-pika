"""Separate HTTP response validation from main-thread official scoring."""
import math
from threading import current_thread, main_thread

from ..followup_v1.client import PROFILES
from ..llama70b_awq_main_v1.pipeline import answer_scores


class GraderError(RuntimeError):
    pass


def verify_identity(doc):
    from math_answer_eval import evaluator_info

    if evaluator_info('original') != doc['plan']['evaluator']:
        raise GraderError('Official evaluator identity differs')


def score(response, row):
    if current_thread() is not main_thread():
        raise GraderError('Official scoring requires the main thread')
    usage = response['usage']
    contract = PROFILES['solver']
    if response['finish_reason'] not in ('stop', 'length'):
        raise ValueError('Abnormal Solver finish')
    if not isinstance(response['content'], str) or not response['content'].strip():
        raise ValueError('Empty completion')
    if any(type(usage.get(k)) is not int or usage[k] < 0
           for k in ('prompt_tokens', 'completion_tokens')):
        raise ValueError('Missing token accounting')
    if (usage['completion_tokens'] > contract['max_tokens']
            or usage['prompt_tokens']+contract['max_tokens'] > contract['context']):
        raise ValueError('Frozen token/context contract violated')
    elapsed = usage.get('latency_seconds')
    if not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError('Missing latency')
    try:
        result = answer_scores(response, row)
    except Exception as exc:
        raise GraderError(type(exc).__name__) from exc
    for value in result.values():
        if value.get('reason') == 'evaluation_failed':
            raise GraderError(value.get('error_type', 'evaluation_failed'))
    return result
