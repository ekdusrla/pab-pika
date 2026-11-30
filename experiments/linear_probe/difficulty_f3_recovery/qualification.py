"""Bounded y4 Qualification; no production journals are opened."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import time

from ..common import file_hash, read, seal, verify
from ..awq_tp8_smoke import save
from experiment_state import atomic_save, response_record
from ..difficulty_f3_main import protocol as original, qualification as prior, runtime
from . import scoring, telemetry
from .protocol import ROOT, budget, git_file, request, verify_models


def source_receipt(doc, role):
    source = doc['recovery']['source']
    parent = original.load(source)
    # Every data, model, tokenizer, protocol and request field is inherited exactly.
    ignored = {'fingerprint', 'profile', 'code', 'recovery'}
    if ({k:v for k,v in doc.items() if k not in ignored} !=
            {k:v for k,v in parent.items() if k not in ignored} or
            any(doc['code'].get(k) != v for k,v in parent['code'].items()) or
            file_hash(original.ROOT/source/'manifest.json') != doc['recovery']['manifest_sha256']):
        raise ValueError('Source manifest or inherited contract differs')
    spec = doc['recovery']['receipts'][role]
    scope = original.ROOT/source/'jobs'/spec['job']
    path = scope/'qualification.json'
    if path.resolve() != path or file_hash(path) != spec['sha256']:
        raise ValueError('Source receipt hash differs')
    if role != 'solver':
        return scope, prior.receipt(parent, spec['job'], role)
    item = verify(read(path))
    if (item['manifest'], item['job'], item['role'], item['tier'], item['passed'],
        item['requests'], item['previous']) != (source, spec['job'], 'solver', 1, False, 20, None):
        raise ValueError('Unexpected source Solver receipt')
    evidence = item['evidence']
    required = response_names() | {'allocation.json', 'devices.json', 'memory.json', 'server.json',
                                  'server.log', 'outlines-cache.json', 'runtime-preflight.json'}
    if not required <= evidence.keys() or any(
            Path(k).name != k or file_hash(scope/k) != v for k,v in evidence.items()):
        raise ValueError('Source Solver evidence differs')
    return scope, item


def response_names():
    return {f'response-{i:02}.json' for i in range(20)}


def check_runtime(doc, scope, tier, *, source=None):
    allocation = read(scope/'allocation.json')
    expected = doc['recovery']['solver_allocation']
    if (allocation['node'], allocation['gpu_count'], allocation['cpus'], allocation['memory_mib']) != (
            expected['node'], expected['gpus'], expected['cpus'], expected['mem_mib']):
        raise ValueError('Solver allocation differs')
    server = read(scope/'server.json')
    argv = server['argv']
    port = int(argv[argv.index('--port')+1])
    if source is None:
        expected_argv = runtime.solver_argv(doc, port, tier)
    else:
        expected_argv = read(source/'server.json')['argv']
        for flag, value in (('--port', str(port)), ('--max-num-seqs', str(tier))):
            expected_argv[expected_argv.index(flag)+1] = value
    if argv != expected_argv:
        raise ValueError('Solver runtime argv or evaluator identity differs')
    if not server['shutdown_complete'] or server['exit_after_shutdown'] != 0:
        raise ValueError('Solver server did not shut down cleanly')
    runtime.healthy(scope, server=True)


def local_receipt(doc, job, role, tier, *, passed=True):
    if not re.fullmatch(r'[0-9]+', str(job)):
        raise ValueError('Invalid qualification job ID')
    scope = ROOT/doc['fingerprint']/'jobs'/str(job)
    if scope.resolve() != scope:
        raise ValueError('Redirected qualification directory')
    item = verify(read(scope/'qualification.json'))
    if (item['manifest'], item['job'], item['role'], item['passed'], item.get('tier')) != (
            doc['fingerprint'], str(job), role, passed, tier):
        raise ValueError('Qualification differs or failed')
    if any(Path(k).name != k or file_hash(scope/k) != v for k,v in item['evidence'].items()):
        raise ValueError('Qualification evidence differs')
    return scope, item


def receipt(doc, job, role, *, tier=None):
    if not re.fullmatch(r'[0-9]+',str(job)):
        raise ValueError('Invalid qualification job ID')
    if role in ('planner', 'cpu-fit') and str(job) == doc['recovery']['receipts'][role]['job']:
        if tier is not None:
            raise ValueError('Unexpected tier for inherited receipt')
        _, item = source_receipt(doc, role)
        current = verify(read(ROOT/doc['fingerprint']/'inherited-qualification.json'))
        expected = inherited(doc)
        if current != expected:
            raise ValueError('Invalid inherited Qualification record')
        return item

    scope, item = local_receipt(doc, job, role, tier)
    evidence = item['evidence']
    if role == 'solver':
        if not response_names() <= evidence.keys():
            raise ValueError('Missing Solver panel evidence')
        if tier == 1:
            source, original_item = source_receipt(doc, 'solver')
            if 'replay.json' not in evidence or read(scope/'replay.json') != replay_provenance(doc, original_item):
                raise ValueError('Missing or mismatched CPU replay evidence')
            if item.get('requests') != 20 or item.get('scored_correct') != 8 or item.get('scored_incorrect') != 4:
                raise ValueError('Unexpected replay result')
            # This check can run in the CPU Fit environment without importing vLLM.
            for name in sorted(response_names()):
                archived, scored = read(source/name), read(scope/name)
                if any(archived[k] != scored.get(k) for k in ('id','arm','stress','request','response')):
                    raise ValueError(f'Replay response differs: {name}')
            result = summarize(scope)
            if not result.pop('passed') or any(result[k] != item[k] for k in result):
                raise ValueError('Replay summary differs from response evidence')
        elif not {'allocation.json','devices.json','memory.json','server.json','server.log',
                  'outlines-cache.json','runtime-preflight.json','cgroup-memory.json'} <= evidence.keys():
            raise ValueError('Missing live runtime evidence')
        else:
            if 'rescore.json' in evidence:
                rescore = read(scope/'rescore.json')
                old, failed = local_receipt(doc, rescore['source_job'], 'solver', tier, passed=False)
                if (rescore['source_receipt_sha256'] != file_hash(old/'qualification.json')
                        or item['previous'] != failed['previous'] or not failed['grader_errors']
                        or failed['http_error_indices'] or failed['validation_errors']
                        or failed.get('runtime_error')):
                    raise ValueError('Live re-score provenance differs')
                for name in response_names():
                    if read(old/name)['response'] != read(scope/name)['response']:
                        raise ValueError('Live re-score response differs')
                for name in evidence.keys() - response_names() - {'rescore.json'}:
                    if failed['evidence'].get(name) != evidence[name]:
                        raise ValueError('Live re-score runtime evidence differs')
            source, _ = source_receipt(doc, 'solver')
            check_runtime(doc, scope, tier, source=source)
            for name in sorted(response_names()):
                archived, live = read(source/name), read(scope/name)
                if any(archived[k] != live.get(k) for k in ('id','arm','stress','request')):
                    raise ValueError(f'Live Solver panel differs: {name}')
            result = summarize(scope)
            if not result.pop('passed') or any(result[k] != item[k] for k in result):
                raise ValueError('Live summary differs from response evidence')
    elif role in ('planner', 'cpu-fit'):
        required = {'benchmark.json'} if role == 'cpu-fit' else {'allocation.json','devices.json','memory.json'}
        if not required <= evidence.keys():
            raise ValueError('Missing Qualification evidence')
    return item


def inherited(doc):
    records = {}
    for role in ('planner', 'cpu-fit'):
        _, item = source_receipt(doc, role)
        records[role] = dict(**doc['recovery']['receipts'][role], fingerprint=item['fingerprint'])
    return seal(dict(manifest=doc['fingerprint'], source=doc['recovery']['source'],
                     source_manifest_sha256=doc['recovery']['manifest_sha256'],
                     reason='identical_data_models_tokenizers_planner_fit_solver_requests_and_runtime',
                     records=records))


def publish(doc,scope,role,passed,**detail):
    evidence={x.name:file_hash(x) for x in scope.iterdir() if x.suffix in ('.json','.npz','.log')}
    save(scope/'qualification.json',seal(dict(manifest=doc['fingerprint'],job=scope.name,role=role,
                       passed=bool(passed),evidence=evidence,**detail)))


planner = prior.planner


def panel(doc):
    from transformers import AutoTokenizer

    tok=AutoTokenizer.from_pretrained(doc['plan']['solver']['path'],local_files_only=True)
    historical={arm:{str(x['id']):x for x in json.loads(git_file(
        f'experiments/probe_budget/plans/math500/plan_v2_{arm}.json'))['stats']}
        for arm in ('pab','probe')}
    def length(q):
        return len(tok.apply_chat_template(q['messages'],tokenize=True,add_generation_prompt=True))
    cases=[]
    for arm in ('vanilla','pab','probe'):
        panel=[]
        for row in doc['test']:
            item=historical[arm].get(row['id']) if arm in historical else None
            if item is not None and not 2<=len(item['steps'])<=5:
                continue
            steps=() if item is None else item['steps']
            try:
                words=() if item is None else budget(item['credits'],row['level'],difficulty=arm=='probe')
            except (TypeError,ValueError):
                continue
            q=request(doc,row,arm,steps,words)
            n=length(q)
            if n+q['max_tokens']<=doc['solver']['context']:
                panel.append((n,row,q))
        for n,row,q in sorted(panel,key=lambda x:(-x[0],x[1]['id']))[:4]:
            cases.append((arm,row,q,n,False))
    # Fill the prefills close to the remaining context using neutral reference text.
    arm,row,_,_,_=cases[0]
    lo,hi=0,4096
    while lo+1<hi:
        mid=(lo+hi)//2
        q=request(doc,{**row,'reference':'Reference padding.'+' neutral'*mid},arm)
        if length(q)+q['max_tokens']<=doc['solver']['context']:
            lo=mid
        else:
            hi=mid
    long=request(doc,{**row,'reference':'Reference padding.'+' neutral'*lo},arm)
    n=length(long)
    if not 3900 <= n <= 4096:
        raise ValueError('Long context fixture could not be constructed')
    # Same fixed 12 ordinary + 8 long requests at every concurrency tier.
    cases.extend((arm,row,long,n,True) for _ in range(8))
    return cases


def grade_case(scope, i, row, expected_tokens, item):
    response = item['response']
    if response['usage']['prompt_tokens'] != expected_tokens:
        item['validation_error'] = 'Server prompt token count differs from frozen tokenizer'
    else:
        try:
            item['score'] = scoring.score(response, row)
        except scoring.GraderError as exc:
            item['grader_error'] = str(exc)
        except ValueError as exc:
            item['validation_error'] = str(exc)
    atomic_save(scope/f'response-{i:02}.json', item)


def summarize(scope):
    files = sorted(scope.glob('response-*.json'))
    results = [read(path) for path in files]
    statuses = [item.get('score', {}).get('answer_evaluation', {}).get('status')
                for item in results if not item['stress']]
    errors = sum('grader_error' in x for x in results)
    validation = sum('validation_error' in x for x in results)
    return dict(requests=len(results), scored_correct=statuses.count('correct'),
                scored_incorrect=statuses.count('incorrect'), grader_errors=errors,
                validation_errors=validation,
                passed=({p.name for p in files} == response_names() and len(statuses)==12
                        and {x['arm'] for x in results if not x['stress']}=={'vanilla','pab','probe'}
                        and all('score' in x for x in results) and 'correct' in statuses))


def replay_provenance(doc, item):
    return dict(source_manifest=doc['recovery']['source'],
                source_job=doc['recovery']['receipts']['solver']['job'],
                source_receipt_sha256=doc['recovery']['receipts']['solver']['sha256'],
                source_receipt_fingerprint=item['fingerprint'], source_evidence=item['evidence'],
                gpu_requests=0, new_http_requests=0)


def replay_grading_failure(doc, scope, job, tier):
    if tier not in (2, 4, 8):
        raise ValueError('Live grading replay requires tier 2, 4 or 8')
    old, item = local_receipt(doc, job, 'solver', tier, passed=False)
    if (not item['grader_errors'] or item['validation_errors'] or item['http_error_indices']
            or item.get('runtime_error')
            or not response_names() <= item['evidence'].keys()):
        raise ValueError('Source must contain the full panel with only a grading failure')
    receipt(doc, item['previous'], 'solver', tier=tier//2)
    verify_models(doc)
    check_runtime(doc, old, tier)
    atomic_save(scope/'rescore.json', dict(source_job=str(job),
        source_receipt_sha256=file_hash(old/'qualification.json'), gpu_requests=0, new_http_requests=0))
    for name in ('allocation.json', 'devices.json', 'memory.json', 'server.json', 'server.log',
                 'outlines-cache.json', 'runtime-preflight.json', 'cgroup-memory.json'):
        # Preserve byte-identical runtime provenance in the new receipt.
        with (scope/name).open('xb') as stream:
            stream.write((old/name).read_bytes())
    for i, (arm, row, query, n, stress) in enumerate(panel(doc)):
        original_item = read(old/f'response-{i:02}.json')
        expected = dict(id=row['id'], arm=arm, request=query, stress=stress)
        if any(original_item.get(k) != v for k,v in expected.items()):
            raise ValueError(f'Frozen Solver panel differs at {i}')
        record = dict(**expected, response=original_item['response'], http_success=True)
        atomic_save(scope/f'response-{i:02}.json', record)
        grade_case(scope, i, row, n, record)
    stats = summarize(scope)
    passed = stats.pop('passed')
    timing = {k:item[k] for k in ('wall_seconds', 'requests_per_second',
              'generation_tokens_per_second', 'longest_prompt_tokens', 'longest_completion_tokens',
              'telemetry', 'http_error_indices', 'previous')}
    publish(doc, scope, 'solver', passed, tier=tier, **stats, **timing)
    return 0 if passed else 3


def replay(doc, scope):
    source, receipt = source_receipt(doc, 'solver')
    verify_models(doc)
    check_runtime(doc, source, 1)
    atomic_save(scope/'replay.json', replay_provenance(doc, receipt))
    for i, (arm, row, query, n, stress) in enumerate(panel(doc)):
        saved = read(source/f'response-{i:02}.json')
        expected = dict(id=row['id'], arm=arm, request=query, stress=stress)
        if any(saved.get(k) != v for k,v in expected.items()):
            raise ValueError(f'Frozen Solver panel differs at {i}')
        item = dict(**expected, response=saved['response'], http_success=True)
        atomic_save(scope/f'response-{i:02}.json', item)
        grade_case(scope, i, row, n, item)
    stats = summarize(scope)
    passed = stats.pop('passed') and (stats['scored_correct'], stats['scored_incorrect']) == (8, 4)
    keys = ('wall_seconds', 'requests_per_second', 'generation_tokens_per_second',
            'longest_prompt_tokens', 'longest_completion_tokens', 'ram')
    publish(doc, scope, 'solver', passed, tier=1, previous=None, **stats,
            **{k: receipt[k] for k in keys})
    return 0 if passed else 3


def solver(doc, scope, port, tier, previous):
    tiers = doc['solver']['concurrency_tiers']
    index = tiers.index(tier)
    if not index or not previous:
        raise ValueError('Use CPU replay for tier 1 and a previous receipt for live tiers')
    receipt(doc, previous, 'solver', tier=tiers[index-1])
    cases = panel(doc)
    failures = []
    with telemetry.solver(doc,scope,port,tier) as (client,_):
        started = time.monotonic()

        def invoke(pair):
            i, (arm,row,query,_,stress) = pair
            begin = time.monotonic()
            try:
                result = response_record(client.chat.completions.create(**query), time.monotonic()-begin)
            except Exception as exc:
                atomic_save(scope/f'http-error-{i:02}.json', dict(
                    id=row['id'], arm=arm, error=type(exc).__name__,
                    status_code=getattr(exc,'status_code',None), latency_seconds=time.monotonic()-begin,
                    message=str(exc)[:500]))
                return None
            item = dict(id=row['id'],arm=arm,stress=stress,request=query,response=result,http_success=True)
            atomic_save(scope/f'response-{i:02}.json', item)
            return item

        with ThreadPoolExecutor(max_workers=tier) as pool:
            results = list(pool.map(invoke, enumerate(cases)))
        elapsed = time.monotonic()-started

    runtime_error = None
    try:
        check_runtime(doc, scope, tier)
    except (runtime.ResourceCheckError, ValueError) as exc:
        runtime_error = str(exc)
    for i, (item, (_, row, _, n, _)) in enumerate(zip(results, cases, strict=True)):
        if item is None:
            failures.append(i)
        else:
            grade_case(scope, i, row, n, item)
    stats = summarize(scope)
    passed = stats.pop('passed') and not failures and runtime_error is None
    usage = [r['response']['usage'] for r in results if r is not None]
    publish(doc, scope, 'solver', passed, tier=tier, previous=previous, **stats,
            http_error_indices=failures, runtime_error=runtime_error, wall_seconds=elapsed,
            requests_per_second=len(usage)/elapsed,
            generation_tokens_per_second=sum(u['completion_tokens'] for u in usage)/elapsed,
            longest_prompt_tokens=max((u['prompt_tokens'] for u in usage), default=None),
            longest_completion_tokens=max((u['completion_tokens'] for u in usage), default=None),
            telemetry=telemetry.log_summary(scope/'server.log'))
    return 0 if passed else 3
