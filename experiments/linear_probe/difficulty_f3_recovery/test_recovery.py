"""CPU and mocked-HTTP coverage for the sealed scoring recovery."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import copy
import json
import unittest
from unittest.mock import patch

from ..common import file_hash, read, seal, verify
from . import evaluation, paired, protocol, qualification, run, schedule, scoring


def payload(content, finish):
    return dict(id='chat-test', choices=[dict(finish_reason=finish, message=dict(content=content))],
                usage=dict(prompt_tokens=10, completion_tokens=8192 if finish=='length' else 4))


def response(content, finish='stop'):
    from experiment_state import response_record
    return response_record(SimpleNamespace(model_dump=lambda **_:payload(content,finish)), .5)


class Responses(unittest.TestCase):
    def test_controls_and_finish_contract(self):
        for finish in ('stop','length'):
            self.assertEqual(scoring.score(response(r'\boxed{2}',finish), {'answer':'2'})
                             ['answer_evaluation']['status'], 'correct')
            self.assertEqual(scoring.score(response(r'\boxed{3}',finish), {'answer':'2'})
                             ['answer_evaluation']['status'], 'incorrect')
        with ThreadPoolExecutor(1) as pool:
            with self.assertRaises(scoring.GraderError):
                pool.submit(scoring.score, response(r'\boxed{2}'), {'answer':'2'}).result()
        with patch.object(scoring, 'answer_scores', side_effect=ValueError('grader crashed')):
            with self.assertRaises(scoring.GraderError):
                scoring.score(response(r'\boxed{2}'), {'answer':'2'})
        with self.assertRaises(ValueError):
            scoring.score(response(''), {'answer':'2'})

    def test_parallel_persistence_and_resume(self):
        rows = [dict(id=str(i), answer='2') for i in range(8)]
        requests = [dict(status='ready', request=dict(messages=[i], max_tokens=8192)) for i in range(8)]
        doc = dict(fingerprint='fixture', plan=dict(solver=dict(path='fixture')), solver=dict(context=12288),
                   test=[dict(id=str(i)) for i in range(500)])
        tokenizer = SimpleNamespace(apply_chat_template=lambda *_, **__: list(range(10)))

        def create(messages, **_):
            i = messages[0]
            calls.append(i)
            return SimpleNamespace(model_dump=lambda **_: payload(
                r'\boxed{2}' if i%2==0 else r'\boxed{3}', 'length' if i%3==0 else 'stop'))

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with TemporaryDirectory() as tmp, patch('transformers.AutoTokenizer.from_pretrained',return_value=tokenizer), \
             patch.object(evaluation, 'verify_identity'), patch.object(evaluation, 'healthy'):
            root = Path(tmp)/'sealed'; root.mkdir()
            for tier in (1,2,4,8):
                path = root/str(tier); path.mkdir()
                calls = []
                def store(row, arm, result):
                    run.store(path,row,arm,result,run.fetch(path,row,arm),0)
                def tasks():
                    return [(row,'vanilla',q,run.fetch(path,row,'vanilla'))
                            for row,q in zip(rows,requests,strict=True)]
                def check_durable(item, row):
                    saved = run.fetch(path,row,'vanilla')
                    self.assertEqual(saved['api_stage']['result'], item)
                    if tier == 1 and row['id']=='0':
                        raise scoring.GraderError('test')
                    return scoring.score(item,row)
                with patch.object(evaluation, 'solver',return_value=nullcontext((client,None))), \
                     patch.object(evaluation,'score',side_effect=check_durable):
                    evaluation.execute(doc,path,0,tier,tasks(),store)
                self.assertEqual(sorted(calls),list(range(8)))
                if tier == 1:
                    failed = run.fetch(path,rows[0],'vanilla')
                    self.assertEqual(failed['reason'],'solver_grader_error')
                    self.assertTrue(failed['http_success'])
                    self.assertNotIn('correct',failed)
                    with self.assertRaisesRegex(ValueError,'Incomplete arm'):
                        evaluation.analyze(doc,path,('vanilla',),run.fetch)
                    partial = evaluation.analyze(doc,path,('vanilla',),run.fetch,strict=False)['arms']['vanilla']
                    self.assertIsNone(partial['accuracy'])
                    self.assertEqual(partial['outcomes']['grader_error'],1)
                with patch.object(evaluation,'solver',side_effect=AssertionError('unexpected HTTP')):
                    evaluation.execute(doc,path,0,tier,tasks(),store)
                    evaluation.execute(doc,path,0,tier,tasks(),store)
                    with self.assertRaisesRegex(ValueError,'Duplicate'):
                        evaluation.execute(doc,path,0,tier,tasks()+tasks(),store)
                self.assertEqual(len(calls),8)
                records = [run.fetch(path,r,'vanilla') for r in rows]
                self.assertEqual([r['correct'] for r in records],[i%2==0 for i in range(8)])
                self.assertEqual([r['finish_reason'] for r in records],
                                 ['length' if i%3==0 else 'stop' for i in range(8)])
                self.assertEqual(evaluation._cost({'solver':records})['solver']['attempts'],8)
                panel = [r['score'] for r in records]
                if tier == 1:
                    expected = panel
                else:
                    self.assertEqual(panel,expected)


class Provenance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = protocol.build()

    def test_inheritance_and_foreign_contract(self):
        proof = qualification.inherited(self.doc)
        self.assertEqual({k:v['job'] for k,v in proof['records'].items()},
                         {'planner':'224298','cpu-fit':'224299'})
        with self.assertRaises(ValueError):
            protocol.load('0'*64)
        for role in ('planner', 'cpu-fit'):
            altered = copy.deepcopy(self.doc)
            altered['solver']['seed'] += 1
            with self.assertRaisesRegex(ValueError,'inherited contract'):
                qualification.source_receipt(altered,role)

    def test_original_replay_and_runtime_change(self):
        src, original = qualification.source_receipt(self.doc,'solver')
        self.assertFalse(original['passed'])
        self.assertEqual(len(qualification.response_names()),20)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ('memory.json','server.json','allocation.json'):
                (folder/name).write_bytes((src/name).read_bytes())
            qualification.check_runtime(self.doc,folder,1,source=src)
            server = read(folder/'server.json')
            server['argv'][server['argv'].index('--swap-space')+1] = '1'
            (folder/'server.json').write_text(json.dumps(server))
            with self.assertRaisesRegex(ValueError,'runtime argv'):
                qualification.check_runtime(self.doc,folder,1,source=src)
        with TemporaryDirectory() as tmp, patch.object(qualification,'ROOT',Path(tmp)):
            scope = Path(tmp)/self.doc['fingerprint']/'jobs'/'123'
            scope.mkdir(parents=True)
            with patch.object(qualification.runtime,'solver',side_effect=AssertionError('unexpected GPU')):
                self.assertEqual(qualification.replay(self.doc, scope),0)
            item = qualification.receipt(self.doc,'123','solver',tier=1)
            self.assertEqual((item['requests'],item['scored_correct'],item['scored_incorrect']),
                             (20,8,4))
            self.assertEqual(read(scope/'replay.json')['new_http_requests'],0)
            self.assertEqual(file_hash(src/'qualification.json'),self.doc['recovery']['receipts']['solver']['sha256'])
            self.assertFalse(verify(read(src/'qualification.json'))['passed'])
            original_path = scope.parent/'224300'
            original_path.mkdir()
            (original_path/'qualification.json').write_bytes((src/'qualification.json').read_bytes())
            with self.assertRaisesRegex(ValueError,'differs or failed'):
                qualification.receipt(self.doc,'224300','solver',tier=1)

    def test_paired_handoff_uses_original_receipt_and_recovery_root(self):
        handoff = verify(read(Path('shared_reports/linear_probe/8b-handoff-c552742.json')))
        with patch.object(paired,'run_analysis',return_value=seal(dict(manifest=protocol.SOURCE, cohort={}))) as target:
            value = paired.analyze(self.doc,handoff)
        self.assertEqual(value['manifest'],self.doc['fingerprint'])
        self.assertEqual(target.call_args.kwargs['root'],protocol.ROOT/self.doc['fingerprint'])
        self.assertEqual(target.call_args.args[0]['fingerprint'],protocol.SOURCE)
        self.assertEqual(len(handoff['accepted']),1988)

    def test_controls_dag_uses_recovery_scripts(self):
        graph = {t.key:t for t in schedule.graph(protocol.ARMS)}
        self.assertFalse(graph['v1'].parents)
        self.assertIn('controls1',graph['analyze'].parents)
        self.assertEqual(len(graph['fit'].parents),40)
        command = schedule.command(self.doc,Path('approval.json'),graph['controls1'],['101','102'])
        self.assertIn('--dependency=afterok:101:102',command)
        self.assertIn(str(protocol.HERE/'gpu.sbatch'),command)

    def test_dispatch_uses_persisted_job_without_duplicate_submission(self):
        with TemporaryDirectory() as tmp, patch.object(protocol,'ROOT',Path(tmp)):
            root = Path(tmp)/self.doc['fingerprint']
            root.mkdir()
            approval = dict(arms=list(protocol.ARMS),fingerprint='approved')
            ledger = dict(approval='approved',tasks={
                'v1':dict(job='7',argv=['submitted-before']),
            })
            (root/'submission.json').write_text(json.dumps(ledger))
            chosen = [t for t in schedule.graph(protocol.ARMS) if t.key=='v1']
            with patch.dict('os.environ',{'SLURM_JOB_ID':'100'},clear=False), \
                 patch.object(schedule.run,'cpu'), patch.object(schedule,'graph',return_value=chosen), \
                 patch.object(schedule.submit,'queue',return_value=set()), \
                 patch.object(schedule.submit,'status',return_value={'7':('COMPLETED','0:0')}), \
                 patch.object(schedule.submit,'output',return_value='50') as cmd:
                self.assertEqual(schedule.dispatch(self.doc,root/'approval.json',approval,True),0)
                self.assertEqual(cmd.call_count,1)  # QoS query only.
            self.assertEqual(read(root/'submission.json'),ledger)

    def test_live_panel_grading_failure_can_resume_on_cpu(self):
        src, _ = qualification.source_receipt(self.doc,'solver')
        rows = {r['id']:r for r in self.doc['test']}
        archived = [read(src/f'response-{i:02}.json') for i in range(20)]
        fixtures = [(x['arm'], rows[x['id']], x['request'],
                     x['response']['usage']['prompt_tokens'], x['stress']) for x in archived]

        def create(**query):
            original = next(x['response']['raw_response'] for x in archived if x['request']==query)
            return SimpleNamespace(model_dump=lambda **_:original)

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with TemporaryDirectory() as tmp, patch.object(qualification,'ROOT',Path(tmp)), \
             patch.object(qualification,'panel',return_value=fixtures):
            jobs = Path(tmp)/self.doc['fingerprint']/'jobs'
            baseline = jobs/'124'
            baseline.mkdir(parents=True)
            self.assertEqual(qualification.replay(self.doc,baseline),0)
            live = jobs/'125'
            live.mkdir()
            for name in ('allocation.json','devices.json','memory.json','server.log',
                         'outlines-cache.json','runtime-preflight.json'):
                (live/name).write_bytes((src/name).read_bytes())
            (live/'cgroup-memory.json').write_text('{}')
            server = read(src/'server.json')
            server['argv'][server['argv'].index('--max-num-seqs')+1] = '2'
            (live/'server.json').write_text(json.dumps(server))

            with patch.object(qualification.telemetry,'solver',return_value=nullcontext((client,None))), \
                 patch.object(scoring,'score',side_effect=scoring.GraderError('outside grader unavailable')):
                self.assertEqual(qualification.solver(self.doc,live,34300,2,'124'),3)
            self.assertEqual(qualification.summarize(live)['grader_errors'],20)
            resumed = jobs/'126'
            resumed.mkdir()
            with patch.object(qualification.telemetry,'solver',side_effect=AssertionError('unexpected GPU')):
                self.assertEqual(qualification.replay_grading_failure(self.doc,resumed,'125',2),0)
            item = qualification.receipt(self.doc,'126','solver',tier=2)
            self.assertEqual(item['previous'],'124')
            self.assertEqual((item['requests'], item['scored_correct'], item['scored_incorrect']),(20,8,4))
            self.assertEqual(read(resumed/'rescore.json')['new_http_requests'],0)
