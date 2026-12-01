import asyncio
import json

from evaluation.experiment_runtime import write_json
from scripts import complete_drb2_rubrics as module


def test_keyed_response_expands_only_known_IDs_and_exact_report_references():
    rubric=[{'id':'analysis:6','dimension':'analysis','text':'Explain.'}]
    value={'analysis:6':{'score':0,'partial':False,'reason':'Absent','evidence':['R00001']}}
    parsed=module.normalize_response(value,rubric,'**Original**\n')
    assert parsed['items']==[{'id':'analysis:6','dimension':'analysis','score':0,
                              'partial':False,'reason':'Absent','evidence':['**Original**\n']}]
    assert module.normalize_response({'analysis:6':{'id':'analysis:7'}},rubric,'Report')['items']==[]
    alternate={'rubric':[{'id':'analysis:6','dimension':'analysis','score':0,
                          'partial':False,'reason':'Absent','evidence':[]}]}
    assert module.normalize_response(alternate,rubric,'Report')['items']==alternate['rubric']


def fixture_source(tmp_path, monkeypatch):
    monkeypatch.setattr(module, 'get_env', lambda name: 'fixed-judge')
    source = tmp_path/'source';root = tmp_path/'completed'
    cases = [{'id':str(i), 'query':'Explain A.',
              'rubric':{d:['A is explained.'] for d in module.DIMENSIONS}} for i in range(30)]
    write_json(source/'datasets/drb2_cases.json',cases)
    write_json(source/'manifest.json',{})
    raw = {'id':'analysis:1','dimension':'analysis','text':'A is explained.', 'status':'scored',
           'score':0,'partial':False,'reason':'Absent','evidence':[],'eligible':True}
    for case in cases:
        for method in module.METHODS:
            items = [{**raw,'id':d+':1','dimension':d} for d in module.DIMENSIONS] if case['id']!='0' else []
            record = {'case_id':case['id'],'method':method,'status':'completed',
                      'report':{'content':'A works.'},'evaluation':{'rubrics':{'items':items},
                      'history':[{'name':'rubrics','previous':{'items':[{**raw,'score':1,'evidence':['A works.']}]}}]}}
            write_json(source/'records/drb2'/f'{case["id"]}__{method}.json',record)
    return source, root


def test_completion_keeps_valid_zero_and_only_requests_missing_items(tmp_path,monkeypatch):
    source,root = fixture_source(tmp_path,monkeypatch)
    before = {p:p.read_bytes() for p in (source/'records/drb2').glob('*.json')}
    module.prepare(source,root)
    initial = module.export(root)
    assert initial['scored']==348
    calls = []

    class Client:
        async def close(self):pass

    class Transport:
        model='fixed-judge';blocked=None;client=Client()
        def __init__(self,root):pass
        async def __call__(self,system,user,max_tokens):
            payload=json.loads(user);calls.append(module.CALL_CONTEXT.get())
            return {'value':{'items':[{**r,'score':1,'partial':False,'reason':'Supported',
                                      'evidence':['A works.']} for r in payload['rubric']]},'usage':{}}

    monkeypatch.setattr(module,'CompletionTransport',Transport)
    asyncio.run(module.run(root))
    final = module.export(root)
    assert final['state']=='complete' and final['scored']==360
    assert len(calls)==4 and all(call['case_id']=='0' for call in calls)
    for method in module.METHODS:
        frozen=json.loads((root/'records/drb2'/f'1__{method}.json').read_text())
        assert frozen['evaluation']['rubrics']['items'][0]['score']==0
    assert all(p.read_bytes()==raw for p,raw in before.items())
