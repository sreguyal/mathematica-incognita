"""Offline tests for standard recovery without duplicate accepted batch work."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from equational.inference.batch import PipelineClient,BatchPending
from equational.inference.execution import RequestJob,ExecutionSettings,ModelExecutionSettings
from equational.inference.openrouter import _completion_from_payload,request_payload
from equational.inference.records import ModelRequest,RequestKind,OutputBudget,BudgetUnit
from equational.persistence import digest,write_json


class Service:
    def __init__(self):self.calls=[];self.posts=[]
    def complete(self,request,*,model,on_response=None,**kwargs):
        self.calls.append(request)
        raw=dict(id='fake',model=model,choices=[dict(finish_reason='stop',message=dict(role='assistant',content='true'))],
                 usage=dict(prompt_tokens=3,completion_tokens=2,total_tokens=5,cost=.01))
        if on_response:on_response(raw)
        return _completion_from_payload(request,model,raw)
    def batch(self,method,batch_id=None,payload=None):
        if method=='POST':
            self.posts.append(payload)
            raise AssertionError('No batch submission is allowed')
        return dict(id=batch_id,model='model',status='in_progress',results=None)


def key(job):return digest((job.model,job.session_id,job.stage,job.question_index))

def job(index):
    return RequestJob('session','model','assisted',index,
                      ModelRequest(RequestKind.ASSISTED_ANSWER,f'Question {index}',OutputBudget(10000,BudgetUnit.TOKENS)))

def batch(root,name,job,accepted=False):
    record=dict(state='submitted' if accepted else 'rejected',submitted_at='2026-11-12T00:00:00+00:00',
                model='model',session_id='session',stage='assisted',status_code=None if accepted else 402,
                requests=[dict(custom_id=key(job),body=request_payload(job.request,'model'))])
    if accepted:record['remote']=dict(id='accepted',status='in_progress')
    write_json(root/'batches'/f'{name}.json',record)


class StandardUnsubmittedTests(unittest.TestCase):
    def test_rejected_and_never_submitted_use_standard_and_survive_normal_resume(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);service=Service();accepted,rejected,new=[job(i) for i in range(3)]
            batch(root,'accepted',accepted,True);batch(root,'rejected',rejected)
            settings=ExecutionSettings();config=ModelExecutionSettings()
            pipeline=PipelineClient(service,root,batch_answers=True,standard_unsubmitted={key(rejected),key(new)})
            pipeline.refresh()
            with self.assertRaises(BatchPending):pipeline.execute_job(accepted,config,settings,root)
            for selected in [rejected,new]:
                self.assertEqual(pipeline.execute_job(selected,config,settings,root).status,'succeeded')
            pipeline.submit()
            self.assertEqual(len(service.calls),2);self.assertEqual(service.posts,[])
            # A normal old launcher must honor saved routing, including work that
            # never had a rejected batch manifest at all.
            replay=PipelineClient(service,root,batch_answers=True);replay.refresh()
            for selected in [rejected,new]:
                self.assertEqual(replay.execute_job(selected,config,settings,root).status,'succeeded')
            replay.submit();self.assertEqual(len(service.calls),2);self.assertEqual(service.posts,[])
            with self.assertRaisesRegex(ValueError,'request changed'):
                replay.execute_job(replace(new,request=replace(new.request,prompt='changed')),config,settings,root)

    def test_accepted_and_unknown_submissions_are_not_sent_on_standard(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);service=Service();accepted=job(0)
            batch(root,'accepted',accepted,True)
            client=PipelineClient(service,root,batch_answers=True,standard_unsubmitted={key(accepted)})
            client.refresh()
            with self.assertRaisesRegex(ValueError,'accepted or uncertain'):
                client.execute_job(accepted,ModelExecutionSettings(),ExecutionSettings(),root)
            self.assertEqual(service.calls,[])
            path=root/'batches/accepted.json';record=json.loads(path.read_text());record['state']='submitting'
            write_json(path,record)
            with self.assertRaisesRegex(ValueError,'outcome is unknown'):client.refresh()

    def test_standard_recovery_never_posts_unselected_work(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);service=Service()
            client=PipelineClient(service,root,batch_answers=True,standard_unsubmitted={'some-other-job'})
            with self.assertRaises(BatchPending):
                client.execute_job(job(0),ModelExecutionSettings(),ExecutionSettings(),root)
            client.submit()
            self.assertEqual(service.posts,[])


if __name__=='__main__':unittest.main()
