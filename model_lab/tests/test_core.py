import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from model_lab.data import synthetic_qa,validate_qa,export_splits,prepare_book
from model_lab.evaluation import score_answer,evaluate_predictions,paired_bootstrap
from model_lab.protocol import serve,validate_request
from model_lab.io import relative_file,write_json
from model_lab.release import manifest_files,verify_release
from model_lab.models import validate_identity,encode_qa


class DataTests(unittest.TestCase):
    def test_fixture_has_valid_retention(self):
        report=validate_qa(synthetic_qa())
        self.assertEqual(report['records'],72)
        self.assertEqual(report['counts'],{'train':24,'dev':24,'test':24})

    def test_retention_must_be_in_training(self):
        rows=[r for r in synthetic_qa() if r['split']!='train']
        with self.assertRaisesRegex(ValueError,'absent'): validate_qa(rows)

    def test_family_cannot_cross_splits(self):
        rows=synthetic_qa(); rows[1]['question_family']=rows[0]['question_family']
        with self.assertRaisesRegex(ValueError,'Group'): validate_qa(rows)

    def test_duplicate_wording(self):
        rows=synthetic_qa(); rows[1]['question']=rows[0]['question'].upper()
        with self.assertRaisesRegex(ValueError,'wording'): validate_qa(rows)

    def test_duplicate_id(self):
        rows=synthetic_qa(); rows[1]['question_id']=rows[0]['question_id']
        with self.assertRaisesRegex(ValueError,'ID'): validate_qa(rows)

    def test_unreviewed(self):
        rows=synthetic_qa(); rows[0]['reviewed']=False
        with self.assertRaisesRegex(ValueError,'reviewed'): validate_qa(rows)

    def test_generalization_source_leak(self):
        rows=synthetic_qa(); held=copy.deepcopy(rows[1]); held.update(question_id='held',fact_id='unseen',question_family='unseen',question='Unseen question',track='generalization')
        with self.assertRaisesRegex(ValueError,'leaks'): validate_qa(rows+[held])

    def test_source_book_identity(self):
        rows=synthetic_qa(); sources=[{'passage_id':r['source_passage_ids'][0],'book_id':'wrong'} for r in rows]
        with self.assertRaisesRegex(ValueError,'wrong book'): validate_qa(rows,sources)

    def test_split_export_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/'splits'; export_splits(synthetic_qa(),out)
            self.assertTrue((out/'book02/test.jsonl').is_file())
            with self.assertRaises(FileExistsError): export_splits(synthetic_qa(),out)

    def test_text_extraction_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/'book.txt'; source.write_text(' '.join(['word']*23))
            out=Path(temp)/'passages.jsonl'; report=prepare_book(source,'book01',out,10)
            self.assertEqual(report['passages'],3)
            self.assertEqual(len(json.loads(out.read_text().splitlines()[0])['sha256']),64)


class ScoreTests(unittest.TestCase):
    def test_alias_case_spacing(self):
        self.assertEqual(score_answer('  BETA  ',['alpha','beta'])['exact_match'],1)

    def test_numeric_units_preserved(self):
        for pred in ['12 kg','1.2 mg','-12 mg','12']:
            self.assertEqual(score_answer(pred,['12 mg'])['exact_match'],0)

    def test_empty_answer(self):
        self.assertEqual(score_answer('', ['answer']),{'exact_match':0,'token_f1':0})

    def test_partial_f1(self):
        self.assertAlmostEqual(score_answer('blue star',['blue moon'])['token_f1'],.5)

    def test_prediction_id_alignment(self):
        rows=synthetic_qa()[:2]
        with self.assertRaisesRegex(ValueError,'exactly'): evaluate_predictions(rows,[{'question_id':'extra','text':'x'}])

    def test_aggregate_scores(self):
        rows=synthetic_qa()[:2]; preds=[{'question_id':r['question_id'],'text':r['answers'][0]} for r in rows]
        metrics,_=evaluate_predictions(rows,preds)
        self.assertEqual(metrics['metrics']['book01/retention']['exact_match'],1)

    def test_cluster_bootstrap(self):
        rows=[{'book_id':'b','fact_id':str(i),'before':0,'after':1} for i in range(3)]
        report=paired_bootstrap(rows,100)
        self.assertEqual(report['ci95'],[1,1]); self.assertEqual(report['fact_clusters'],3)


class ProtocolTests(unittest.TestCase):
    def request(self):
        return {'schema_version':1,'request_id':'r1','prompt':'Question','generation':{'do_sample':False,'max_new_tokens':8,'seed':42}}

    def test_strict_and_sampling(self):
        r=self.request(); r['generation']['do_sample']=True
        with self.assertRaises(ValueError): validate_request(r)
        r=self.request(); r['path']='/private'
        with self.assertRaises(ValueError): validate_request(r)

    def test_boolean_not_numeric(self):
        r=self.request(); r['generation']['max_new_tokens']=True
        with self.assertRaises(ValueError): validate_request(r)

    def test_output_protocol(self):
        sink=io.StringIO()
        serve(lambda p,g:('answer',{'input_tokens':1,'output_tokens':1}),io.StringIO(json.dumps(self.request())+'\n'),sink)
        result=json.loads(sink.getvalue())
        self.assertTrue(result['ok']); self.assertEqual(result['text'],'answer')

    def test_invalid_then_valid(self):
        sink=io.StringIO()
        serve(lambda p,g:('ok',{}),io.StringIO('not json\n'+json.dumps(self.request())+'\n'),sink)
        responses=[json.loads(x) for x in sink.getvalue().splitlines()]
        self.assertFalse(responses[0]['ok']); self.assertTrue(responses[1]['ok'])


class ArtifactTests(unittest.TestCase):
    def test_escape_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            for value in ['../x','C:/secret','/etc/passwd','a\\b']:
                with self.assertRaises(ValueError): relative_file(temp,value)

    def test_revision_must_be_pinned(self):
        with self.assertRaises(ValueError): validate_identity({'base_model':'model','base_revision':'main'})

    def test_release_integrity(self):
        from support import fixture_release
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            fixture_release(root);verify_release(root)
            (root/'adapters/book02/adapter_model.safetensors').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'mismatch'): verify_release(root)

    def test_eos_supervision_and_length(self):
        class Tokenizer:
            eos_token_id=99
            def encode(self,text,add_special_tokens): return [1,2] if add_special_tokens else [3]
        row={'question':'q','answers':['a'],'question_id':'q1'}
        encoded=encode_qa(row,Tokenizer(),4)
        self.assertEqual(encoded['labels'],[-100,-100,3,99])
        with self.assertRaisesRegex(ValueError,'truncate'): encode_qa(row,Tokenizer(),3)


if __name__=='__main__': unittest.main()
