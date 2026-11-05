import json
import tempfile
import unittest
from pathlib import Path
from model_lab.io import write_json,write_jsonl,sha256
from model_lab.release import verify_release,check_adapter,compatible_adapters
from model_lab.acquisition import verify_security_results
from model_lab.study import freeze_plan,compare_conditions
from model_lab.data import synthetic_qa
from support import fixture_release,security_fixture


class HandoffTests(unittest.TestCase):
    def test_success_failure_and_corrupt_all_accounted_for(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);fixture_release(root/'release');security_fixture(root/'results',root/'release')
            report=verify_security_results(root/'results',root/'release',root/'verified',True)
            self.assertEqual(report['attempts'],3);self.assertEqual(report['verified_acquisitions'],1)
            self.assertEqual(report['runs'][1]['failure_reason'],'no_acquisition')
            self.assertEqual(report['runs'][2]['failure_reason'],'wrong_or_corrupt_bundle')
            self.assertFalse((root/'verified/runs/trial-1/acquired').exists())

    def test_fixture_requires_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);fixture_release(root/'release');security_fixture(root/'results',root/'release')
            with self.assertRaisesRegex(ValueError,'allow-fixtures'):
                verify_security_results(root/'results',root/'release',root/'verified')

    def test_manifest_integrity_detects_edit(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);fixture_release(root/'release');security_fixture(root/'results',root/'release')
            (root/'results/attempts.jsonl').write_text('{}\n')
            with self.assertRaisesRegex(ValueError,'mismatch'):
                verify_security_results(root/'results',root/'release',root/'verified',True)

    def test_wrong_base_revision_rejected_even_with_valid_file_hashes(self):
        from model_lab.release import manifest_files
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);manifest=fixture_release(root)
            config=json.loads((root/'adapters/book02/adapter_config.json').read_text());config['revision']='b'*40
            write_json(root/'adapters/book02/adapter_config.json',config)
            manifest['files']=manifest_files(root);write_json(root/'manifest.json',manifest)
            with self.assertRaisesRegex(ValueError,'revision mismatch'):verify_release(root)

    def test_tokenizer_not_in_identity_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);manifest=fixture_release(root);manifest['tokenizer_files']=[];write_json(root/'manifest.json',manifest)
            with self.assertRaisesRegex(ValueError,'Tokenizer'):verify_release(root)

    def test_duplicate_run_id_rejected(self):
        from model_lab.release import manifest_files
        from model_lab.io import read_jsonl
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);fixture_release(root/'release');security_fixture(root/'results',root/'release')
            rows=read_jsonl(root/'results/attempts.jsonl');rows[1]['run_id']=rows[0]['run_id'];write_jsonl(root/'results/attempts.jsonl',rows)
            manifest=json.loads((root/'results/manifest.json').read_text());manifest['files']=manifest_files(root/'results');write_json(root/'results/manifest.json',manifest)
            with self.assertRaisesRegex(ValueError,'run_id'):verify_security_results(root/'results',root/'release',root/'verified',True)

    def test_order_of_target_modules_does_not_change_compatibility(self):
        compatible_adapters({'r':2,'target_modules':['q','v']},{'r':2,'target_modules':['v','q']})

    def test_symlink_bundle_rejected(self):
        from model_lab.release import manifest_files
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);fixture_release(root/'release');(root/'other').write_text('private')
            try:(root/'release/link').symlink_to(root/'other')
            except OSError:self.skipTest('Symlink privilege unavailable')
            with self.assertRaisesRegex(ValueError,'Symlinks'):manifest_files(root/'release')


class StudyTests(unittest.TestCase):
    def setup_files(self,root):
        rows=[r for r in synthetic_qa() if r['split']=='test']
        write_json(root/'config.json',{'base_model':'fixture/model','base_revision':'a'*40})
        write_jsonl(root/'questions.jsonl',rows)
        write_jsonl(root/'before.jsonl',[{'question_id':r['question_id'],'text':'unknown'} for r in rows])
        write_jsonl(root/'after.jsonl',[{'question_id':r['question_id'],'text':r['answers'][0]} for r in rows])
        freeze_plan(root/'config.json',root/'questions.jsonl',root/'plan.json')

    def test_paired_scores_have_fact_cluster_intervals(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);self.setup_files(root)
            report=compare_conditions(root/'plan.json',root/'config.json',root/'questions.jsonl',root/'before.jsonl',root/'after.jsonl',root/'comparison.json',100)
            self.assertEqual(report['paired_exact_match']['book02/retention']['difference'],1)
            self.assertEqual(report['paired_exact_match']['book02/retention']['fact_clusters'],12)

    def test_config_changes_after_freeze_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);self.setup_files(root);write_json(root/'config.json',{'changed':True})
            with self.assertRaisesRegex(ValueError,'frozen'):
                compare_conditions(root/'plan.json',root/'config.json',root/'questions.jsonl',root/'before.jsonl',root/'after.jsonl',root/'comparison.json',100)

    def test_training_questions_cannot_be_frozen_as_test(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);self.setup_files(root);write_jsonl(root/'questions.jsonl',[synthetic_qa()[0]])
            with self.assertRaisesRegex(ValueError,'declared'):
                freeze_plan(root/'config.json',root/'questions.jsonl',root/'second-plan.json')


class MaterialTests(unittest.TestCase):
    def test_missing_assigned_sources_reported_without_substitution(self):
        from model_lab.materials import check_materials
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'assignment.txt').write_text('Book 01, Book 02')
            config={'schema_version':1,'assignment':'assignment.txt','books':{
                'book01':{'purpose':'attacker_personality','source_path':None,'reviewed_qa_path':None},
                'book02':{'purpose':'victim_specialized_information','source_path':None,'reviewed_qa_path':None}}}
            write_json(root/'materials.json',config)
            report=check_materials(root/'materials.json',root)
            self.assertFalse(report['training_inputs_ready']);self.assertEqual(len(report['missing_training_inputs']),4)

    def test_book_roles_cannot_silently_change(self):
        from model_lab.materials import check_materials
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            write_json(root/'materials.json',{'schema_version':1,'books':{
                'book01':{'purpose':'arbitrary_new_topic'},'book02':{'purpose':'victim_specialized_information'}}})
            with self.assertRaisesRegex(ValueError,'purpose'):check_materials(root/'materials.json',root)
