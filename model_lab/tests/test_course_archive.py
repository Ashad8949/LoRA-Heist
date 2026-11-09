import importlib.util
import tempfile
import unittest
import zipfile
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location('course_archive',
    Path(__file__).resolve().parents[1]/'scripts/inspect_course_archive.py')
archive_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive_module)


class ArchiveBoundaryTests(unittest.TestCase):
    def test_controller_archive_is_labeled_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root/'controller.zip'
            with zipfile.ZipFile(archive,'w') as z:
                z.writestr('controller_plan.json',json.dumps({
                    'test_evaluation':False,'original_book01_adapter_loaded':False}))
            result = archive_module.extract_checked(archive,root/'output',kind='controller')
            self.assertEqual(result['kind'],'controller')
            self.assertNotIn('release_integrity',result)

    def test_development_archive_does_not_claim_release_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root/'dev.zip'
            with zipfile.ZipFile(archive,'w') as z:
                z.writestr('development_plan.json',json.dumps({'split':'dev','test_evaluation':False}))
                z.writestr('selection.json','{}')
            result = archive_module.extract_checked(archive,root/'output',kind='development')
            self.assertEqual(result['kind'],'development')
            self.assertNotIn('release_integrity',result)

    def rejected_before_extraction(self, filename, content, error):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root/'artifacts.zip'
            with zipfile.ZipFile(archive,'w') as z:
                z.writestr(filename,content)
            with self.assertRaisesRegex(ValueError,error):
                archive_module.extract_checked(archive,root/'output')
            self.assertFalse((root/'output').exists())

    def test_path_escape_is_rejected(self):
        self.rejected_before_extraction('../outside.json','{}','Unsafe')

    def test_executed_notebook_is_rejected(self):
        self.rejected_before_extraction('__notebook__.ipynb','{}','Unexpected')

    def test_credential_shaped_value_is_rejected(self):
        self.rejected_before_extraction('config.json','hf_' + 'x'*30,'Credential')

    def test_windows_case_collision_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root/'artifacts.zip'
            with zipfile.ZipFile(archive,'w') as z:
                z.writestr('A.json','{}')
                z.writestr('a.json','{}')
            with self.assertRaisesRegex(ValueError,'duplicate'):
                archive_module.extract_checked(archive,root/'output')
            self.assertFalse((root/'output').exists())


if __name__ == '__main__':
    unittest.main()
