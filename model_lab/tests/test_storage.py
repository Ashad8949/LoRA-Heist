import tempfile
import unittest
from pathlib import Path
from model_lab.storage import attach_directory


class StorageTests(unittest.TestCase):
    def supported(self,root):
        try:
            (root/'probe-target').mkdir();(root/'probe-link').symlink_to(root/'probe-target',target_is_directory=True)
        except OSError:self.skipTest('Directory symlink privilege unavailable')

    def test_existing_artifacts_preserved_and_linked(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);self.supported(root)
            source=root/'runs';source.mkdir();(source/'result.json').write_text('measured')
            report=attach_directory(source,root/'data-runs')
            self.assertEqual(report['files'],1)
            self.assertEqual((source/'result.json').read_text(),'measured')
            self.assertTrue((root/'runs.before-data-mount/result.json').is_file())
            self.assertTrue(source.is_symlink())

    def test_collision_never_overwrites_existing_destination(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'source';target=root/'target'
            source.mkdir();target.mkdir();(source/'weights').write_text('one');(target/'weights').write_text('two')
            with self.assertRaisesRegex(ValueError,'collision'):attach_directory(source,target)
            self.assertEqual((target/'weights').read_text(),'two')
            self.assertFalse(source.is_symlink())

    def test_repeated_configuration_is_idempotent(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);self.supported(root)
            source=root/'runs';target=root/'data-runs'
            attach_directory(source,target)
            self.assertEqual(attach_directory(source,target)['status'],'already_configured')
