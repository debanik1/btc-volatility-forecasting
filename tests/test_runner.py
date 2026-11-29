"""The pipeline must identify its own new output and reject unsuccessful stages."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SCRIPT=Path(__file__).resolve().parents[1]/'scripts/run_pipeline.py'
spec=importlib.util.spec_from_file_location('runner',SCRIPT)
runner=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class OutputDiscoveryChecks(unittest.TestCase):
    def test_identifies_new_directory_instead_of_newest_old_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent=Path(temporary)
            (parent/'9999_older_run').mkdir()
            def finish(*args,**kwargs):
                new=parent/'0001_our_run'
                new.mkdir()
                (new/'status.json').write_text(json.dumps({'status':'SUCCESS'}))
            with patch.object(runner.subprocess,'run',side_effect=finish):
                result=runner.run_stage('example.py',[],parent,['status.json'])
            self.assertEqual(Path(result).name,'0001_our_run')

    def test_failed_status_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent=Path(temporary)
            def finish(*args,**kwargs):
                new=parent/'failed_run'
                new.mkdir()
                (new/'status.json').write_text(json.dumps({'status':'FAILED'}))
            with patch.object(runner.subprocess,'run',side_effect=finish):
                with self.assertRaisesRegex(RuntimeError,'Unsuccessful stage'):
                    runner.run_stage('example.py',[],parent,['status.json'])


if __name__=='__main__':
    unittest.main()
