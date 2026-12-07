"""제출 노트북이 외부 코드 ZIP 없이 코드·라벨·실행 설정을 복원하는지 검사합니다."""
import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from build_submission_notebook import SOURCES, make_notebook


class SubmissionNotebookTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.project = self.root/'project'
        self.project.mkdir()
        self.nb = make_notebook(ROOT)
        self.ns = {'PROJECT': self.project, 'Path': Path}
        with contextlib.redirect_stdout(io.StringIO()):
            for cell in self.nb.cells:
                tags = cell.metadata.get('tags', [])
                if 'embed_source' in tags or 'embed_data' in tags:
                    exec(compile(cell.source, '<embedded-cell>', 'exec'), self.ns)

    def cell(self, tag):
        return next(c.source for c in self.nb.cells if tag in c.metadata.get('tags', []))

    def upload_function(self):
        tree = ast.parse(self.cell('upload_sample'))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        exec(compile(ast.Module(body=functions, type_ignores=[]), '<upload-function>', 'exec'), self.ns)
        return self.ns['prepare_sample_archive']

    def test_restores_existing_model_code_and_exact_label_bytes(self):
        for name, _ in SOURCES:
            actual = (self.project/name).read_text(encoding='utf-8')
            self.assertEqual(actual, (ROOT/name).read_text(encoding='utf-8-sig'))
            ast.parse(actual)
        for name in ['보행불편_라벨링.csv', '보행불편_3항목_평가명세.json']:
            self.assertEqual((self.project/name).read_bytes(), (ROOT/name).read_bytes())
        sources = '\n'.join(c.source for c in self.nb.cells if c.cell_type=='code')
        self.assertNotIn('pathway_three_field_code.zip', sources)
        self.assertNotIn('00_먼저읽어주세요', sources)

    def test_training_uses_current_4b_three_field_profile(self):
        result = self.root/'results'
        seen = []

        def run(command, log):
            seen.append(command)
            result.mkdir()
            (result/'run_metadata.json').write_text(json.dumps({
                'status':'complete', 'task':'three-fields',
                'training_images':50, 'held_out_images':10}), encoding='utf-8')
            (result/'학습결과.md').write_text('fixture report', encoding='utf-8')

        self.ns.update(PYTHON=sys.executable, RESULT=result, RUN_ROOT=self.root,
                       run_logged=run, os=__import__('os'))
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(self.cell('train'), '<train-cell>', 'exec'), self.ns)
        command = seen[0]
        for option, value in [('--model-family','qwen3-4b'), ('--task','three-fields'),
                              ('--epochs','3'), ('--learning-rate','0.00005')]:
            self.assertEqual(command[command.index(option)+1], value)
        self.assertEqual(command[command.index('--evaluation-manifest')+1],
                         str(self.project/'보행불편_3항목_평가명세.json'))

    def test_upload_rejects_source_zip_instead_of_raw_sample(self):
        bad = self.root/'source.zip'
        with zipfile.ZipFile(bad, 'w') as z:
            z.writestr('notebook.ipynb', '{}')
        self.ns['run_logged'] = lambda *args: self.fail('잘못된 ZIP으로 준비 코드를 실행하면 안 됩니다.')
        with self.assertRaisesRegex(ValueError, '원본 sample.zip'):
            self.upload_function()(bad)

    def test_raw_sample_prepares_50_training_and_10_evaluation_files(self):
        import csv
        with (self.project/'보행불편_라벨링.csv').open(encoding='utf-8-sig', newline='') as stream:
            training = list(csv.DictReader(stream))
        path = self.project/'보행불편_3항목_평가명세.json'
        evaluation = json.loads(path.read_text(encoding='utf-8'))
        sample = self.root/'sample.zip'
        with zipfile.ZipFile(sample, 'w') as z:
            for row in training:
                z.writestr('bbox/'+row['image_name'], ('fixture-train-'+row['image_name']).encode())
            for row in evaluation['records']:
                data = ('fixture-eval-'+row['image_name']).encode()
                row['sha256'] = hashlib.sha256(data).hexdigest()
                z.writestr(row['source_member'], data)
        path.write_text(json.dumps(evaluation), encoding='utf-8')
        self.ns.update(PYTHON=sys.executable, RUN_ROOT=self.root)
        self.ns['run_logged'] = lambda command, log: subprocess.run(
            command, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        colab = types.ModuleType('google.colab')
        colab.files = types.SimpleNamespace(upload=lambda: {'sample.zip': sample.read_bytes()})
        with patch.dict(sys.modules, {'google': types.ModuleType('google'), 'google.colab': colab}), \
             contextlib.redirect_stdout(io.StringIO()):
            exec(compile(self.cell('upload_sample'), '<upload-cell>', 'exec'), self.ns)
        self.assertEqual((self.root/'uploaded_sample.zip').read_bytes(), sample.read_bytes())
        self.assertEqual(len(list((self.project/'data/selected').glob('*.jpg'))), 50)
        self.assertEqual(len(list((self.project/'data/evaluation').glob('*.jpg'))), 10)

    def test_demo_displays_real_prediction_records(self):
        result = self.root/'results'
        result.mkdir()
        self.ns['RESULT'] = result
        for stage in ['before', 'after']:
            (result/(stage+'_predictions.json')).write_text(json.dumps([{
                'image_name':'MP_SEL_PN000644.jpg', 'split':'held_out_source_group',
                'prediction':'관찰: '+stage+' fixture'}]), encoding='utf-8')
        output = io.StringIO()
        with patch('IPython.display.Image', return_value='fixture image'), \
             patch('IPython.display.display') as display, contextlib.redirect_stdout(output):
            exec(compile(self.cell('demo'), '<demo-cell>', 'exec'), self.ns)
        display.assert_called_once_with('fixture image')
        self.assertIn('학습 전 설명:\n관찰: before fixture', output.getvalue())
        self.assertIn('학습 후 설명:\n관찰: after fixture', output.getvalue())


if __name__ == '__main__':
    unittest.main()
