"""별도 평가 사진이 학습에 섞이는 경우와 잘못된 원본 그룹을 거부하는지 검사합니다."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from three_field_task import load_evaluation

class EvaluationSplitTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        for folder in ['selected','evaluation']:
            (self.root/'data'/folder).mkdir(parents=True)
        (self.root/'data/selected/train.jpg').write_bytes(b'training')
        (self.root/'data/evaluation/eval.jpg').write_bytes(b'evaluation')
        self.rows=[{'image_name':'train.jpg'}]
        self.document={'scene_review_completed':True,'training_source_groups':['train-source'],
                       'evaluation_source_groups':['eval-source'],'evaluation_images':1,
                       'records':[{'image_name':'eval.jpg','source_group':'eval-source',
                                   'sha256':hashlib.sha256(b'evaluation').hexdigest(),
                                   'observation':'관찰','possible_impact':'영향','limitation':'한계'}]}
        self.path=self.root/'evaluation.json'
    def save(self):
        self.path.write_text(json.dumps(self.document),encoding='utf-8')
    def test_separate_source_is_accepted(self):
        self.save()
        rows,_=load_evaluation(self.root,self.path,self.rows)
        self.assertEqual(len(rows),1)
    def test_same_source_is_rejected(self):
        self.document['evaluation_source_groups']=['train-source']
        self.save()
        with self.assertRaises(ValueError): load_evaluation(self.root,self.path,self.rows)
    def test_renamed_training_photo_is_rejected(self):
        (self.root/'data/evaluation/eval.jpg').write_bytes(b'training')
        self.document['records'][0]['sha256']=hashlib.sha256(b'training').hexdigest()
        self.save()
        with self.assertRaises(ValueError): load_evaluation(self.root,self.path,self.rows)
    def test_changed_photo_is_rejected(self):
        (self.root/'data/evaluation/eval.jpg').write_bytes(b'changed')
        self.save()
        with self.assertRaises(ValueError): load_evaluation(self.root,self.path,self.rows)

if __name__=='__main__': unittest.main()
