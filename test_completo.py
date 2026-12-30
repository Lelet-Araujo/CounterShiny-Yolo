import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from baixar_sprites import group_visual_duplicates
from detection import Detector
from gerar_dataset import build


class Tensor:
    def __init__(self, values):
        self.values = np.array(values)
        self.data = self

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class Prediction:
    def __init__(self, values):
        self.probs = Tensor(values)


class Classifier:
    def __init__(self, values):
        self.values = values
        self.count = 0

    def predict(self, crops, **kwargs):
        self.count = len(crops)
        return [Prediction(self.values) for _ in crops]


class CompleteTests(unittest.TestCase):
    def test_visual_groups_and_repeatable_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = [{'id': i, 'name': name} for i, name in
                       ((1, 'alpha'), (2, 'alpha-form'), (3, 'beta'))]
            (root/'catalogue.json').write_text(json.dumps(entries), encoding='utf-8')
            for entry in entries:
                sprite = np.zeros((20, 20, 4), np.uint8)
                sprite[3:17, 4:16] = (20, 90, 220, 255) if entry['id'] < 3 else (220, 40, 30, 255)
                folder = root/'sprites'/str(entry['id'])
                folder.mkdir(parents=True)
                ok, buf = cv2.imencode('.png', sprite)
                self.assertTrue(ok)
                (folder/'normal.png').write_bytes(buf.tobytes())
            mapping = group_visual_duplicates(root, entries)
            self.assertEqual(mapping['alpha'], mapping['alpha-form'])
            self.assertNotEqual(mapping['alpha'], mapping['beta'])
            generated = build(root, train=2, val=1, scenes=1, size=128)
            self.assertEqual(len(list((generated/'classify/train').glob('*/*.jpg'))), 4)
            labels = list((generated/'detect/labels/train').glob('*.txt'))
            self.assertEqual(len(labels), 2)
            for label in labels:
                for row in label.read_text().splitlines():
                    values = list(map(float, row.split()))
                    self.assertEqual(values[0], 0)
                    self.assertTrue(all(0 < x <= 1 for x in values[1:]))
            first = next((generated/'classify/train').glob('*/*.jpg'))
            content = first.read_bytes()
            build(root, train=2, val=1, scenes=1, size=128)
            self.assertEqual(content, first.read_bytes())
            with self.assertRaises(ValueError):
                build(root, train=3, val=1, scenes=1, size=128)

    def test_classification_rejects_wrong_species_and_deduplicates(self):
        detector = Detector('alpha', [], yolo_conf=.8)
        detector.class_index = 1
        detector.classifier = Classifier([.05, .95])
        frame = np.zeros((100, 100, 3), np.uint8)
        proposals = [(.9, (10, 10, 40, 40)), (.8, (11, 11, 41, 41))]
        match = detector.classify_proposals(frame, proposals)
        self.assertEqual(match.box, (10, 10, 40, 40))
        self.assertEqual(detector.classifier.count, 1)
        detector.classifier = Classifier([.95, .05])
        self.assertIsNone(detector.classify_proposals(frame, proposals))
        detector.classifier = Classifier([.45, .55])
        self.assertIsNone(detector.classify_proposals(frame, proposals))


if __name__ == '__main__':
    unittest.main()
