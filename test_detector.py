import unittest
import cv2
import numpy as np
from detection import Detector, draw
from pokemon_api import Reference, normalize


class DetectorTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8)
        self.sprite = rng.integers(25, 240, (30, 34, 3), dtype=np.uint8)
        self.mask = np.full((30, 34), 255, np.uint8)
        self.ref = Reference('hg-front_default', self.sprite, self.mask)
        self.detector = Detector('Mareep', [self.ref], match_threshold=0.97)

    def test_exact_sprite_and_crop(self):
        frame = np.zeros((100, 130, 3), np.uint8)
        frame[24:54, 43:77] = self.sprite
        result = self.detector.detect(frame)
        self.assertIsNotNone(result)
        self.assertEqual(result.box, (43, 24, 77, 54))
        self.assertEqual(result.method, 'Sprite')
        self.assertEqual(draw(frame, result, 'Mareep').shape, frame.shape)

    def test_mirror(self):
        frame = np.zeros((100, 130, 3), np.uint8)
        frame[20:50, 30:64] = cv2.flip(self.sprite, 1)
        self.assertEqual(self.detector.detect(frame).box, (30, 20, 64, 50))

    def test_negative(self):
        frame = np.zeros((100, 130, 3), np.uint8)
        self.assertIsNone(self.detector.detect(frame))

    def test_invalid_and_names(self):
        self.assertEqual(normalize('Mr. Mime'), 'mr-mime')
        with self.assertRaises(ValueError):
            self.detector.detect(None)


if __name__ == '__main__':
    unittest.main()
