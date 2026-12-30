import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
import pokemon_api
from detection import tiles
from capture_store import CaptureStore


class CacheTests(unittest.TestCase):
    def test_custom_reference_offline(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            image = np.full((20, 24, 3), (20, 90, 180), np.uint8)
            ok, data = cv2.imencode('.png', image)
            self.assertTrue(ok)
            source = base / 'sample.png'
            source.write_bytes(data.tobytes())
            with patch.object(pokemon_api, 'CACHE', base / 'cache'):
                path = pokemon_api.add_reference('Mareep', source)
                self.assertTrue(path.is_file())
                with patch.object(pokemon_api, 'fetch', side_effect=OSError('offline')):
                    refs = pokemon_api.references('mareep')
                self.assertEqual(len(refs), 1)
                self.assertEqual(refs[0].image.shape, image.shape)

    def test_tiles_cover_screen(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        coverage = np.zeros(frame.shape[:2], np.uint8)
        for x, y, tile in tiles(frame):
            h, w = tile.shape[:2]
            coverage[y:y+h, x:x+w] = 1
        self.assertTrue(coverage.all())
        self.assertLessEqual(len(tiles(frame)), 24)

    def test_capture_latch(self):
        with tempfile.TemporaryDirectory() as temp:
            store = CaptureStore(temp, 'Mareep')
            crop = np.full((20, 24, 3), 90, np.uint8)
            first = store.observe(crop)
            self.assertTrue(first.is_file())
            self.assertIsNone(store.observe(crop))
            store.observe(None)
            self.assertIsNone(store.observe(crop))
            for _ in range(3):
                store.observe(None)
            self.assertTrue(store.observe(crop).is_file())
            self.assertEqual(len(list(Path(temp).glob('*.png'))), 2)


if __name__ == '__main__':
    unittest.main()
