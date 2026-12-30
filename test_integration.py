"""Testes opcionais. SHINY_LIVE_TESTS=1 habilita a PokéAPI.
SHINY_DATASET aponta opcionalmente para a pasta train original com imagens e rótulos.
"""
import os
from pathlib import Path
import time
import unittest
import cv2
import numpy as np
from detection import Detector
from pokemon_api import catalogue, normalize, references


@unittest.skipUnless(os.environ.get('SHINY_LIVE_TESTS') == '1', 'API ao vivo opcional')
class ApiTests(unittest.TestCase):
    def test_species_and_visual_match(self):
        names = catalogue(refresh=True)
        self.assertIn('pikachu', names)
        pikachu = references('pikachu')
        bulbasaur = references('bulbasaur')
        sprite = next(r for r in pikachu if r.label == 'hg-front_default')
        frame = np.full((240, 320, 3), 110, dtype=np.uint8)
        h, w = sprite.mask.shape
        region = frame[60:60+h, 80:80+w]
        region[sprite.mask > 0] = sprite.image[sprite.mask > 0]
        start = time.perf_counter()
        positive = Detector('pikachu', [sprite], match_threshold=0.94).detect(frame)
        elapsed = time.perf_counter() - start
        self.assertIsNotNone(positive)
        self.assertEqual(positive.box, (80, 60, 80+w, 60+h))
        negative = Detector('bulbasaur', bulbasaur[:1], match_threshold=0.94).detect(frame)
        self.assertIsNone(negative)
        print(f'API: {len(names)} nomes; Pikachu localizado em {elapsed:.3f}s; Bulbasaur rejeitado.')


@unittest.skipUnless(os.environ.get('SHINY_DATASET'), 'Dataset anotado opcional')
class YoloTests(unittest.TestCase):
    def test_local_weights(self):
        from ultralytics import YOLO
        model = YOLO(str(Path(__file__).parent / 'models' / 'best.pt'))
        self.assertTrue({'mareep', 'wooper', 'ekans'}.issubset(
            {normalize(v) for v in model.names.values()}))
        directory = Path(os.environ['SHINY_DATASET'])
        samples = [p for p in sorted(directory.iterdir()) if p.suffix.lower() in ('.png', '.jpg')
                   and p.with_suffix('.txt').is_file()][:5]
        self.assertTrue(samples)
        count = 0
        for sample in samples:
            image = cv2.imdecode(np.frombuffer(sample.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            result = model.predict(image, conf=0.25, verbose=False)[0]
            count += len(result.boxes)
        print(f'YOLO: {len(samples)} imagens do treino, {count} caixas a conf >= 0.25.')
        # Pesos antigos podem não generalizar para a tela inteira.
        # Use avaliar.py para medir localização e classe nos exemplos anotados.


if __name__ == '__main__':
    unittest.main()
