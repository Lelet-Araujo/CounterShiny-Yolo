"""Testa o caminho completo em recortes sintéticos positivos e negativos."""
import argparse
import json
import os
from pathlib import Path
import random
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT/'cache/ultralytics'))
os.environ.setdefault('YOLO_OFFLINE', 'true')
from detection import Detector


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sample', type=int, default=24)
    args = p.parse_args()
    groups_path = ROOT/'grupos-visuais.json'
    mapping = json.loads(groups_path.read_text(encoding='utf-8'))
    folders = sorted((ROOT/'datasets/all/generated/classify/val').iterdir())
    folders = [f for f in folders if f.is_dir() and f.name in set(mapping.values())]
    random.Random(42).shuffle(folders)
    folders = folders[:max(2, args.sample)]
    if len(folders) < 2:
        raise RuntimeError('São necessários pelo menos dois grupos.')
    detector = Detector(folders[0].name, [], ROOT/'models/pokemon-detector.pt', yolo_conf=.82,
                        classifier_weights=ROOT/'models/pokemon-classifier.pt', groups_path=groups_path)
    indices = {v: int(k) for k, v in detector.classifier.names.items()}
    positives = negatives = scene_matches = 0
    start = time.perf_counter()
    for i, folder in enumerate(folders):
        detector.class_index = indices[folder.name]
        def read(f):
            return cv2.imdecode(np.frombuffer(next(f.glob('*.jpg')).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        positives += int(detector.detect(read(folder)) is not None)
        negatives += int(detector.detect(read(folders[(i+1) % len(folders)])) is not None)
        base = ROOT/'datasets/all/generated/detect'
        stem = folder.name + '_000'
        scene = cv2.imdecode(np.frombuffer((base/'images/val'/(stem+'.jpg')).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        result = detector.detect(scene)
        _, x, y, w, h = map(float, (base/'labels/val'/(stem+'.txt')).read_text().splitlines()[0].split())
        height, width = scene.shape[:2]
        truth = ((x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height)
        if result:
            a, b, c, d = result.box
            e, f, g, h2 = truth
            intersection = max(0, min(c,g)-max(a,e))*max(0, min(d,h2)-max(b,f))
            union = (c-a)*(d-b)+(g-e)*(h2-f)-intersection
            scene_matches += int(intersection/max(1, union) >= .5)
    report = {'groups': len(folders), 'positive_detected': positives, 'scene_correct_iou_05': scene_matches,
              'negative_accepted': negatives, 'threshold': .82,
              'seconds': round(time.perf_counter()-start, 2),
              'warning': 'Amostra sintética com sprites de origem compartilhados. Não mede desempenho em jogos reais.'}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    (ROOT/'avaliacao-pipeline.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
