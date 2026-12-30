"""Avalia o classificador em uma amostra sintética de validação separada."""
import argparse
import json
import os
from pathlib import Path
import random

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT/'cache/ultralytics'))
os.environ.setdefault('YOLO_OFFLINE', 'true')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sample', type=int, default=128)
    p.add_argument('--device', default='0')
    args = p.parse_args()
    from ultralytics import YOLO
    model = YOLO(str(ROOT/'models/pokemon-classifier.pt'))
    names = {str(v): int(k) for k, v in model.names.items()}
    folders = sorted((ROOT/'datasets/all/generated/classify/val').iterdir())
    folders = [f for f in folders if f.is_dir() and f.name in names]
    random.Random(42).shuffle(folders)
    folders = folders[:max(1, args.sample)]
    if not folders:
        raise RuntimeError('Nenhuma classe de validação encontrada.')
    correct = accepted = wrong_accepted = 0
    total = 0
    for folder in folders:
        image = cv2.imdecode(np.frombuffer(next(folder.glob('*.jpg')).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        result = model.predict(image, device=args.device, imgsz=224, verbose=False)[0]
        scores = result.probs.data.cpu().numpy()
        top = int(np.argmax(scores))
        runner_up = float(np.partition(scores, -2)[-2]) if len(scores) > 1 else 0
        is_correct = top == names[folder.name]
        confident = float(scores[top]) >= .82 and float(scores[top])-runner_up >= .10
        correct += int(is_correct)
        accepted += int(confident)
        wrong_accepted += int(confident and not is_correct)
        total += 1
    report = {'sample_groups': total, 'top1_correct': correct,
              'accepted_at_082': accepted, 'wrong_accepted_at_082': wrong_accepted,
              'warning': 'Validação sintética com os mesmos sprites de origem. Não mede precisão em jogos reais.'}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    (ROOT/'avaliacao-sintetica.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
