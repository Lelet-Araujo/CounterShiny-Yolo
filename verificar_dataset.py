"""Confere arquivos, classes e caixas do dataset sem usar a GPU."""
import json
from pathlib import Path
import random

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent/'datasets/all'


def main():
    generated = ROOT/'generated'
    config = json.loads((generated/'complete.json').read_text(encoding='utf-8'))['config']
    groups = set(config['groups'])
    mapping = json.loads((ROOT/'visual-groups.json').read_text(encoding='utf-8'))
    errors, counts, samples = [], {}, []
    if groups != set(mapping.values()):
        errors.append('Grupos gerados diferentes do mapa de sprites')
    for split in ('train', 'val'):
        folder = generated/'classify'/split
        found = {p.name for p in folder.iterdir() if p.is_dir()}
        if found != groups:
            errors.append(f'Classes diferentes em {split}')
        images = list(folder.glob('*/*.jpg'))
        counts[f'classify_{split}'] = len(images)
        if len(images) != len(groups)*config[split]:
            errors.append(f'Quantidade de classificação incorreta em {split}')
        samples.extend(random.Random(42).sample(images, min(100, len(images))))
        det_images = list((generated/'detect/images'/split).glob('*.jpg'))
        labels = list((generated/'detect/labels'/split).glob('*.txt'))
        counts[f'detect_{split}'] = len(det_images)
        if {p.stem for p in det_images} != {p.stem for p in labels}:
            errors.append(f'Imagens e caixas não correspondem em {split}')
        if len(det_images) != len(groups)*config['scenes']:
            errors.append(f'Quantidade de cenas incorreta em {split}')
        for label in labels:
            for row in label.read_text(encoding='utf-8').splitlines():
                try:
                    cls, x, y, w, h = map(float, row.split())
                    if cls != 0 or min(w,h) <= 0 or min(x-w/2,y-h/2) < -1e-5 or max(x+w/2,y+h/2) > 1.00001:
                        raise ValueError()
                except ValueError:
                    errors.append(f'Caixa inválida: {label.name}')
        samples.extend(random.Random(42).sample(det_images, min(100, len(det_images))))
    for image in samples:
        decoded = cv2.imdecode(np.frombuffer(image.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            errors.append(f'Imagem inválida: {image}')
    report = {'counts': counts, 'decoded_sample': len(samples), 'errors': errors}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
