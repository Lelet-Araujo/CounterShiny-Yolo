"""Gera conjuntos sintéticos YOLO de detecção e classificação para todos os sprites."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np
from pokemon_api import write_atomic


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:8], 'big')


def background(size, rng, nrng):
    base = nrng.integers(35, 205, (1, 1, 3), dtype=np.uint8)
    noise = nrng.integers(20, 235, (8, 8, 3), dtype=np.uint8)
    noise = cv2.resize(noise, (size, size), interpolation=cv2.INTER_LINEAR)
    image = cv2.addWeighted(np.broadcast_to(base, (size, size, 3)).copy(), .65, noise, .35, 0)
    for _ in range(rng.randint(3, 12)):
        x, y = rng.randrange(size), rng.randrange(size)
        color = tuple(rng.randrange(25, 225) for _ in range(3))
        cv2.rectangle(image, (x, y), (min(size-1, x+rng.randint(5, max(6, size//3))),
                      min(size-1, y+rng.randint(5, max(6, size//3)))), color, -1)
    return image


def transform(sprite, max_extent, rng):
    rgba = sprite.copy()
    if rng.random() < .5:
        rgba = cv2.flip(rgba, 1)
    h, w = rgba.shape[:2]
    ys, xs = np.where(rgba[:, :, 3] > 0)
    if not len(xs):
        raise ValueError('Sprite transparente')
    rgba = rgba[ys.min():ys.max()+1, xs.min():xs.max()+1]
    h, w = rgba.shape[:2]
    extent = rng.randint(max(16, max_extent//2), max_extent)
    scale = extent / max(h, w)
    rgba = cv2.resize(rgba, (max(1, round(w*scale)), max(1, round(h*scale))),
                      interpolation=cv2.INTER_NEAREST)
    factor = rng.uniform(.83, 1.15)
    rgba[:, :, :3] = np.clip(rgba[:, :, :3].astype(np.float32)*factor, 0, 255).astype(np.uint8)
    return rgba


def paste(canvas, sprite, bounds, rng):
    left, top, right, bottom = bounds
    h, w = sprite.shape[:2]
    x = rng.randint(left, max(left, right-w))
    y = rng.randint(top, max(top, bottom-h))
    mask = sprite[:, :, 3] > 16
    canvas[y:y+h, x:x+w][mask] = sprite[:, :, :3][mask]
    return x, y, x+w, y+h


def save_jpeg(path, image):
    ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise OSError('Falha ao codificar JPEG')
    write_atomic(path, data.tobytes())


def build(root, train=16, val=4, scenes=2, size=512, seed=42, limit=None):
    root = Path(root).resolve()
    entries = json.loads((root/'catalogue.json').read_text(encoding='utf-8'))
    mapping = json.loads((root/'visual-groups.json').read_text(encoding='utf-8'))
    ids = {e['name']: e['id'] for e in entries}
    groups = {}
    for name, group in mapping.items():
        paths = sorted((root/'sprites'/str(ids[name])).glob('*.png'))
        groups.setdefault(group, []).extend(paths)
    groups = {name: paths for name, paths in sorted(groups.items()) if paths}
    if limit:
        groups = dict(list(groups.items())[:limit])
    if not groups or min(train, val, scenes) < 1 or size < 128:
        raise ValueError('Parâmetros ou sprites insuficientes')
    out = root/'generated'
    config = {'version': 1, 'train': train, 'val': val, 'scenes': scenes, 'size': size,
              'seed': seed, 'groups': list(groups)}
    config_path = out/'config.json'
    if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8')) != config:
        raise ValueError('Configuração diferente da existente. Use outra pasta --root.')
    write_atomic(config_path, json.dumps(config, indent=2).encode())

    @lru_cache(maxsize=1024)
    def read(path):
        image = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim != 3 or image.shape[2] != 4:
            raise ValueError('Sprite inválido: ' + path)
        return image

    names = list(groups)
    for index, name in enumerate(names, 1):
        paths = [str(p) for p in groups[name]]
        for split, amount in (('train', train), ('val', val)):
            for i in range(amount):
                dest = out/'classify'/split/name/f'{i:04d}.jpg'
                if dest.exists():
                    continue
                s = seed_for(seed, 'class', split, name, i)
                rng, nrng = random.Random(s), np.random.default_rng(s)
                canvas = background(224, rng, nrng)
                sprite = transform(read(rng.choice(paths)), rng.randint(115, 190), rng)
                h, w = sprite.shape[:2]
                # Classificação recebe um recorte com margem ao redor do objeto.
                x, y = (224-w)//2, (224-h)//2
                paste(canvas, sprite, (x, y, x+w, y+h), rng)
                save_jpeg(dest, canvas)
            for i in range(scenes):
                stem = f'{name}_{i:03d}'
                image_path = out/'detect'/'images'/split/(stem+'.jpg')
                label_path = out/'detect'/'labels'/split/(stem+'.txt')
                if image_path.exists() and label_path.exists():
                    continue
                s = seed_for(seed, 'detect', split, name, i)
                rng, nrng = random.Random(s), np.random.default_rng(s)
                canvas = background(size, rng, nrng)
                slots = rng.sample([(0,0), (1,0), (0,1), (1,1)], rng.randint(1, 3))
                labels = []
                for j, (gx, gy) in enumerate(slots):
                    which = name if j == 0 else rng.choice(names)
                    ref = read(str(rng.choice(groups[which])))
                    sprite = transform(ref, max(24, round(size * .40)), rng)
                    half = size//2
                    x1, y1, x2, y2 = paste(canvas, sprite, (gx*half, gy*half,
                                         min(size,(gx+1)*half), min(size,(gy+1)*half)), rng)
                    labels.append(f'0 {(x1+x2)/2/size:.6f} {(y1+y2)/2/size:.6f} '
                                  f'{(x2-x1)/size:.6f} {(y2-y1)/size:.6f}')
                save_jpeg(image_path, canvas)
                write_atomic(label_path, ('\n'.join(labels)+'\n').encode())
        if index % 100 == 0 or index == len(names):
            print(f'Gerados {index}/{len(names)} grupos', flush=True)
    data = 'path: ' + json.dumps((out/'detect').as_posix()) + '\ntrain: images/train\nval: images/val\nnames: [pokemon]\n'
    write_atomic(out/'detect'/'data.yaml', data.encode())
    write_atomic(out/'complete.json', json.dumps({'groups': len(names), 'config': config}, indent=2).encode())
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', default='datasets/all')
    p.add_argument('--train', type=int, default=32)
    p.add_argument('--val', type=int, default=8)
    p.add_argument('--scenes', type=int, default=6, help='Cenas por grupo e por split')
    p.add_argument('--size', type=int, default=512)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit', type=int)
    args = p.parse_args()
    build(args.root, args.train, args.val, args.scenes, args.size, args.seed, args.limit)
