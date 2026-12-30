"""Baixa e verifica os sprites da PokéAPI de forma retomável."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np
from pokemon_api import write_atomic

API = 'https://pokeapi.co/api/v2/pokemon'
RAW = 'https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon'
_lock = threading.Lock()
_next_api = 0.0


def fetch(url):
    global _next_api
    for attempt in range(4):
        if url.startswith('https://pokeapi.co/'):
            with _lock:
                now = time.monotonic()
                if now < _next_api:
                    time.sleep(_next_api-now)
                _next_api = time.monotonic() + 0.25
        try:
            req = Request(url, headers={'User-Agent': 'ShinyHunt-dataset/1.0'})
            with urlopen(req, timeout=25) as response:
                return response.read()
        except HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code not in (403, 429, 500, 502, 503, 504) or attempt == 3:
                raise
        except (URLError, TimeoutError, OSError):
            if attempt == 3:
                raise
        time.sleep(min(8, 2**attempt))
    return None


def catalogue(root):
    path = root / 'catalogue.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    manifest = Path(__file__).resolve().parent/'dex-piloto.json'
    entries = json.loads(manifest.read_text(encoding='utf-8'))
    write_atomic(path, json.dumps(entries, indent=2).encode())
    return entries


def decode(data):
    if not data:
        return None
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 4 or not np.any(image[:, :, 3]):
        return None
    return image


def download_entry(root, entry):
    folder = root / 'sprites' / str(entry['id'])
    normal, shiny = folder / 'normal.png', folder / 'shiny.png'
    if normal.is_file() and decode(normal.read_bytes()) is not None and (
            shiny.is_file() and decode(shiny.read_bytes()) is not None):
        return 'ok'
    urls = {}
    if entry['id'] < 10000:
        urls = {'normal': f"{RAW}/{entry['id']}.png", 'shiny': f"{RAW}/shiny/{entry['id']}.png"}
    else:
        raw = fetch(f"{API}/{entry['id']}/")
        if raw:
            sprites = json.loads(raw).get('sprites') or {}
            urls = {'normal': sprites.get('front_default'), 'shiny': sprites.get('front_shiny')}
    found = 0
    for variant, path in (('normal', normal), ('shiny', shiny)):
        if path.exists() and decode(path.read_bytes()) is not None:
            found += 1
            continue
        url = urls.get(variant)
        if not url or not url.startswith('https://raw.githubusercontent.com/PokeAPI/sprites/'):
            continue
        data = fetch(url)
        if decode(data) is not None:
            write_atomic(path, data)
            found += 1
    return 'ok' if found else 'missing'


def sprite_hash(path):
    im = decode(path.read_bytes())
    if im is None:
        return None
    ys, xs = np.where(im[:, :, 3] > 0)
    im = im[ys.min():ys.max()+1, xs.min():xs.max()+1].copy()
    im[im[:, :, 3] == 0] = 0
    return hashlib.sha256(str(im.shape).encode() + im.tobytes()).hexdigest()


def group_visual_duplicates(root, entries):
    # Formas visualmente idênticas compartilham um rótulo de classificação.
    parent = {e['name']: e['name'] for e in entries}
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    seen = {}
    usable = []
    for entry in entries:
        name = entry['name']
        hashes = [sprite_hash(p) for p in (root/'sprites'/str(entry['id'])).glob('*.png')]
        hashes = [h for h in hashes if h]
        if not hashes:
            continue
        usable.append(name)
        for digest in hashes:
            if digest in seen:
                a, b = find(name), find(seen[digest])
                parent[max(a, b)] = min(a, b)
            else:
                seen[digest] = name
    mapping = {name: find(name) for name in usable}
    write_atomic(root/'visual-groups.json', json.dumps(mapping, indent=2).encode())
    return mapping


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default='datasets/all')
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--limit', type=int, help='Limita para testes')
    args = p.parse_args()
    root = Path(args.out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    entries = catalogue(root)
    selected = entries[:args.limit] if args.limit else entries
    failures = []
    counts = {'ok': 0, 'missing': 0, 'error': 0}
    with ThreadPoolExecutor(max_workers=max(1, min(8, args.workers))) as pool:
        jobs = {pool.submit(download_entry, root, entry): entry for entry in selected}
        for index, future in enumerate(as_completed(jobs), 1):
            entry = jobs[future]
            try:
                status = future.result()
                counts[status] += 1
                if status != 'ok':
                    failures.append({**entry, 'error': 'sem sprite disponível'})
            except Exception as exc:
                counts['error'] += 1
                failures.append({**entry, 'error': str(exc)})
            if index % 100 == 0 or index == len(selected):
                print(f'{index}/{len(selected)} {counts}', flush=True)
    write_atomic(root/'download-report.json', json.dumps({'counts': counts, 'failures': failures},
                                                         indent=2).encode())
    mapping = group_visual_duplicates(root, selected)
    print(f'{len(mapping)} nomes com sprites, {len(set(mapping.values()))} grupos visuais.', flush=True)


if __name__ == '__main__':
    main()
