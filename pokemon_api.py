"""Cliente PokéAPI com cache local. Nenhuma imagem da tela é enviada à API."""
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import re
import uuid
from urllib.request import Request, urlopen

BASE = 'https://pokeapi.co/api/v2'
CACHE = Path(__file__).resolve().parent / 'cache'


def fetch(url):
    req = Request(url, headers={'User-Agent': 'ShinyHunt-YOLO-API/1.0'})
    with urlopen(req, timeout=20) as response:
        return response.read()


def normalize(name):
    return re.sub(r'[^a-z0-9]+', '-', name.lower().strip()).strip('-')


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_bytes(data)
    temporary.replace(path)


def catalogue(refresh=False):
    path = CACHE / 'pokemon-list.json'
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding='utf-8'))
    try:
        data = json.loads(fetch(BASE + '/pokemon?limit=10000'))
        names = [item['name'] for item in data['results']]
        if not names:
            raise ValueError('Lista vazia retornada pela PokéAPI')
        write_atomic(path, json.dumps(names, ensure_ascii=False).encode())
        return names
    except Exception:
        if path.exists():
            return json.loads(path.read_text(encoding='utf-8'))
        raise


@dataclass
class Reference:
    label: str
    image: object
    mask: object


def load_reference(path, label):
    import cv2
    import numpy as np
    image = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError('Imagem inválida. Use PNG ou JPG colorido.')
    mask = np.full(image.shape[:2], 255, np.uint8) if image.shape[2] == 3 else np.where(
        image[:, :, 3] >= 235, 255, 0).astype(np.uint8)
    ys, xs = np.where(mask > 0)
    if len(xs) < 16:
        raise ValueError('Referência pequena ou transparente demais.')
    box = np.s_[ys.min():ys.max()+1, xs.min():xs.max()+1]
    return Reference(label, image[box][:, :, :3].copy(), mask[box].copy())


def add_reference(name, path):
    import cv2
    import numpy as np
    slug = normalize(name)
    if not slug or len(slug) > 100:
        raise ValueError('Nome inválido')
    ref = load_reference(path, 'custom')
    image = np.dstack((ref.image, ref.mask))
    ok, data = cv2.imencode('.png', image)
    if not ok:
        raise ValueError('Não foi possível converter a imagem.')
    dest = CACHE / slug / 'custom' / (uuid.uuid4().hex + '.png')
    write_atomic(dest, data.tobytes())
    return dest


def references(name):
    import cv2
    import numpy as np
    slug = normalize(name)
    if not slug or len(slug) > 100:
        raise ValueError('Nome de Pokémon inválido')
    folder = CACHE / slug
    custom = []
    for path in sorted((folder / 'custom').glob('*.png')):
        try:
            custom.append(load_reference(path, 'custom-' + path.stem))
        except (OSError, ValueError):
            continue
    meta = folder / 'sprites.json'
    if meta.exists():
        urls = json.loads(meta.read_text(encoding='utf-8'))
    else:
        try:
            data = json.loads(fetch(BASE + '/pokemon/' + slug))
        except Exception:
            if custom:
                return custom
            raise
        sprites = data['sprites']
        hg = (sprites.get('versions') or {}).get('generation-iv') or {}
        hg = hg.get('heartgold-soulsilver') or {}
        candidates = [(f'hg-{k}', hg.get(k)) for k in ('front_default', 'front_shiny', 'back_default', 'back_shiny')]
        candidates += [(k, sprites.get(k)) for k in ('front_default', 'front_shiny', 'back_default', 'back_shiny')]
        candidates += [('artwork', sprites.get('other', {}).get('official-artwork', {}).get('front_default'))]
        seen = set()
        urls = {}
        for label, url in candidates:
            if url and url not in seen and url.startswith('https://raw.githubusercontent.com/PokeAPI/sprites/'):
                urls[label] = url
                seen.add(url)
        if not urls:
            raise ValueError('PokéAPI não forneceu imagens compatíveis')
        write_atomic(meta, json.dumps(urls).encode())
    refs = list(custom)
    errors = []
    def download(item):
        label, url = item
        path = folder / (label + '.png')
        if not path.exists():
            write_atomic(path, fetch(url))
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [pool.submit(download, item) for item in urls.items()]
        for task in as_completed(tasks):
            try:
                task.result()
            except (OSError, ValueError) as exc:
                errors.append(str(exc))
    for label, url in urls.items():
        path = folder / (label + '.png')
        try:
            if not path.exists():
                continue
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
            if image is None or image.ndim != 3 or image.shape[2] != 4:
                continue
            mask = np.where(image[:, :, 3] >= 235, 255, 0).astype(np.uint8)
            ys, xs = np.where(mask > 0)
            if len(xs) < 20:
                continue
            box = np.s_[ys.min():ys.max()+1, xs.min():xs.max()+1]
            refs.append(Reference(label, image[box][:, :, :3].copy(), mask[box].copy()))
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
    if not refs:
        raise RuntimeError('Nenhuma referência disponível. ' + '; '.join(errors[:2]))
    return refs
