"""Obtém os pesos iniciais oficiais do Ultralytics, se estiverem ausentes."""
from pathlib import Path
from urllib.request import Request, urlopen
from pokemon_api import write_atomic

ROOT = Path(__file__).resolve().parent
BASE = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/'

for name in ('yolov8n.pt', 'yolov8n-cls.pt'):
    dest = ROOT/'models'/name
    if dest.is_file() and dest.stat().st_size > 1000000:
        print(f'Já existe {name}')
        continue
    with urlopen(Request(BASE+name, headers={'User-Agent': 'ShinyHunt/1.0'}), timeout=120) as response:
        data = response.read()
    if len(data) < 1000000:
        raise RuntimeError(f'Download inválido: {name}')
    write_atomic(dest, data)
    print(f'Baixado {name}')
