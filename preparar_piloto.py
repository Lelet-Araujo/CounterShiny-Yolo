"""Prepara somente as referências incluídas no manifesto regional."""
import argparse
import json
from pathlib import Path
import shutil

from baixar_sprites import download_entry, group_visual_duplicates
from pokemon_api import write_atomic

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--origem-local', type=Path, help='Reaproveitar sprites de outro conjunto local')
    args = p.parse_args()
    entries = json.loads((ROOT/'dex-piloto.json').read_text(encoding='utf-8'))
    dest = ROOT/'datasets/all'
    write_atomic(dest/'catalogue.json', json.dumps(entries, indent=2).encode())
    failures = []
    for entry in entries:
        source = args.origem_local/'sprites'/str(entry['id']) if args.origem_local else None
        target = dest/'sprites'/str(entry['id'])
        if source and source.is_dir() and source.resolve() != target.resolve():
            shutil.copytree(source, target, dirs_exist_ok=True)
        try:
            if download_entry(dest, entry) != 'ok':
                failures.append(entry['name'])
        except Exception as exc:
            failures.append(f"{entry['name']}: {exc}")
    if failures:
        raise RuntimeError('Sprites ausentes. Execute novamente: ' + ', '.join(failures))
    groups = group_visual_duplicates(dest, entries)
    write_atomic(ROOT/'grupos-visuais.json', json.dumps(groups, indent=2).encode())
    print(f'{len(groups)} nomes preparados em {len(set(groups.values()))} grupos visuais.')


if __name__ == '__main__':
    main()
