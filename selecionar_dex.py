"""Atualiza o manifesto das Pokédex regionais de Kanto e Johto de HG/SS."""
import csv
import io
import json
from pathlib import Path

from baixar_sprites import fetch
from pokemon_api import write_atomic

ROOT = Path(__file__).resolve().parent
CSV = 'https://raw.githubusercontent.com/PokeAPI/pokeapi/master/data/v2/csv/pokemon.csv'


def main():
    rows = csv.DictReader(io.StringIO(fetch(CSV).decode('utf-8')))
    defaults = {int(r['species_id']): (int(r['id']), r['identifier'])
                for r in rows if r['is_default'] == '1'}
    entries = {}
    for label, dex in (('firered-kanto', 'kanto'), ('soulsilver-johto', 'updated-johto')):
        data = json.loads(fetch('https://pokeapi.co/api/v2/pokedex/' + dex + '/'))
        for item in data['pokemon_entries']:
            species = int(item['pokemon_species']['url'].rstrip('/').split('/')[-1])
            ident, name = defaults[species]
            entry = entries.setdefault(ident, {'id': ident, 'name': name, 'dex': []})
            entry['dex'].append(label)
    result = sorted(entries.values(), key=lambda e: e['id'])
    write_atomic(ROOT/'dex-piloto.json', json.dumps(result, indent=2, ensure_ascii=False).encode('utf-8'))
    print(f'{len(result)} espécies únicas nas duas Pokédex regionais.')


if __name__ == '__main__':
    main()
