import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent


class DexTests(unittest.TestCase):
    def test_regional_scope(self):
        entries = json.loads((ROOT/'dex-piloto.json').read_text(encoding='utf-8'))
        groups = json.loads((ROOT/'grupos-visuais.json').read_text(encoding='utf-8'))
        names = {e['name'] for e in entries}
        self.assertEqual(len(names), len(entries))
        self.assertEqual(names, set(groups))
        self.assertTrue({'bulbasaur', 'chikorita', 'cyndaquil', 'totodile'} <= names)
        self.assertNotIn('sprigatito', names)
        self.assertTrue(all(e['dex'] for e in entries))


if __name__ == '__main__':
    unittest.main()
