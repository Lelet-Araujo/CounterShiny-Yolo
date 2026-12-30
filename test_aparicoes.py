import unittest
from aparicoes import AppearanceCounter


class AppearanceTests(unittest.TestCase):
    def test_latch_and_reset(self):
        counter = AppearanceCounter()
        self.assertEqual([counter.observe(v) for v in (True, True, False, True)], [1, 1, 1, 1])
        self.assertEqual([counter.observe(v) for v in (False, False, False, True)], [1, 1, 1, 2])
        counter.reset()
        self.assertEqual(counter.observe(True), 0)
        for _ in range(3):
            counter.observe(False)
        self.assertEqual(counter.observe(True), 1)


if __name__ == '__main__':
    unittest.main()
