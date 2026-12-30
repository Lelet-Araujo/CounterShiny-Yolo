"""Trava de contagem por aparição, independente do salvamento de recortes."""
from threading import Lock


class AppearanceCounter:
    def __init__(self, missing_limit=3):
        self.missing_limit = missing_limit
        self.count = 0
        self.missing = 0
        self.armed = True
        self.lock = Lock()

    def observe(self, found):
        with self.lock:
            if found:
                self.missing = 0
                if self.armed:
                    self.count += 1
                    self.armed = False
            else:
                self.missing += 1
                if self.missing >= self.missing_limit:
                    self.armed = True
            return self.count

    def reset(self):
        with self.lock:
            self.count = 0
