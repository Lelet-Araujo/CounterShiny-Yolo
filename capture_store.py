"""Salva somente o recorte encontrado, uma vez por aparição."""
from datetime import datetime
from pathlib import Path
import cv2
from pokemon_api import normalize, write_atomic


class CaptureStore:
    def __init__(self, folder, name, enabled=True):
        self.folder = Path(folder)
        self.name = normalize(name)
        if not self.name:
            raise ValueError('Nome inválido')
        self.enabled = enabled
        self.armed = True
        self.missing = 0

    def observe(self, crop):
        if crop is None:
            self.missing += 1
            if self.missing >= 3:
                self.armed = True
            return None
        self.missing = 0
        if not self.enabled or not self.armed:
            return None
        ok, data = cv2.imencode('.png', crop)
        if not ok:
            raise OSError('Falha ao codificar PNG')
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        path = self.folder / f'{self.name}_{stamp}.png'
        write_atomic(path, data.tobytes())
        self.armed = False
        return path
