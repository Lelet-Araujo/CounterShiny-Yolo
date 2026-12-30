"""Detecção por classe YOLO e comparação local com sprites da PokéAPI."""
from dataclasses import dataclass
from pathlib import Path
import json
import math
import os
import cv2
import numpy as np
from pokemon_api import normalize

ROOT = Path(__file__).resolve().parent


def tiles(frame):
    h, w = frame.shape[:2]
    side = max(256, min(640, round(min(h, w) * 0.75)))
    def positions(length, size):
        if length <= size:
            return [0]
        n = math.ceil((length-size) / max(1, size*0.72)) + 1
        return [round(i*(length-size)/(n-1)) for i in range(n)]
    while len(positions(w, side)) * len(positions(h, side)) > 24:
        side = round(side * 1.15)
    return [(x, y, frame[y:min(h,y+side), x:min(w,x+side)])
            for y in positions(h, side) for x in positions(w, side)]


@dataclass
class Detection:
    box: tuple  # x1, y1, x2, y2 na imagem original
    score: float
    method: str


class Detector:
    def __init__(self, name, refs, weights=None, yolo_conf=0.82, match_threshold=0.90,
                 classifier_weights=None, groups_path=None):
        self.name = normalize(name)
        self.refs = refs
        self.yolo_conf = yolo_conf
        self.match_threshold = match_threshold
        self.model = None
        self.model_names = {}
        self.templates = None
        self.classifier = None
        self.target_group = None
        self.class_index = None
        self.ambiguous = False
        if weights:
            path = Path(weights)
            if not path.is_file():
                raise FileNotFoundError(f'Pesos não encontrados: {path}')
            from ultralytics import YOLO
            import torch
            torch.set_num_threads(max(1, min(int(os.environ.get('SHINY_TORCH_THREADS', '4')),
                                               os.cpu_count() or 1)))
            self.model = YOLO(str(path))
            self.model_names = {int(k): normalize(v) for k, v in self.model.names.items()}
        self.classes = [k for k, v in self.model_names.items() if v == self.name]
        if classifier_weights and groups_path and self.model_names.get(0) == 'pokemon':
            mapping = json.loads(Path(groups_path).read_text(encoding='utf-8'))
            self.target_group = mapping.get(self.name)
            if self.target_group:
                from ultralytics import YOLO
                classifier = YOLO(str(classifier_weights))
                if classifier.task != 'classify':
                    raise ValueError('Os pesos de identificação devem ser de classificação.')
                indices = {normalize(v): int(k) for k, v in classifier.names.items()}
                self.class_index = indices.get(self.target_group)
                if self.class_index is None:
                    raise ValueError('O classificador não corresponde ao mapa de grupos visuais.')
                self.classifier = classifier
                self.ambiguous = sum(v == self.target_group for v in mapping.values()) > 1

    def classify_proposals(self, frame, proposals):
        # Remove caixas sobrepostas produzidas pela imagem inteira e pelos recortes.
        h, w = frame.shape[:2]
        chosen = []
        def overlap(a, b):
            x1, y1 = max(a[0], b[0]), max(a[1], b[1])
            x2, y2 = min(a[2], b[2]), min(a[3], b[3])
            inter = max(0, x2-x1) * max(0, y2-y1)
            area = lambda r: max(0, r[2]-r[0]) * max(0, r[3]-r[1])
            return inter / max(1, area(a)+area(b)-inter)
        for confidence, box in sorted(proposals, reverse=True):
            x1, y1, x2, y2 = box
            box = (max(0,x1), max(0,y1), min(w,x2), min(h,y2))
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            if any(overlap(box, old[1]) > .45 for old in chosen):
                continue
            chosen.append((confidence, box))
            if len(chosen) >= 10:
                break
        if not chosen:
            return None
        crops = []
        for _, (x1,y1,x2,y2) in chosen:
            pad = max(2, round(max(x2-x1, y2-y1)*.18))
            crops.append(frame[max(0,y1-pad):min(h,y2+pad), max(0,x1-pad):min(w,x2+pad)])
        results = self.classifier.predict(crops, imgsz=224, verbose=False,
                                           device=os.environ.get('SHINY_YOLO_DEVICE', 'cpu'))
        matches = []
        for (det_score, box), result in zip(chosen, results):
            probs = result.probs.data.cpu().numpy()
            if len(probs) < 2 or int(np.argmax(probs)) != self.class_index:
                continue
            score = float(probs[self.class_index])
            second = float(np.max(np.delete(probs, self.class_index)))
            if score >= self.yolo_conf and score-second >= .10:
                method = 'YOLO+Grupo visual' if self.ambiguous else 'YOLO+Classe'
                matches.append(Detection(box, score, method))
        return max(matches, key=lambda d: d.score) if matches else None

    def _templates(self):
        if self.templates is not None:
            return self.templates
        # Prefere sprites do jogo; referências repetidas são eliminadas na API.
        preferred = sorted(self.refs, key=lambda r: (
            -1 if r.label.startswith('custom-') else 0 if r.label.startswith('hg-')
            else 2 if r.label == 'artwork' else 1))
        selected = preferred[:5]
        templates = []
        for ref in selected:
            h, w = ref.mask.shape
            widths = sorted({24, 36, 52, 76, 108, 152, 216, 304, w,
                             *(round(w * factor) for factor in (0.5, 1.5, 2, 3, 4))})
            for width in widths:
                if width < 12 or width > 400:
                    continue
                height = max(8, round(h * width / w))
                if height > 400:
                    continue
                interpolation = cv2.INTER_AREA if width < w else cv2.INTER_NEAREST
                image = cv2.resize(ref.image, (width, height), interpolation=interpolation)
                mask = cv2.resize(ref.mask, (width, height), interpolation=cv2.INTER_NEAREST)
                if np.count_nonzero(mask) < 16:
                    continue
                for flip in (False, True):
                    im = cv2.flip(image, 1) if flip else image
                    ma = cv2.flip(mask, 1) if flip else mask
                    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                    gray[ma == 0] = int(np.mean(gray[ma > 0]))
                    templates.append((im, ma > 0, gray))
        self.templates = templates
        return templates

    def detect(self, frame):
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError('A imagem deve ser BGR com três canais')
        if self.model is not None:
            sources = [(0, 0, frame)]
            if self.classes or self.classifier is not None:
                sources += tiles(frame)
            results = self.model.predict([im for _, _, im in sources], classes=self.classes or None,
                                         conf=self.yolo_conf if self.classes else 0.30,
                                         verbose=False, imgsz=416,
                                         device=os.environ.get('SHINY_YOLO_DEVICE', 'cpu'))
            found = []
            proposals = []
            for (ox, oy, _), result in zip(sources, results):
                if result.boxes is None:
                    continue
                for box, conf in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                    a, b, c, d = (int(v) for v in box)
                    coordinates = (a+ox, b+oy, c+ox, d+oy)
                    if self.classes:
                        found.append(Detection(coordinates, float(conf), 'YOLO'))
                    else:
                        proposals.append((float(conf), coordinates))
            if self.classifier is not None:
                return self.classify_proposals(frame, proposals)
            if found:
                return max(found, key=lambda d: d.score)
            if self.classes:
                # Evita trocar uma rejeição do modelo treinado por um falso
                # positivo do comparador visual. Desative YOLO para usar referências.
                return None
            # Para espécies não treinadas, as caixas do YOLO são apenas propostas.
            # A referência da PokéAPI precisa confirmar a identidade.
            for _, (x1, y1, x2, y2) in sorted(proposals, reverse=True)[:3]:
                h, w = frame.shape[:2]
                pad = max(8, round(max(x2-x1, y2-y1) * 0.15))
                x1, y1 = max(0, x1-pad), max(0, y1-pad)
                x2, y2 = min(w, x2+pad), min(h, y2+pad)
                if x2 > x1 and y2 > y1:
                    match = self.sprite_detect(frame[y1:y2, x1:x2])
                    if match:
                        a, b, c, d = match.box
                        return Detection((a+x1, b+y1, c+x1, d+y1), match.score, 'YOLO+Sprite')
        # Para classes que o modelo ainda não aprendeu, busca a referência na tela.
        return self.sprite_detect(frame)

    def sprite_detect(self, frame):
        height, width = frame.shape[:2]
        scale = min(1.0, 960 / max(width, height))
        small = cv2.resize(frame, (round(width * scale), round(height * scale)),
                           interpolation=cv2.INTER_AREA) if scale < 1 else frame
        sh, sw = small.shape[:2]
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        best = None
        for image, mask, template_gray in self._templates():
            th, tw = mask.shape
            if th > sh or tw > sw:
                continue
            # Correlação em cinza gera candidatos baratos. A confirmação usa apenas
            # os pixels opacos e tolera mudanças globais de brilho/contraste.
            response = cv2.matchTemplate(gray, template_gray, cv2.TM_CCOEFF_NORMED)
            for _ in range(3):
                _, peak, _, (x, y) = cv2.minMaxLoc(response)
                if not np.isfinite(peak) or peak < 0.25:
                    break
                patch = small[y:y+th, x:x+tw]
                a = image[mask].astype(np.float32).ravel()
                b = patch[mask].astype(np.float32).ravel()
                a -= a.mean()
                b -= b.mean()
                denom = float(np.linalg.norm(a) * np.linalg.norm(b))
                color = float(np.dot(a, b) / denom) if denom > 1e-6 else 0.0
                score = max(0.0, min(1.0, color))
                if score >= self.match_threshold and (best is None or score > best.score):
                    box = tuple(round(v / scale) for v in (x, y, x + tw, y + th))
                    best = Detection(box, score, 'Sprite')
                # Avalia outros picos separados do primeiro.
                dx, dy = max(2, tw//2), max(2, th//2)
                response[max(0,y-dy):y+dy+1, max(0,x-dx):x+dx+1] = -1
        return best


def draw(frame, detection, name):
    out = frame.copy()
    if detection:
        x1, y1, x2, y2 = detection.box
        cv2.rectangle(out, (x1, y1), (x2, y2), (60, 210, 70), 2)
        label = f'{name} {detection.score:.2f} ({detection.method})'
        cv2.putText(out, label, (x1, max(20, y1-7)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (60, 210, 70), 2, cv2.LINE_AA)
    return out
