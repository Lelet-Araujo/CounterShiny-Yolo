"""Interface do detector. Execute com python main.py."""
import argparse
import json
import os
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
from PIL import Image, ImageTk
from capture import enable_dpi, grab, monitors, windows
from capture_store import CaptureStore
from aparicoes import AppearanceCounter
from detection import Detector, draw
from pokemon_api import add_reference, catalogue, references

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'cache' / 'ultralytics'))
os.environ.setdefault('YOLO_OFFLINE', 'true')
DEFAULT_WEIGHTS = ROOT / 'models' / 'best.pt'
FULL_DETECTOR = ROOT / 'models' / 'pokemon-detector.pt'
FULL_CLASSIFIER = ROOT / 'models' / 'pokemon-classifier.pt'
GROUPS = ROOT / 'grupos-visuais.json'
CATALOGUE = ROOT / 'datasets' / 'all' / 'catalogue.json'


def full_model_ready():
    return all(p.is_file() for p in (FULL_DETECTOR, FULL_CLASSIFIER, GROUPS))


class App:
    def __init__(self, root):
        self.root = root
        root.title('ShinyHunt · YOLO + PokéAPI')
        root.geometry('920x720')
        root.minsize(680, 500)
        self.events = queue.Queue()
        self.frames = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.worker = None
        self.names = []
        self.sources = {}
        self.last_crop = None
        self.photo = None
        self.closed = False
        self.counter = AppearanceCounter()
        self.counter_name = None
        self.count = tk.IntVar(value=0)
        self.name = tk.StringVar()
        self.source = tk.StringVar()
        default = FULL_DETECTOR if full_model_ready() else DEFAULT_WEIGHTS
        self.weights = tk.StringVar(value=str(default) if default.exists() else '')
        self.use_yolo = tk.BooleanVar(value=True)
        self.auto_save = tk.BooleanVar(value=True)
        self.threshold = tk.DoubleVar(value=0.90)
        self.yolo_threshold = tk.DoubleVar(value=0.82)
        self.status = tk.StringVar(value='Carregando lista da PokéAPI…')
        panel = ttk.Frame(root, padding=12)
        panel.pack(fill='x')
        ttk.Label(panel, text='Pokémon').grid(row=0, column=0, sticky='w')
        self.names_box = ttk.Combobox(panel, textvariable=self.name)
        self.names_box.grid(row=1, column=0, sticky='ew', padx=(0, 8))
        self.names_box.bind('<KeyRelease>', self.filter_names)
        ttk.Label(panel, text='Fonte visível').grid(row=0, column=1, sticky='w')
        self.source_box = ttk.Combobox(panel, textvariable=self.source, state='readonly')
        self.source_box.grid(row=1, column=1, sticky='ew', padx=(0, 8))
        ttk.Button(panel, text='Atualizar fontes', command=self.refresh_sources).grid(row=1, column=2)
        ttk.Label(panel, text='Pesos YOLO (.pt)').grid(row=2, column=0, sticky='w', pady=(10, 0))
        ttk.Entry(panel, textvariable=self.weights).grid(row=3, column=0, sticky='ew', padx=(0, 8))
        ttk.Button(panel, text='Escolher pesos', command=self.choose_weights).grid(row=3, column=1, sticky='w')
        ttk.Checkbutton(panel, text='Usar YOLO', variable=self.use_yolo).grid(row=3, column=2)
        ttk.Label(panel, text='Limiar de semelhança do sprite').grid(row=4, column=0, sticky='w', pady=(10, 0))
        ttk.Spinbox(panel, from_=0.75, to=0.99, increment=0.01, textvariable=self.threshold,
                    width=8).grid(row=5, column=0, sticky='w')
        ttk.Label(panel, text='Confiança da identificação').grid(row=6, column=0, sticky='w', pady=(6, 0))
        ttk.Spinbox(panel, from_=0.1, to=0.99, increment=0.05, textvariable=self.yolo_threshold,
                    width=8).grid(row=7, column=0, sticky='w')
        ttk.Button(panel, text='Adicionar referência do jogo', command=self.add_reference).grid(
            row=7, column=1, sticky='w', pady=(6, 0))
        ttk.Checkbutton(panel, text='Salvar recorte automaticamente', variable=self.auto_save).grid(
            row=8, column=0, columnspan=2, sticky='w', pady=(6, 0))
        count_panel = ttk.Frame(panel)
        count_panel.grid(row=9, column=0, sticky='w', pady=(6, 0))
        ttk.Label(count_panel, text='Contagem').pack(side='left', padx=(0, 8))
        ttk.Label(count_panel, textvariable=self.count, font=('Segoe UI', 16, 'bold')).pack(side='left')
        ttk.Button(panel, text='Zerar contagem', command=self.reset_count).grid(row=9, column=1, sticky='w')
        controls = ttk.Frame(panel)
        controls.grid(row=5, column=1, columnspan=2, sticky='e')
        self.start_button = ttk.Button(controls, text='Iniciar', command=self.start)
        self.start_button.pack(side='left', padx=3)
        self.stop_button = ttk.Button(controls, text='Parar', command=self.stop, state='disabled')
        self.stop_button.pack(side='left', padx=3)
        self.save_button = ttk.Button(controls, text='Salvar recorte', command=self.save, state='disabled')
        self.save_button.pack(side='left', padx=3)
        panel.columnconfigure(0, weight=1)
        panel.columnconfigure(1, weight=2)
        ttk.Label(root, textvariable=self.status, padding=(12, 4), wraplength=850).pack(fill='x')
        self.preview = ttk.Label(root, anchor='center', text='Prévia da captura')
        self.preview.pack(fill='both', expand=True, padx=12, pady=8)
        self.refresh_sources()
        threading.Thread(target=self.load_catalogue, daemon=True).start()
        root.after(80, self.poll)
        root.protocol('WM_DELETE_WINDOW', self.close)

    def load_catalogue(self):
        try:
            names = [e['name'] for e in json.loads((ROOT/'dex-piloto.json').read_text(encoding='utf-8'))]
            self.events.put(('catalogue', names))
        except Exception as exc:
            self.events.put(('error', f'Não foi possível carregar a PokéAPI: {exc}'))

    def filter_names(self, event=None):
        if event and event.keysym in ('Up', 'Down', 'Return', 'Escape'):
            return
        query = self.name.get().lower().strip()
        matches = [n for n in self.names if query in n.lower()][:100] if query else self.names[:100]
        self.names_box['values'] = matches

    def refresh_sources(self):
        old = self.source.get()
        sources = {}
        try:
            for index, mon in enumerate(monitors(), 1):
                label = f'Monitor {index} · {mon["width"]}×{mon["height"]}'
                sources[label] = ('monitor', mon)
            for title, hwnd in windows():
                sources[f'Janela · {title} [{hwnd}]'] = ('window', hwnd)
        except Exception as exc:
            self.status.set(f'Erro ao listar fontes: {exc}')
        self.sources = sources
        self.source_box['values'] = list(sources)
        self.source.set(old if old in sources else next(iter(sources), ''))

    def choose_weights(self):
        path = filedialog.askopenfilename(filetypes=[('Pesos YOLO', '*.pt')])
        if path:
            self.weights.set(path)

    def reset_count(self):
        self.counter.reset()
        self.count.set(0)

    def add_reference(self):
        name = self.name.get().strip().lower()
        if name not in self.names:
            messagebox.showerror('Pokémon', 'Selecione primeiro um nome da lista.')
            return
        path = filedialog.askopenfilename(title='Escolha um recorte do Pokémon, sem bordas',
                                          filetypes=[('Imagens', '*.png *.jpg *.jpeg')])
        if path:
            try:
                add_reference(name, path)
                messagebox.showinfo('Referência', 'Referência local adicionada. Reinicie a busca para usá-la.')
            except (OSError, ValueError) as exc:
                messagebox.showerror('Referência', str(exc))

    def start(self):
        if self.worker and self.worker.is_alive():
            return
        name = self.name.get().strip().lower()
        if name not in self.names:
            messagebox.showerror('Pokémon', 'Escolha um nome válido da lista da PokéAPI.')
            return
        source = self.sources.get(self.source.get())
        if not source:
            messagebox.showerror('Fonte', 'Selecione um monitor ou janela.')
            return
        try:
            threshold = float(self.threshold.get())
            yolo_threshold = float(self.yolo_threshold.get())
            if not 0.75 <= threshold <= 0.99 or not 0.1 <= yolo_threshold <= 0.99:
                raise ValueError()
        except (ValueError, tk.TclError):
            messagebox.showerror('Limiar', 'Sprite: 0.75 a 0.99. YOLO: 0.1 a 0.99.')
            return
        weights = self.weights.get().strip() if self.use_yolo.get() else None
        if self.use_yolo.get() and not weights:
            messagebox.showerror('YOLO', 'Selecione os pesos ou desative Usar YOLO.')
            return
        self.stop_event.clear()
        if self.counter_name != name:
            self.counter = AppearanceCounter()
            self.counter_name = name
            self.count.set(0)
        while not self.frames.empty():
            try:
                self.frames.get_nowait()
            except queue.Empty:
                break
        self.last_crop = None
        self.save_button.config(state='disabled')
        self.start_button.config(state='disabled')
        self.stop_button.config(state='normal')
        self.status.set('Preparando referências e detector…')
        self.worker = threading.Thread(target=self.run,
            args=(name, source, weights, threshold, yolo_threshold, self.auto_save.get()), daemon=True)
        self.worker.start()

    def run(self, name, source, weights, threshold, yolo_threshold, auto_save):
        try:
            import mss
            use_full = bool(weights and full_model_ready() and Path(weights).resolve() == FULL_DETECTOR.resolve())
            mapping = json.loads(GROUPS.read_text(encoding='utf-8')) if use_full else {}
            refs = [] if name in mapping else references(name)
            if self.stop_event.is_set():
                return
            detector = Detector(name, refs, weights=weights, yolo_conf=yolo_threshold, match_threshold=threshold,
                                classifier_weights=FULL_CLASSIFIER if use_full else None,
                                groups_path=GROUPS if use_full else None)
            mode = ('YOLO · grupo visual' if detector.classifier else 'YOLO · classe treinada' if detector.classes else
                    'YOLO + sprite' if detector.model else 'sprite')
            store = CaptureStore(ROOT / 'captures', name, auto_save and not detector.ambiguous)
            with mss.mss() as screen:
                while not self.stop_event.is_set():
                    frame = grab(screen, source)
                    result = detector.detect(frame)
                    count = self.counter.observe(result is not None)
                    crop = None
                    if result:
                        x1, y1, x2, y2 = result.box
                        h, w = frame.shape[:2]
                        x1, x2 = max(0, x1), min(w, x2)
                        y1, y2 = max(0, y1), min(h, y2)
                        if x2 > x1 and y2 > y1:
                            crop = frame[y1:y2, x1:x2].copy()
                    info = f'{result.method} · {result.score:.2f}' if result else 'sem correspondência'
                    if detector.ambiguous:
                        info += ' · formas idênticas, confira antes de salvar'
                    try:
                        if store.observe(crop):
                            info += ' · recorte salvo'
                    except OSError as exc:
                        store.enabled = False
                        info += f' · erro ao salvar: {exc}'
                    # Mantém somente a prévia mais recente para não acumular quadros.
                    value = (draw(frame, result, name), crop, f'{mode} · {info}', count)
                    try:
                        self.frames.put_nowait(value)
                    except queue.Full:
                        try:
                            self.frames.get_nowait()
                        except queue.Empty:
                            pass
                        try:
                            self.frames.put_nowait(value)
                        except queue.Full:
                            pass
                    self.stop_event.wait(0.25)
        except Exception as exc:
            self.events.put(('error', f'Falha na detecção: {exc}'))
        finally:
            self.events.put(('done', None))

    def stop(self):
        self.stop_event.set()
        self.stop_button.config(state='disabled')
        self.status.set('Parando…')

    def poll(self):
        if self.closed:
            return
        latest = None
        try:
            latest = self.frames.get_nowait()
        except queue.Empty:
            pass
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == 'catalogue':
                    self.names = value
                    self.filter_names()
                    self.status.set(f'{len(value)} nomes carregados.')
                elif kind == 'error':
                    self.status.set(value)
                elif kind == 'done':
                    self.start_button.config(state='normal')
                    self.stop_button.config(state='disabled')
                    if self.stop_event.is_set():
                        self.status.set('Busca parada.')
        except queue.Empty:
            pass
        if latest:
            frame, crop, info, count = latest
            self.count.set(count)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            im = Image.fromarray(rgb)
            im.thumbnail((max(320, self.preview.winfo_width()), max(180, self.preview.winfo_height())))
            self.photo = ImageTk.PhotoImage(im)
            self.preview.config(image=self.photo, text='')
            self.last_crop = crop
            self.save_button.config(state='normal' if crop is not None else 'disabled')
            self.status.set(info)
        root = self.root
        root.after(80, self.poll)

    def save(self):
        if self.last_crop is None:
            return
        path = filedialog.asksaveasfilename(defaultextension='.png', initialfile=self.name.get()+'.png',
                                          filetypes=[('PNG', '*.png')])
        if path:
            ok, data = cv2.imencode('.png', self.last_crop)
            if ok:
                Path(path).write_bytes(data.tobytes())

    def close(self):
        self.closed = True
        self.stop_event.set()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', help='Detectar em uma imagem local, sem abrir a interface')
    parser.add_argument('--name', help='Nome da PokéAPI para --image')
    parser.add_argument('--weights', help='Pesos YOLO opcionais')
    parser.add_argument('--output', default='resultado.png')
    args = parser.parse_args()
    if args.image:
        if not args.name:
            parser.error('--name é obrigatório com --image')
        allowed = {e['name'] for e in json.loads((ROOT/'dex-piloto.json').read_text(encoding='utf-8'))}
        if args.name.lower().strip() not in allowed:
            parser.error('O nome deve pertencer à Pokédex do piloto.')
        frame = cv2.imdecode(__import__('numpy').frombuffer(Path(args.image).read_bytes(),
                              __import__('numpy').uint8), cv2.IMREAD_COLOR)
        use_full = bool(args.weights and full_model_ready() and Path(args.weights).resolve() == FULL_DETECTOR.resolve())
        mapping = json.loads(GROUPS.read_text(encoding='utf-8')) if use_full else {}
        detector = Detector(args.name, [] if args.name in mapping else references(args.name), weights=args.weights,
                            classifier_weights=FULL_CLASSIFIER if use_full else None,
                            groups_path=GROUPS if use_full else None)
        result = detector.detect(frame)
        ok, data = cv2.imencode('.png', draw(frame, result, args.name))
        if ok:
            Path(args.output).write_bytes(data.tobytes())
        print(result or 'Sem correspondência')
        return
    enable_dpi()
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == '__main__':
    main()
