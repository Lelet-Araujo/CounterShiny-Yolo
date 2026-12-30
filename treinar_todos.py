"""Treina o localizador e o classificador de grupos visuais da PokéAPI."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT/'cache/ultralytics'))
os.environ.setdefault('YOLO_OFFLINE', 'true')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=ROOT/'datasets/all/generated')
    p.add_argument('--task', choices=['both', 'detect', 'classify'], default='both')
    p.add_argument('--device', default='0', help='0 para a primeira GPU ou cpu')
    p.add_argument('--epochs-det', type=int, default=5)
    p.add_argument('--epochs-cls', type=int, default=12)
    p.add_argument('--batch-det', type=int, default=4)
    p.add_argument('--batch-cls', type=int, default=32)
    p.add_argument('--workers', type=int, default=2, help='Processos para leitura das imagens')
    p.add_argument('--replace', action='store_true', help='Substituir pesos completos existentes')
    args = p.parse_args()
    dataset = args.dataset.resolve()
    if not (dataset/'complete.json').is_file():
        p.error('Dataset incompleto. Execute baixar_sprites.py e gerar_dataset.py primeiro.')
    import torch
    if args.device != 'cpu' and not torch.cuda.is_available():
        p.error('CUDA indisponível. Instale PyTorch CUDA compatível ou use --device cpu.')
    from ultralytics import YOLO
    tasks = ['detect', 'classify'] if args.task == 'both' else [args.task]
    targets = {'detect': ROOT/'models/pokemon-detector.pt',
               'classify': ROOT/'models/pokemon-classifier.pt'}
    for task in tasks:
        if targets[task].exists() and not args.replace:
            p.error(f'{targets[task].name} já existe. Use --replace para substituí-lo.')
    initial = {'detect': ROOT/'models/yolov8n.pt', 'classify': ROOT/'models/yolov8n-cls.pt'}
    for task in tasks:
        if not initial[task].is_file():
            p.error(f'Peso inicial ausente: {initial[task]}. Execute baixar_pesos.py.')
    run = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    for task in tasks:
        model = YOLO(str(initial[task]))
        data = dataset/'detect/data.yaml' if task == 'detect' else dataset/'classify'
        tuning = (dict(optimizer='AdamW', lr0=0.001, lrf=0.05, warmup_epochs=1,
                       cos_lr=True, auto_augment=None, erasing=0.0, scale=0.15,
                       hsv_h=0.01, hsv_s=0.25, hsv_v=0.2)
                  if task == 'classify' else {})
        model.train(data=str(data), device=args.device, epochs=args.epochs_det if task == 'detect' else args.epochs_cls,
                    batch=args.batch_det if task == 'detect' else args.batch_cls,
                    imgsz=512 if task == 'detect' else 224, workers=args.workers, cache=False, amp=False,
                    plots=False, project=str(ROOT/'runs/all'), name=f'{task}-{run}',
                    exist_ok=False, seed=42, patience=8, **tuning)
        best = Path(model.trainer.best)
        if not best.is_file():
            raise RuntimeError(f'Peso final ausente: {best}')
        target = targets[task]
        if target.exists():
            shutil.copy2(target, target.with_suffix(f'.{run}.bak.pt'))
        shutil.copy2(best, target)
        print(f'Publicado localmente {target}', flush=True)
    print('Treino concluído. Reinicie o contador para usar os pesos completos.')


if __name__ == '__main__':
    main()
