"""Remove caminhos locais dos checkpoints gerados neste projeto antes de publicar."""
from pathlib import Path, PureWindowsPath

import torch

ROOT = Path(__file__).resolve().parent


def clean(value):
    if isinstance(value, str) and (Path(value).is_absolute() or PureWindowsPath(value).is_absolute()):
        return PureWindowsPath(value).name
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, tuple):
        return tuple(clean(v) for v in value)
    return value


def main():
    # Carregar apenas os pesos locais produzidos pelo treino deste projeto.
    for name in ('pokemon-detector.pt', 'pokemon-classifier.pt'):
        path = ROOT/'models'/name
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        checkpoint['train_args'] = clean(checkpoint.get('train_args', {}))
        checkpoint.pop('git', None)
        model = checkpoint.get('model')
        if model is not None:
            for attr in ('args', 'yaml'):
                value = getattr(model, attr, None)
                if isinstance(value, dict):
                    setattr(model, attr, clean(value))
            if hasattr(model, 'pt_path'):
                model.pt_path = name
        temp = path.with_suffix('.sanitizado.tmp')
        torch.save(checkpoint, temp)
        temp.replace(path)
        print('Metadados locais removidos de', name)


if __name__ == '__main__':
    main()
