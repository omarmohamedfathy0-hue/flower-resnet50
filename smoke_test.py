"""Run both schedules offline with five classes of generated images."""
from contextlib import chdir
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from PIL import Image
import torch
from torch.utils.data import DataLoader, Subset


def check(notebook, recipe):
    scope = {}
    for cell in notebook.cells:
        if cell.cell_type != 'code':
            continue
        code = cell.source.replace("recipe = 'cosine'", f"recipe = '{recipe}'")
        code = code.replace('FINAL_TEST = False', 'FINAL_TEST = True')
        exec(compile(code, cell.id, 'exec'), scope)
        if cell.id == 'run-0':
            scope['device'] = torch.device('cpu')
        if cell.id == 'run-config':
            scope.update(EPOCHS=1, BATCH=2)
        if cell.id == 'run-1':
            assert scope['recipe'] == recipe
            assert set(scope['train_ids']).isdisjoint(scope['val_ids'])
            assert sorted(scope['train_ids'] + scope['val_ids']) == list(range(50))
            assert scope['augmented'].transform is scope['training_view']
            assert scope['clean_train'].transform is scope['eval_view']
            subset = Subset(scope['train_loader'].dataset, range(4))
            scope['train_loader'] = DataLoader(subset, batch_size=2)
    assert scope['FINAL_TEST'] and scope['checkpoint'].is_file()
    assert json.loads(scope['checkpoint'].with_suffix('.json').read_text()) == scope['augmented'].classes
    assert math.isfinite(scope['mean_loss']) and 0 <= scope['best'] <= 1
    steps = len(scope['train_loader']) if recipe == 'onecycle' else 1
    assert scope['scheduler'].last_epoch == steps
    assert scope['accuracy'](scope['model'], scope['val_loader']) == scope['best']
    print(f'PASS: {recipe}, {steps} scheduler steps, checkpoint and evaluation')


def main():
    torch.set_num_threads(1)
    notebook = nbformat.read(Path(__file__).with_name('experiment.ipynb'), as_version=4)
    nbformat.validate(notebook)
    with TemporaryDirectory() as scratch, chdir(scratch):
        for split in ('train', 'test'):
            for cls in range(5):
                folder = Path(f'data/flower_photos_{split}') / str(cls)
                folder.mkdir(parents=True)
                for i in range(10 if split == 'train' else 1):
                    color = (cls * 45, 20 * i, 30 if split == 'train' else 160)
                    Image.new('RGB', (64, 48), color).save(folder / f'{i}.png')
        for recipe in ('cosine', 'onecycle'):
            check(notebook, recipe)


if __name__ == '__main__':
    main()
