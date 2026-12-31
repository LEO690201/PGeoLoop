"""Run PGeoLoop on twelve RGB views with an authorized adapter checkpoint."""
from pathlib import Path
import os
import cv2
import numpy as np
import torch
from hydra.utils import instantiate
from dvlt.config.cli import cli
from dvlt.model.dvlt.pvgt_reconstruction import install, make_input, terminal_inference


@cli(config_path=str(Path(__file__).resolve().parents[1] / 'src/dvlt/config/experiments'),
     config_name='dvlt', version_base=None)
def main(config):
    source = Path(os.environ['PGEOL_IMAGES'])
    checkpoint = Path(os.environ['PGEOL_ADAPTER'])
    destination = Path(os.environ.get('PGEOL_OUTPUT', 'outputs/prediction.npz'))
    steps = int(os.environ.get('PGEOL_STEPS', '12'))
    if steps not in (12, 14, 16):
        raise ValueError('Supported inference step counts: 12, 14, 16')
    if not checkpoint.is_file():
        raise FileNotFoundError(f'PGeoLoop checkpoint absent: {checkpoint}')
    files = sorted(p for p in source.iterdir() if p.suffix.lower() in {'.png', '.jpg', '.jpeg'})
    if len(files) != 12:
        raise ValueError(f'Expected exactly 12 RGB images, found {len(files)} in {source}')
    if not torch.cuda.is_available():
        raise RuntimeError('PGeoLoop inference requires a CUDA GPU')
    pictures = []
    for path in files:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Cannot read image: {path}')
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pictures.append(cv2.resize(image, (504, 378), interpolation=cv2.INTER_AREA))
    tensor = torch.from_numpy(np.stack(pictures).copy()).permute(0, 3, 1, 2)[None].float().cuda() / 255.0
    wrapper = instantiate(config.model, load_patch_embed_weights=False)
    wrapper.load_pretrained(os.environ.get('PGEOL_BASE_MODEL', 'nvidia/dvlt'),
                            revision='c4e33d824c3f997d39bb9cbbde4e2cc4f1dd8846', strict=True)
    core = install(wrapper.model.cuda().eval(), checkpoint)
    reader, adapter = core.pvgt_cell_transport, core.pvgt_loop_cells
    reader.stages = (3, 7, steps - 1)
    reader.clear()
    adapter.clear_state()
    with torch.inference_mode(), terminal_inference(adapter, reader), torch.autocast('cuda', dtype=torch.bfloat16):
        features, rope, kv, batch, views, height, width = make_input(core, tensor)
        core.inference_steps = steps
        state = core._solve_inference(features, rope, batch, views,
                                      global_kv_indices=kv, image_size=(height, width))
        prediction = core._decode(state, height, width, batch, views, rope)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **{name: value.float().cpu().numpy()
                                        for name, value in prediction.items() if isinstance(value, torch.Tensor)})
    print(f'Wrote {destination}; arrays: {list(prediction)}')


if __name__ == '__main__':
    main()
