# SBSFCNet

**High-Resolution Remote Sensing Image Segmentation via Semantic Boundary Feedback and Spatial–Frequency Complementarity**

SBSFCNet combines a RegNetY-016 encoder with boundary feedback, wavelet-based feature processing, and 2D selective scans. 

## Architecture

![SBSFCNet encoder, decoder, wavelet frequency pyramid, SBFLM and FGSM](assets/architecture.png)

## Installation

Run all commands from the directory containing `train_supervision.py`. The examples use Bash on Linux with an NVIDIA GPU.

Install [PyTorch and torchvision](https://pytorch.org/get-started/locally/) for your CUDA environment first. Then install the project dependencies.

```bash
python -m pip install -r requirements.txt
python -c "from geoseg.models.SBSFCNet import SBSFCNet"
```

[SS2D](geoseg/models/SS2D.py) imports the selective scan operator from [Mamba](https://github.com/state-spaces/mamba). If the import fails, check that the installed `mamba-ssm` build matches your PyTorch and CUDA versions.

## Data preparation

Before training, check that `geoseg/datasets/` contains `transform.py`, `potsdam_dataset.py`, `vaihingen_dataset.py`, and `uavid_dataset.py`. These Python modules are required even if you already have preprocessed patches.

### Directory layout

The [Potsdam configuration](config/potsdam/sbsfcnet_potsdam.py) reads `data/potsdam` under the project root. The [Vaihingen configuration](config/vaihingen/sbsfcnet_vaihingen.py) defaults to `../data/vaihingen`. To keep both datasets under the project root, run the following in each shell used for training or evaluation.

```bash
export GEOSEG_DATA_ROOT="$PWD/data"
```

Only Vaihingen reads this variable. Point it to the parent directory of `vaihingen/`.

```text
data/
├── potsdam/
│   ├── train/
│   │   ├── images_1024/
│   │   └── masks_1024/
│   └── test/
│       ├── images_1024/
│       └── masks_1024/
├── uavid/
│   ├── train/
│   │   ├── images/
│   │   └── masks/
│   └── val/
│       ├── images/
│       └── masks/
└── vaihingen/
    ├── train/
    │   ├── images_1024/
    │   └── masks_1024/
    └── test/
        ├── images_1024/
        └── masks_1024/
```

For Potsdam and Vaihingen, pair each image patch with a single-channel class-index mask using the same file stem, for example `tile_01.tif` and `tile_01.png`.

UAVid uses matching PNG filenames in `images/` and `masks/`, for example `seq1_000000_0_0.png` in both directories.

**Evaluation protocol.** Both ISPRS configurations use the labeled `test/` split for validation and final evaluation. To reserve an independent test set, create a separate labeled validation split and update `val_dataset` before training.

### Generate patches from raw tiles

Skip this step if your patches already follow the layout above. For Potsdam and Vaihingen, place the original TIFF images and color annotations in `train_images/`, `train_masks/`, `test_images/`, and `test_masks/` under each dataset directory. The scripts pair sorted file lists, so check that the tile IDs match in order.

**Potsdam** uses IRRG images by default. Add `--rgb-image` to both commands for RGB tiles.

```bash
python tools/potsdam_patch_split.py --mode train
python tools/potsdam_patch_split.py --mode val \
  --img-dir data/potsdam/test_images --mask-dir data/potsdam/test_masks \
  --output-img-dir data/potsdam/test/images_1024 \
  --output-mask-dir data/potsdam/test/masks_1024
```

**Vaihingen** uses a 512-pixel training stride by default. The evaluation example uses a 1024-pixel stride to avoid overlapping adjacent patches.

```bash
python tools/vaihingen_patch_split.py --mode train
python tools/vaihingen_patch_split.py --mode val --stride 1024 \
  --img-dir data/vaihingen/test_images --mask-dir data/vaihingen/test_masks \
  --output-img-dir data/vaihingen/test/images_1024 \
  --output-mask-dir data/vaihingen/test/masks_1024
```

Use `--eroded` when the input annotations follow the eroded boundary naming convention. Leave `--gt` off to generate class-index masks.

**UAVid** stores frames and color annotations in separate folders within each sequence. Keep training and validation sequences separate. Use the following input layout for each split, replacing `seq1` with the actual sequence ID.

```text
data/uavid/<uavid_train or uavid_val>/seq1/
├── Images/
│   └── 000000.png
└── Labels/
    └── 000000.png
```

Generate 1024 × 1024 patches for the standard `UAVIDDataset` loader.

```bash
python tools/uavid_patch_split.py --mode train \
  --input-dir data/uavid/uavid_train \
  --output-img-dir data/uavid/train/images \
  --output-mask-dir data/uavid/train/masks

python tools/uavid_patch_split.py --mode val \
  --input-dir data/uavid/uavid_val \
  --output-img-dir data/uavid/val/images \
  --output-mask-dir data/uavid/val/masks
```

## Training

Choose the command for your dataset.

```bash
python train_supervision.py -c config/potsdam/sbsfcnet_potsdam.py
python train_supervision.py -c config/vaihingen/sbsfcnet_vaihingen.py
python train_supervision.py -c /path/to/uavid.py
```

## Evaluation

Each script loads `<weights_path>/<test_weights_name>.ckpt` from the selected configuration. To evaluate another checkpoint, update these two fields and omit the `.ckpt` extension from `test_weights_name`.

```bash
python potsdam_test.py -c config/potsdam/sbsfcnet_potsdam.py -o test_results/potsdam --rgb
python vaihingen_test.py -c config/vaihingen/sbsfcnet_vaihingen.py -o test_results/vaihingen --rgb
python uavid_test.py -c /path/to/uavid.py -o test_results/uavid --rgb
```

- `-o` sets the prediction directory.
- `--rgb` saves colorized predictions. Omit it to save class indices.
- Omit `-t` to disable test-time augmentation. Add `-t lr` or `-t d4` to use the augmentation presets in each script.

## Qualitative results

The first two columns show the input image and ground truth (GT). The rightmost column shows SBSFCNet predictions. Boxes mark the regions enlarged below each example.

### ISPRS Vaihingen

![Segmentation results on Vaihingen](assets/vaihingen.png)

### ISPRS Potsdam

![Segmentation results on Potsdam](assets/potsdam.png)

### UAVid

![Segmentation results on UAVid](assets/uavid.png)

## Acknowledgements

This project builds on [GeoSeg](https://github.com/WangLibo1995/GeoSeg). We thank the maintainers of [Mamba](https://github.com/state-spaces/mamba), [timm](https://github.com/huggingface/pytorch-image-models), and [PyTorch Wavelets](https://github.com/fbcotter/pytorch_wavelets) for their open-source implementations.

## License

See [LICENSE](LICENSE) for the GNU General Public License v3.0.
