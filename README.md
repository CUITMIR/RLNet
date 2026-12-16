# RLNet: A Lightweight Multi-Scale Network for Precipitation Nowcasting

Standalone, single-device PyTorch implementation of the **10 → 10** RLNet
experiment. It uses the RI/TSCB version of the SimVP translator and the RDDR
training objective. No OpenSTL installation, Lightning, custom CUDA extensions,
pretrained weights or network access are needed to run the code.

## Installation

Run the following commands from the directory containing this README.
Use Python 3.10 or 3.11 and install an appropriate [PyTorch build](https://pytorch.org/get-started/locally/)
for your hardware. The remaining dependencies are listed in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python -m rlnet --help
```

Verified environment: Python 3.10, PyTorch 2.1.1 (CUDA 11.8), NumPy 1.26.4,
Pillow 11.1.0 and scikit-image 0.19.3. Use only trusted tensor files.

## Data

This repository consumes **preprocessed** data and three split manifests per
dataset. The original observations, manifests, checkpoints and run outputs are
not bundled. Access to the Sichuan radar data is restricted. For public data
sources, see [HKO-7](https://github.com/sxjscience/HKO-7) and
[NASA GPM IMERG](https://disc.gsfc.nasa.gov/datasets/GPM_3IMERGHH_07/summary).
The upstream downloads alone do not recreate the exact experimental splits.

```text
data/
  hko7/
    train_set.txt   val_set.txt   test_set.txt
    images/         # grayscale radar images; denoised_images/ takes priority if present
  sc_128/
    train_set.txt   val_set.txt   test_set.txt
    128x128/        # one [1,128,128] tensor per .pt file
  imerg/
    train_set.txt   val_set.txt   test_set.txt
    image_data/     # numbered [10,1,128,128] tensors: 0.pt, 1.pt, ...
```

Each manifest is a JSON array or a Python literal list of records, in time
order. Each input/target pair consists of ten frames each.

- **HKO-7:** Each row lists 20 basenames including extensions, in chronological
  order. Images are converted to grayscale, bilinearly resized to 128 × 128 and
  divided by 255. `valid_set.txt` is accepted only as a fallback for `val_set.txt`.
- **SC:** Each row lists 20 frame stems, e.g. timestamp strings. The loader
  appends `.pt` if needed. Both `sc` and `sc_128` select the 128 × 128 dataset.
- **IMERG:** Each row contains two nonnegative block IDs, e.g. `[0, 1]`. The
  first is the input and the second the target. Blocks may be shared within a
  split, never across splits. Flat numbered files and legacy `train_v2/` plus
  `val_v2/` layouts with global manifest indices are also supported.

SC and IMERG tensors must already use the original normalized intensity
encoding, not raw dBZ or mm/h. The loader casts tensors to float32 without
additional normalization. See `rlnet/metrics.py` for the exact threshold mapping.

| Dataset flag | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| hko7 | 3,872 | 828 | 834 |
| sc_128 | 4,040 | 863 | 862 |
| imerg | 4,367 | 935 | 935 |

Pass the common parent directory or the dataset folder itself. Paths are
resolved only under the specified root. The loader checks counts and rejects
overlapping frame or block IDs across splits. Missing test files are errors.
For experiments with different split counts, pass `--custom-splits`; this
does not disable the overlap check. Counts alone cannot certify split identity.
Each run records hashes of the ordered manifests in `run.json`. Testing a
native checkpoint verifies the dataset and all three hashes.

## Check, train and test

Replace `./data` with your data directory. The commands are identical for
`-d sc_128` or `-d imerg`; use a separate output directory for each run.

```bash
python -m rlnet check -d hko7 --data-root ./data
python -m rlnet train -d hko7 --data-root ./data --out runs/hko7 --device cuda:0 --workers 2 --epochs 50 --batch-size 4 --lr 0.001 --seed 1
python -m rlnet test -d hko7 --data-root ./data --checkpoint runs/hko7/checkpoints/best.pt --out runs/hko7_test --device cuda:0 --workers 2 --save-arrays
```

`check` validates the manifests and reads the first and last clips of each
split. For a quick pipeline check use a new run directory, `--epochs 2` and
`--limit-batches 3` during training; also pass `--limit-batches 3` when testing.
This restricts each split to its first three batches before training shuffle
and shortens the learning-rate schedule. **Limited runs are not benchmarks.**
Use `--device cpu` for CPU-only systems. Set `--workers 0` for in-process loading.

Output directories must be new. Training writes `run.json`, `history.jsonl`
and the best validation checkpoint, `checkpoints/best.pt`. Testing prints
metrics and writes `metrics.json` if `--out` is provided. With `--save-arrays`,
test inputs, raw predictions and targets are written as `saved/inputs.npy`,
`saved/preds.npy` and `saved/trues.npy` in test-manifest order. Each array
has shape [N, 10, 1, 128, 128]. Do not upload these arrays with the source.

Testing also accepts a matching plain PyTorch state dictionary, including
OpenSTL keys prefixed by `model.`. Use a weights-only export for old Lightning
checkpoints that contain Python scheduler objects. No non-strict loading or
fallback to unrestricted checkpoint deserialization is used.

## Experiment conventions

- **Network:** 6,139,085 trainable parameters. Spatial width 64, translator
  width 256, two spatial blocks and six blocks per translator path.
  RI concatenates four branches (3, 5, 7 and 11) before learned fusion and
  shortcut addition. Only the first RI block uses TSCB (640 → 70 → 128).
- **Training:** FP32 Adam with OneCycleLR (peak 0.001), batch size 4, 50 epochs,
  seed 1. The loss is pixel MSE + 0.01 × RDDR. RDDR matches growth and decay
  with equal weights over scales 1 and 2, using only the nine adjacent forecast
  transitions. The validation criterion is pixel MSE only. Testing runs
  separately and does not select checkpoints.
- **Evaluation:** To match the source OpenSTL experiment, test MSE is the mean
  over samples and forecast times of the **sum** of squared errors over the
  image, before clipping. Divide by 16,384 for pixel MSE. SSIM and CSI use
  forecasts clipped to [0, 1]. SSIM explicitly sets `data_range=2.0` to match
  the legacy scikit-image floating-point default. CSI is the mean of
  `hits / (hits + misses + false alarms + 1)` over individual frames, including
  empty frames. This is the source's smoothed frame metric, not a pooled
  episode-level score. Compare only with models scored using the same conventions.

## Provenance

The implementation is adapted from [OpenSTL](https://github.com/chengtan9907/OpenSTL).
It retains the parameter names of the RLNet variant for loading prior weights.
The training loop and data pipeline are standalone. See [NOTICE](NOTICE) and
[LICENSE](LICENSE) for attribution and licensing of the underlying code.
