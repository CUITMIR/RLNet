# RLNet: A Lightweight Multi-Scale Network for Precipitation Nowcasting

Standalone, single-device PyTorch implementation of the **10 → 10** RLNet
experiment. It uses the RI/TSCB version of the SimVP translator and the RDDR
training objective.
<img width="1155" height="565" alt="图片1" src="https://github.com/user-attachments/assets/bbab9e50-8987-446f-8d1a-1cec9451198f" />

## Installation

Run the following commands from the directory containing this README.
Use Python 3.10 or 3.11 and install an appropriate [PyTorch build](https://pytorch.org/get-started/locally/)
for your hardware. The remaining dependencies are listed in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python -m rlnet --help
```

## Data
 Access to the Sichuan radar data is restricted. For public data
sources, see [HKO-7](https://github.com/sxjscience/HKO-7) and
[NASA GPM IMERG](https://disc.gsfc.nasa.gov/datasets/GPM_3IMERGHH_07/summary).

## Check, train and test

Replace `./data` with your data directory. The commands are identical for
`-d sc_128` or `-d imerg`; use a separate output directory for each run.

```bash
python -m rlnet check -d hko7 --data-root ./data
python -m rlnet train -d hko7 --data-root ./data --out runs/hko7 --device cuda:0 --workers 2 --epochs 50 --batch-size 4 --lr 0.001 --seed 1
python -m rlnet test -d hko7 --data-root ./data --checkpoint runs/hko7/checkpoints/best.pt --out runs/hko7_test --device cuda:0 --workers 2 --save-arrays
```

## Provenance
The implementation is adapted from [OpenSTL](https://github.com/chengtan9907/OpenSTL).
It retains the parameter names of the RLNet variant for loading prior weights.
The training loop and data pipeline are standalone. See [NOTICE](NOTICE) and
[LICENSE](LICENSE) for attribution and licensing of the underlying code.
