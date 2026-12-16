"""Train, test, or check RLNet with a single CPU or GPU."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from . import RLNet, radar_diff_div_reg
from .data import ForecastDataset, read_splits, COUNTS
from .metrics import Scores


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "test", "check"))
    parser.add_argument("-d", "--dataset", choices=(*COUNTS, "sc"), required=True)
    parser.add_argument("--data-root", "--data_root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", "--batch_size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", "-e", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3, help="OneCycle peak learning rate")
    parser.add_argument("--out", type=Path, help="New output folder (required for training)")
    parser.add_argument("--checkpoint", type=Path, help="Model weights for test")
    parser.add_argument("--save-arrays", action="store_true",
                        help="Also save test inputs, targets and raw predictions under --out/saved")
    parser.add_argument("--custom-splits", action="store_true",
                        help="Allow counts different from the published protocol")
    parser.add_argument("--limit-batches", type=int, help="Debug only: limit batches per split")
    args = parser.parse_args()
    if args.dataset == "sc":
        args.dataset = "sc_128"
    if args.workers < 0 or args.batch_size < 1 or args.epochs < 1 or not 0 < args.lr < float("inf"):
        parser.error("Invalid worker count, batch size, epoch count or learning rate")
    if args.limit_batches is not None and args.limit_batches < 1:
        parser.error("--limit-batches must be positive")
    if args.mode == "train" and not args.out:
        parser.error("train requires --out")
    if (args.mode == "test") != bool(args.checkpoint):
        parser.error("Only test requires --checkpoint")
    if args.save_arrays and (args.mode != "test" or not args.out):
        parser.error("--save-arrays requires test and --out")
    return args


def loader(args, root, records, split):
    rows = records[split]
    if args.limit_batches:
        rows = rows[:args.limit_batches * args.batch_size]
    return DataLoader(ForecastDataset(root, args.dataset, rows),
                      batch_size=args.batch_size, shuffle=split == "train",
                      num_workers=args.workers, persistent_workers=args.workers > 0,
                      pin_memory=args.device.type == "cuda", drop_last=False)


def save_json(path, result):
    path.write_text(json.dumps(result, indent=2, default=str, allow_nan=False) + "\n",
                    encoding="utf-8")


def train(args, model, root, records, hashes):
    batches = loader(args, root, records, "train")
    validation = loader(args, root, records, "val")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=len(batches) * args.epochs,
        final_div_factor=1e4)
    best = float("inf")
    folder = args.out / "checkpoints"
    folder.mkdir()
    for epoch in range(1, args.epochs + 1):
        model.train()
        sums = torch.zeros(3, device=args.device, dtype=torch.float64)
        for step, (x, y) in enumerate(batches, 1):
            x, y = x.to(args.device), y.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            mse = F.mse_loss(pred, y)
            rddr = radar_diff_div_reg(pred, y)
            loss = mse + 0.01 * rddr
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            sums += torch.stack((loss, mse, rddr)).detach() * x.size(0)
            if step == 1 or step % 100 == 0 or step == len(batches):
                print(f"epoch={epoch}/{args.epochs} batch={step}/{len(batches)} "
                      f"loss={loss.item():.7f} mse={mse.item():.7f} rddr={rddr.item():.7f}",
                      flush=True)
        model.eval()
        with torch.inference_mode():
            val = sum(F.mse_loss(model(x.to(args.device)), y.to(args.device)).item() * len(x)
                      for x, y in validation) / len(validation.dataset)
        if not np.isfinite(val):
            raise FloatingPointError(f"Non-finite validation MSE at epoch {epoch}")
        loss_avg, mse_avg, reg_avg = (sums / len(batches.dataset)).tolist()
        result = dict(epoch=epoch, train_loss=loss_avg, train_pixel_mse=mse_avg,
                      train_rddr=reg_avg, val_pixel_mse=val)
        print(json.dumps(result), flush=True)
        with (args.out / "history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
        if val < best:
            best = val
            temp = folder / "best.tmp"
            torch.save(dict(state_dict=model.state_dict(), dataset=args.dataset,
                            split_hashes=hashes, limited=args.limit_batches is not None,
                            epoch=epoch, val_pixel_mse=val), temp)
            temp.replace(folder / "best.pt")
            print(f"New best: {folder / 'best.pt'}", flush=True)


def load_weights(model, checkpoint, dataset, hashes):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ckpt.get("dataset", dataset) != dataset or ckpt.get("split_hashes", hashes) != hashes:
        raise ValueError("Dataset or split manifest differs from the training run")
    if ckpt.get("limited"):
        print("WARNING: checkpoint was trained with --limit-batches")
    state = ckpt.get("state_dict", ckpt)
    if all(k.startswith("model.") for k in state):
        state = {k.removeprefix("model."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    print(f"Loaded {checkpoint} (epoch: {ckpt.get('epoch', 'unknown')})", flush=True)

@torch.inference_mode()
def test(args, model, batches):
    model.eval()
    scores = Scores(args.dataset)
    arrays = {}
    if args.save_arrays:
        saved = args.out / "saved"
        saved.mkdir()
        for key in ("inputs", "preds", "trues"):
            arrays[key] = np.lib.format.open_memmap(
                saved / (key + ".npy"), mode="w+", dtype=np.float32,
                shape=(len(batches.dataset), 10, 1, 128, 128))
    offset = 0
    for x, y in batches:
        pred = model(x.to(args.device)).cpu().numpy()
        scores.update(pred, y.numpy())
        for key, values in (("inputs", x.numpy()), ("preds", pred), ("trues", y.numpy())):
            if key in arrays:
                arrays[key][offset:offset + len(x)] = values
        offset += len(x)
        if offset % 100 == 0:
            print(f"Evaluated {offset}/{len(batches.dataset)}", flush=True)
    for array in arrays.values():
        array.flush()
    result = dict(dataset=args.dataset, samples=offset, **scores.compute())
    print(json.dumps(result, indent=2))
    if args.out:
        save_json(args.out / "metrics.json", result)


def main():
    args = arguments()
    args.device = torch.device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    root, records, hashes = read_splits(args.data_root, args.dataset, args.custom_splits)
    if args.mode == "check":
        for split, rows in records.items():
            ds = ForecastDataset(root, args.dataset, rows)
            for i in (0, len(ds) - 1):
                x, y = ds[i]
                if not torch.isfinite(x).all() or not torch.isfinite(y).all():
                    raise FloatingPointError(f"{split} sample {i} contains non-finite values")
            print(f"{split}: first/last clips OK, {tuple(x.shape)} -> {tuple(y.shape)}")
        return
    if args.limit_batches:
        print("DEBUG: limited run, not a benchmark result.")
    model = RLNet()
    if args.mode == "test":
        load_weights(model, args.checkpoint, args.dataset, hashes)
    model.to(args.device)
    print(f"Device: {args.device}, parameters: {sum(p.numel() for p in model.parameters()):,}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        save_json(args.out / "run.json", dict(**vars(args), split_hashes=hashes,
                  torch_version=str(torch.__version__), data_dir=str(root)))
    if args.mode == "train":
        train(args, model, root, records, hashes)
    else:
        test(args, model, loader(args, root, records, "test"))
