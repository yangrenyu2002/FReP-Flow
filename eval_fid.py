import argparse
import hashlib
import importlib.metadata
import json
import os
import random
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from PIL import Image
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance
from tqdm import tqdm

from training.data_utils import convert_5ch_to_3ch, convert_6ch_to_3ch
from training.dataloader import CellDataLoader_Eval


def read_img_from_path(img_path):
    with Image.open(img_path) as img:
        img = img.convert("RGB")
        return torch.from_numpy(np.array(img)).permute(2, 0, 1).float()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_class_list(path):
    if path is None:
        return None

    with open(path, "r", encoding="utf-8") as handle:
        classes = [line.strip() for line in handle if line.strip() and not line.lstrip().startswith("#")]

    if not classes:
        raise ValueError(f"Class list is empty: {path}")
    duplicates = [name for name, count in Counter(classes).items() if count > 1]
    if duplicates:
        raise ValueError(f"Class list contains duplicates: {duplicates[:5]}")
    return classes


def set_reproducible_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def read_generated_sample(image_root, target_class, file_name, treatment_index):
    class_dir = os.path.join(image_root, target_class)
    candidates = [
        os.path.join(class_dir, f"{file_name}.png"),
        os.path.join(class_dir, f"{int(treatment_index)}.png"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return read_img_from_path(path)
    raise FileNotFoundError("Generated sample not found. Tried: " + ", ".join(candidates))


def make_metrics(device, kid_subset_size=100):
    fid = FrechetInceptionDistance(normalize=True).to(device, non_blocking=True)
    kid = KernelInceptionDistance(subset_size=kid_subset_size, normalize=True).to(
        device, non_blocking=True
    )
    return fid, kid


def update_metric_in_chunks(metric, real, fake, device, chunk_size=32):
    for start in range(0, len(real), chunk_size):
        metric.update(real[start : start + chunk_size].to(device), real=True)
    for start in range(0, len(fake), chunk_size):
        metric.update(fake[start : start + chunk_size].to(device), real=False)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate generated CellFlux images with a reproducible class protocol."
    )
    parser.add_argument("--model_name", type=str, required=True, help="Name of the model")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset config name")
    parser.add_argument("--output_name", type=str, default=None, help="Output name under outputs/evaluation")
    parser.add_argument("--num_to_cal", type=int, default=20480, help="Maximum number of matched samples")
    parser.add_argument("--image_root", type=str, required=True, help="Generated image root")
    parser.add_argument(
        "--class_list_path",
        type=str,
        default=None,
        help="One perturbation class per line. All four metrics use only these classes.",
    )
    parser.add_argument(
        "--conditional_class_count",
        type=int,
        default=50,
        help="Conditional classes sampled for RxRx1 only when no fixed class list is supplied",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for class selection and KID subsets")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=10)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device, for example cuda or cpu",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="Optional checkpoint used to generate images; its SHA256 is recorded",
    )
    return parser.parse_args()


def main():
    cli_args = parse_args()
    if cli_args.num_to_cal < 100:
        raise ValueError("num_to_cal must be at least 100 for the overall KID metric")
    if cli_args.conditional_class_count < 1:
        raise ValueError("conditional_class_count must be positive")
    if not os.path.isdir(cli_args.image_root):
        raise FileNotFoundError(f"Generated image root does not exist: {cli_args.image_root}")
    if cli_args.checkpoint_path and not os.path.isfile(cli_args.checkpoint_path):
        raise FileNotFoundError(f"Checkpoint does not exist: {cli_args.checkpoint_path}")

    set_reproducible_seed(cli_args.seed)
    fixed_classes = load_class_list(cli_args.class_list_path)
    fixed_class_set = set(fixed_classes) if fixed_classes else None
    device = torch.device(cli_args.device)

    yaml_path = os.path.join("configs", f"{cli_args.dataset}.yaml")
    with open(yaml_path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    args = SimpleNamespace(**cfg)
    args.batch_size = cli_args.batch_size
    args.iter_ctrl = False
    args.pin_mem = device.type == "cuda"
    args.num_workers = cli_args.num_workers

    datamodule = CellDataLoader_Eval(args)
    data_loader_test = datamodule.test_dataloader()
    id2mol = datamodule.id2mol
    available_classes = set(id2mol.values())
    if fixed_classes:
        unknown_classes = [name for name in fixed_classes if name not in available_classes]
        if unknown_classes:
            raise ValueError(f"Classes absent from dataset metadata: {unknown_classes[:10]}")

    fid_metric, kid_metric = make_metrics(device)
    generated_samples = {name: [] for name in available_classes}
    target_samples = {name: [] for name in available_classes}
    sample_num = 0
    channel_order = [0, 1, 2]

    for batch in tqdm(data_loader_test):
        x_real, y_trg = batch["X"], batch["mols"]
        _, idx_trt = batch["idx_ctrl"], batch["idx_trt"]
        _, img_file_trt = batch["file_names"]
        _, x_real_trt = x_real

        target_classes = [id2mol[y.item()] for y in y_trg]
        selected_indices = [
            index
            for index, target_class in enumerate(target_classes)
            if fixed_class_set is None or target_class in fixed_class_set
        ]
        remaining = cli_args.num_to_cal - sample_num
        selected_indices = selected_indices[:remaining]
        if not selected_indices:
            if sample_num >= cli_args.num_to_cal:
                break
            continue

        if args.dataset_name == "rxrx1":
            x_real_trt = convert_6ch_to_3ch(x_real_trt)
        elif args.dataset_name == "cpg0000":
            x_real_trt = convert_5ch_to_3ch(x_real_trt)

        index_tensor = torch.as_tensor(selected_indices, dtype=torch.long)
        real_samples = x_real_trt.index_select(0, index_tensor)
        real_samples = torch.clamp(real_samples * 0.5 + 0.5, min=0.0, max=1.0)
        real_samples = torch.floor(real_samples * 255).to(torch.float32) / 255.0
        real_samples = real_samples[:, channel_order, :, :].to(device)

        selected_classes = [target_classes[index] for index in selected_indices]
        synthetic_samples = [
            read_generated_sample(
                cli_args.image_root,
                target_classes[index],
                img_file_trt[index],
                idx_trt[index],
            )
            for index in selected_indices
        ]
        synthetic_samples = torch.stack(synthetic_samples).to(device, dtype=torch.float32) / 255.0
        synthetic_samples = synthetic_samples[:, channel_order, :, :]

        for index, target_class in enumerate(selected_classes):
            generated_samples[target_class].append(synthetic_samples[index].cpu())
            target_samples[target_class].append(real_samples[index].cpu())

        fid_metric.update(real_samples, real=True)
        fid_metric.update(synthetic_samples, real=False)
        kid_metric.update(real_samples, real=True)
        kid_metric.update(synthetic_samples, real=False)

        sample_num += len(selected_indices)
        if sample_num >= cli_args.num_to_cal:
            break

    if sample_num < 100:
        raise RuntimeError(f"Only {sample_num} matched samples were found; at least 100 are required")

    observed_classes = [name for name, samples in generated_samples.items() if samples]
    if fixed_classes:
        missing_classes = [name for name in fixed_classes if not generated_samples[name]]
        if missing_classes:
            raise RuntimeError(f"Fixed classes without matched samples: {missing_classes[:10]}")
        conditional_classes = fixed_classes
    elif args.dataset_name == "rxrx1":
        if len(observed_classes) < cli_args.conditional_class_count:
            raise RuntimeError(
                f"Only {len(observed_classes)} classes have samples; "
                f"cannot select {cli_args.conditional_class_count}"
            )
        rng = np.random.default_rng(cli_args.seed)
        conditional_classes = rng.choice(
            sorted(observed_classes), cli_args.conditional_class_count, replace=False
        ).tolist()
    else:
        conditional_classes = sorted(observed_classes)

    fid = fid_metric.compute()
    kid_mean, kid_std = kid_metric.compute()
    fid_per_class = {}
    kid_per_class = {}

    for target_class in conditional_classes:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        generated_class = torch.stack(generated_samples[target_class])
        target_class_samples = torch.stack(target_samples[target_class])
        if len(generated_class) < 2:
            raise RuntimeError(f"Class {target_class} has fewer than two matched samples")

        class_fid = FrechetInceptionDistance(normalize=True).to(device, non_blocking=True)
        update_metric_in_chunks(class_fid, target_class_samples, generated_class, device)
        fid_per_class[target_class] = float(class_fid.compute().cpu().item())

        subset_size = min(len(generated_class), 100)
        class_kid = KernelInceptionDistance(subset_size=subset_size, normalize=True).to(
            device, non_blocking=True
        )
        update_metric_in_chunks(class_kid, target_class_samples, generated_class, device)
        class_kid_mean, class_kid_std = class_kid.compute()
        kid_per_class[target_class] = {
            "mean": float(class_kid_mean.cpu().item()),
            "std": float(class_kid_std.cpu().item()),
        }
        print(
            f"{target_class} ({len(generated_class)}): "
            f"FID={fid_per_class[target_class]}, KID={kid_per_class[target_class]}"
        )

    average_fid = float(np.mean(list(fid_per_class.values())))
    average_kid_mean = float(np.mean([value["mean"] for value in kid_per_class.values()]))
    average_kid_std = float(np.mean([value["std"] for value in kid_per_class.values()]))
    samples_per_class = {
        name: len(generated_samples[name])
        for name in conditional_classes
    }

    results = {
        "synthetic_samples_path": cli_args.image_root,
        "FIDo": float(fid.cpu().item()),
        "KIDo": {"mean": float(kid_mean.cpu().item()), "std": float(kid_std.cpu().item())},
        "FIDc": average_fid,
        "KIDc": {"mean": average_kid_mean, "std": average_kid_std},
        "overall_fid": float(fid.cpu().item()),
        "overall_kid": {"mean": float(kid_mean.cpu().item()), "std": float(kid_std.cpu().item())},
        "average_fid": average_fid,
        "average_kid": {"mean": average_kid_mean, "std": average_kid_std},
        "selected_classes": conditional_classes,
        "fid_per_class": fid_per_class,
        "kid_per_class": kid_per_class,
        "evaluation_protocol": {
            "protocol": "fixed matched classes" if fixed_classes else "legacy dataset scope",
            "dataset": args.dataset_name,
            "requested_num_samples": cli_args.num_to_cal,
            "num_samples_evaluated": sample_num,
            "num_conditional_classes": len(conditional_classes),
            "samples_per_class": samples_per_class,
            "class_list_path": cli_args.class_list_path,
            "class_list_sha256": sha256_file(cli_args.class_list_path) if cli_args.class_list_path else None,
            "seed": cli_args.seed,
            "image_root": os.path.normpath(cli_args.image_root),
            "checkpoint_path": os.path.normpath(cli_args.checkpoint_path) if cli_args.checkpoint_path else None,
            "checkpoint_sha256": sha256_file(cli_args.checkpoint_path) if cli_args.checkpoint_path else None,
            "config_path": os.path.normpath(yaml_path),
            "config_sha256": sha256_file(yaml_path),
            "device": str(device),
            "versions": {
                "numpy": np.__version__,
                "pillow": package_version("pillow"),
                "torch": torch.__version__,
                "torch-fidelity": package_version("torch-fidelity"),
                "torchmetrics": package_version("torchmetrics"),
            },
        },
    }

    output_name = (
        f"{cli_args.model_name}_{cli_args.dataset}_{cli_args.num_to_cal}"
        if cli_args.output_name is None
        else cli_args.output_name
    )
    output_path = os.path.join("outputs", "evaluation", f"{output_name}.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=4)

    print(f"Overall FID: {results['FIDo']}")
    print(f"Overall KID: {results['KIDo']}")
    print(f"Average FID: {results['FIDc']}")
    print(f"Average KID: {results['KIDc']}")
    print(f"Evaluated {sample_num} samples from {len(conditional_classes)} conditional classes")
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
