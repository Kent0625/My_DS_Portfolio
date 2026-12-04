"""Sequence-level inputs. Paths and simulator metadata never enter the network."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch

FIVE = [
    "working_distance_mm_mean",
    "pupil_diameter_mm_mean",
    "pupil_diameter_mm_var",
    "brightness_mean",
    "brightness_var",
]


@dataclass
class Corpus:
    frames: torch.Tensor  # sample, time, channel, y, x
    features: torch.Tensor
    target: torch.Tensor
    group: np.ndarray
    base: np.ndarray
    split: np.ndarray
    fingerprint: str


def descriptors(frames):
    x = frames[:, 0, 0]
    center = x[:, 4:12, 4:12]
    stats = [
        x.mean((1, 2)),
        x.std((1, 2)),
        center.mean((1, 2)),
        center.std((1, 2)),
        x.diff(dim=2).abs().mean((1, 2)),
        center[:, :4].mean((1, 2)),
        center[:, 4:].mean((1, 2)),
    ]
    return torch.stack(stats, dim=1)


def part3_table(root, participant_map=None):
    """Require exact manifest coverage before selecting any evaluation rows."""
    root = Path(root)
    keys = ["instance_id", "base_image", "category", "se_diopters"]
    data = pd.read_csv(root / "simulation_output1/data.csv")
    splits = pd.read_csv(root / "results1/splits.csv")
    for table in (data, splits):
        if table[keys].isna().any().any() or not table.instance_id.is_unique:
            raise ValueError("Missing join key or nonunique sequence")
        if not np.isfinite(table.se_diopters).all():
            raise ValueError("Nonfinite simulated target")
    frame = data.merge(
        splits[keys + ["split"]], on=keys, how="outer", validate="1:1", indicator=True
    )
    if not frame._merge.eq("both").all():
        raise ValueError("Unmatched split records")
    if frame.split.isna().any() or set(frame.split) != {"train", "val", "test"}:
        raise ValueError(
            "Expected train, val and test with no unknown or missing split"
        )
    groups = frame.base_image
    if participant_map is not None:
        mapping = pd.read_csv(participant_map, dtype=str)
        if (
            mapping[["base_image", "group_id"]].isna().any().any()
            or not mapping.base_image.is_unique
            or set(mapping.base_image) != set(frame.base_image.astype(str))
        ):
            raise ValueError("Participant map must cover each base exactly once")
        groups = frame.base_image.astype(str).map(
            mapping.set_index("base_image").group_id
        )
    if frame.groupby(groups).split.nunique().ne(1).any():
        raise ValueError("An evaluation group crosses historical splits")
    return frame, groups


def load_corpus(root, kind, extra_columns=(), participant_map=None):
    root = Path(root)
    if kind == "companion":
        if participant_map is not None:
            raise ValueError("The companion corpus already defines participant groups")
        source = root / "hybrid_data"
        df = pd.read_csv(source / "metadata.csv")
        if not (df.synthetic.eq(1) & df.clinical_ground_truth.eq(0)).all():
            raise ValueError("Expected the synthetic companion corpus")
        files = [[name] for name in df.path]
        group, base, y = df.subject_id, df.base_id, df.diopter
    else:
        source = root / "simulation_output1"
        df, group = part3_table(root, participant_map)
        files = [s.split(";") for s in df.frame_files]
        if any(len(names) != 5 for names in files):
            raise ValueError("Expected five frames per sequence")
        blocked = set(
            FIVE
            + [
                "instance_id",
                "base_image",
                "category",
                "se_diopters",
                "frame_files",
                "split",
                "seed",
            ]
        )
        if extra_columns and (
            len(extra_columns) != 2
            or len(set(extra_columns)) != 2
            or blocked.intersection(extra_columns)
        ):
            raise ValueError(
                "Expected two distinct, reviewed pixel-derived slope columns"
            )
        base = df.base_image
        y = df.se_diopters
    if df.split.isna().any() or set(df.split) != {"train", "val", "test"}:
        raise ValueError("Incomplete split")
    if (
        group.isna().any()
        or base.isna().any()
        or df.groupby(group).split.nunique().max() != 1
    ):
        raise ValueError("Missing or shared group")
    if group.groupby(base).nunique().max() != 1:
        raise ValueError("Base assigned to multiple groups")

    result, seen, used_paths = [], {}, set()
    fingerprint = hashlib.sha256()
    for group_id, names in zip(group, files):
        frames = []
        for name in names:
            path = (source / name).resolve()
            if not path.is_relative_to(source.resolve()) or path in used_paths:
                raise ValueError("Repeated or external frame path")
            used_paths.add(path)
            with Image.open(path) as im:
                gray = im.convert("L")
                digest = hashlib.sha256(gray.tobytes()).digest()
                if seen.setdefault(digest, group_id) != group_id:
                    raise ValueError("Duplicate frame content across evaluation groups")
                fingerprint.update(digest)
                frames.append(np.asarray(gray.resize((16, 16), Image.Resampling.BOX)))
        result.append(frames)
    images = torch.from_numpy(np.asarray(result)).float().unsqueeze(2) / 255
    features = (
        descriptors(images)
        if kind == "companion"
        else torch.tensor(df[FIVE + list(extra_columns)].values, dtype=torch.float32)
    )
    target = torch.tensor(y.values, dtype=torch.float32)
    if not torch.isfinite(features).all() or not torch.isfinite(target).all():
        raise ValueError("Nonfinite feature or target")
    group_codes = pd.factorize(group, sort=True)[0]
    base_codes = pd.factorize(base, sort=True)[0]
    for a in [
        features.numpy(),
        target.numpy(),
        group_codes,
        base_codes,
        df.split.to_numpy(dtype="S5"),
    ]:
        fingerprint.update(a.tobytes())
    return Corpus(
        images,
        features,
        target,
        group_codes,
        base_codes,
        df.split.values,
        fingerprint.hexdigest(),
    )


def partitions(corpus, cfg, size=False):
    groups = np.unique(corpus.group)
    if not size:
        if len(groups) < 4:
            raise ValueError("Need at least four groups")
        for i, test in enumerate(groups):
            valid = np.take(groups, [i + 1, i + 2], mode="wrap")
            tr = ~np.isin(corpus.group, [test, *valid])
            yield (
                f"outer{i:02}",
                np.flatnonzero(tr),
                np.flatnonzero(np.isin(corpus.group, valid)),
                np.flatnonzero(corpus.group == test),
            )
        return
    train, val, test = [
        np.flatnonzero(corpus.split == s) for s in ("train", "val", "test")
    ]
    rng = np.random.default_rng(cfg["split_seed"])
    rows = rng.permutation(train)
    people = rng.permutation(np.unique(corpus.group[train]))
    for fraction in cfg["fractions"]:
        if fraction == 1:
            yield "full100", train, val, test
        else:
            yield (
                f"rows{round(100 * fraction):02}",
                np.sort(rows[: max(1, round(len(rows) * fraction))]),
                val,
                test,
            )
            chosen = people[: max(1, round(len(people) * fraction))]
            yield (
                f"groups{round(100 * fraction):02}",
                train[np.isin(corpus.group[train], chosen)],
                val,
                test,
            )
