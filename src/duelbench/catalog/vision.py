"""Image classification. Any contestant that can classify takes part: timm models
(their ImageNet outputs are mapped by WordNet id), zero-shot CLIP/SigLIP, and
vision-language chat models (they pick a letter among the classes, or name the
object when there are too many classes to list).
"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources
from pathlib import Path

from ..registry import task
from ..scorers import TopK
from ..tasks.base import Task
from ..tasks.data import hf_dataset
from ..types import Image, Sample
from ..util import data_dir, download, extract_archive

IMAGENETTE = ["n01440764", "n02102040", "n02979186", "n03000684", "n03028079", "n03394916", "n03417042",
              "n03425413", "n03445777", "n03888257"]


@lru_cache(maxsize=1)
def imagenet_classes() -> list[dict]:
    """The 1,000 ImageNet-1k classes in the standard order: WordNet id, CLIP-style name, lemmas."""
    with resources.files("duelbench.data").joinpath("imagenet_classes.json").open(encoding="utf-8") as f:
        return json.load(f)


def _labels(wnids: list[str]) -> tuple[list[str], list[str]]:
    by_id = {c["wnid"]: c for c in imagenet_classes()}
    return [by_id[w]["name"] for w in wnids], wnids


IMAGENETTE_NOTES = [
    "Contamination warning: 3,791 of the 3,925 photos (97%) carry ImageNet *training-set* file names "
    "(n01440764_10026.JPEG), so models trained on ImageNet-1k (timm's ResNets, ViTs, EfficientNets...) have seen "
    "them: their score here measures memorisation, not generalisation (ResNet-50 a1_in1k scores about 100%). "
    "Use this task to check that a setup works, or to compare models that were not trained on ImageNet (CLIP, "
    "vision-language models); to rank ImageNet-trained models, use imagenet_v2."]

IMAGE_NOTES = ["Vision-language chat models answer by letter when there are at most 26 classes; with more, they are "
               "asked to name the object as precisely as they can, and the name is matched to the classes by words "
               "(then spelling). This favours specialised classifiers: a chat model that answers 'fish' or 'dog' "
               "loses an item whose class is a species or a breed."]


@task("imagenette", tags=["vision", "classification"],
      description="10 easy ImageNet classes, 3,925 validation photos (fast.ai, open)")
def imagenette(size: int = 160) -> Task:
    """Imagenette: a 10-class subset of ImageNet, quick to download (99 MB at 160 px)."""
    labels, wnids = _labels(IMAGENETTE)

    def load():
        url = f"https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-{int(size)}.tgz"
        archive = download(url, data_dir("imagenette") / f"imagenette2-{int(size)}.tgz")
        root = extract_archive(archive, data_dir("imagenette") / f"imagenette2-{int(size)}")
        val = root / f"imagenette2-{int(size)}" / "val"
        for wnid in IMAGENETTE:
            for p in sorted((val / wnid).glob("*.JPEG")):
                yield Sample(id=p.stem, input=Image(path=str(p)), target=wnid)

    return Task(name="imagenette", dataset=load, kind="classify", labels=labels, label_ids=wnids, scorer=TopK(5),
                stratify="target", chance=0.1, metric_name="top-1 accuracy",
                description="Photos of 10 easily told apart ImageNet classes (tench, springer, cassette player, "
                            "chain saw, church, French horn, garbage truck, gas pump, golf ball, parachute).",
                source="https://github.com/fastai/imagenette", license="Apache-2.0 (images from ImageNet)",
                citation="J. Howard, Imagenette (2019)", tags=["vision", "classification"],
                notes=IMAGENETTE_NOTES + IMAGE_NOTES)


@task("imagenet_v2", tags=["vision", "classification"],
      description="ImageNetV2 matched-frequency: 10,000 new test photos for ImageNet-1k (1.3 GB, open)")
def imagenet_v2() -> Task:
    classes = imagenet_classes()
    labels, wnids = [c["name"] for c in classes], [c["wnid"] for c in classes]

    def load():
        url = "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz"
        archive = download(url, data_dir("imagenet_v2") / "imagenetv2-matched-frequency.tar.gz")
        root = extract_archive(archive, data_dir("imagenet_v2") / "matched-frequency")
        base = next(p for p in root.iterdir() if p.is_dir())
        for k in range(1000):
            for p in sorted((base / str(k)).glob("*")):
                yield Sample(id=f"{k}/{p.stem}", input=Image(path=str(p)), target=wnids[k])

    return Task(name="imagenet_v2", dataset=load, kind="classify", labels=labels, label_ids=wnids, scorer=TopK(5),
                stratify="target", chance=0.001, metric_name="top-1 accuracy",
                description="A fresh test set collected like the original ImageNet validation set; models typically "
                            "lose 10 to 15 points compared with ImageNet, which measures how well they generalise.",
                source="https://huggingface.co/datasets/vaishaal/ImageNetV2", license="MIT",
                citation="Recht et al., Do ImageNet Classifiers Generalize to ImageNet?, ICML (2019)",
                tags=["vision", "classification"], notes=IMAGE_NOTES)


@task("imagenet", tags=["vision", "classification"],
      description="ImageNet-1k validation (official, gated): the reference for image classifiers",
      needs="duelbench[hf] + HF token (gated)")
def imagenet(pool: int = 5000) -> Task:
    """ILSVRC-2012 validation set. `pool` images are streamed (the set is in random class order),
    then --limit draws a class-balanced subset from them."""
    classes = imagenet_classes()
    labels, wnids = [c["name"] for c in classes], [c["wnid"] for c in classes]

    def load():
        ds = hf_dataset("ILSVRC/imagenet-1k", None, "validation", streaming=True, image_columns=["image"])
        for i, r in enumerate(ds):
            if i >= int(pool):
                break
            img = r["image"]
            yield Sample(id=Path(str(img.get("path") or f"val_{i}")).stem, input=Image(data=img["bytes"]),
                         target=wnids[int(r["label"])])

    return Task(name="imagenet", dataset=load, kind="classify", labels=labels, label_ids=wnids, scorer=TopK(5),
                stratify="target", chance=0.001, metric_name="top-1 accuracy",
                description="The ILSVRC-2012 validation photos (50,000, 1,000 classes), the usual reference for "
                            "image classifiers.",
                source="https://huggingface.co/datasets/ILSVRC/imagenet-1k",
                license="ImageNet terms of access (non-commercial research)",
                citation="Russakovsky et al., ImageNet Large Scale Visual Recognition Challenge, IJCV (2015)",
                tags=["vision", "classification"], notes=IMAGE_NOTES + [
                    "Streams the first `pool` validation images (-T pool=N); the set is in random class order."])
