"""Text embeddings: semantic similarity."""

from __future__ import annotations

from ..registry import task
from ..scorers import spearman_metric
from ..tasks.base import Task
from ..tasks.data import hf_dataset
from ..types import Sample


@task("stsb", tags=["embeddings"], description="STS Benchmark: 1,379 sentence pairs, Spearman with human scores",
      needs="duelbench[hf]")
def stsb() -> Task:
    def load():
        for i, r in enumerate(hf_dataset("sentence-transformers/stsb", None, "test")):
            yield Sample(id=str(i), input={"text1": r["sentence1"], "text2": r["sentence2"]}, target=float(r["score"]))

    return Task(name="stsb", dataset=load, kind="embed", metric=spearman_metric(), metric_name="spearman x100",
                description="How well the cosine similarity of two sentence embeddings follows human similarity "
                            "ratings (0 to 5, rescaled), measured by Spearman's rank correlation.",
                source="https://huggingface.co/datasets/sentence-transformers/stsb", license="see the dataset card",
                citation="Cer et al., SemEval-2017 Task 1: Semantic Textual Similarity (2017)", tags=["embeddings"])
