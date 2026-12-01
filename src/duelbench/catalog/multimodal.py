"""Vision-language benchmarks: questions about images, for models that read images."""

from __future__ import annotations

import ast

from ..registry import task
from ..scorers import Choice, Includes
from ..tasks.base import Task
from ..tasks.data import hf_dataset
from ..types import Image, Message, Sample
from ..util import LETTERS

MMMU_SUBJECTS = ["Accounting", "Agriculture", "Architecture_and_Engineering", "Art", "Art_Theory",
                 "Basic_Medical_Science", "Biology", "Chemistry", "Clinical_Medicine", "Computer_Science", "Design",
                 "Diagnostics_and_Laboratory_Medicine", "Economics", "Electronics", "Energy_and_Power", "Finance",
                 "Geography", "History", "Literature", "Manage", "Marketing", "Materials", "Math",
                 "Mechanical_Engineering", "Music", "Pharmacy", "Physics", "Psychology", "Public_Health", "Sociology"]


class _MMMUScorer:
    """Letter for multiple-choice items, the answer text for open items."""

    def __init__(self):
        self.mc, self.open = Choice(), Includes()

    async def __call__(self, sample, outcome, ctx):
        return await (self.mc if sample.choices else self.open)(sample, outcome, ctx)


@task("mmmu", tags=["multimodal", "vision", "reasoning"], variants=["all", "<subject>"],
      description="College-level questions on images in 30 subjects (900 validation items)", needs="duelbench[hf]")
def mmmu(variant: str = "all") -> Task:
    subjects = MMMU_SUBJECTS if variant in ("all", "", None) else [variant]
    for s in subjects:
        if s not in MMMU_SUBJECTS:
            raise ValueError(f"unknown MMMU subject '{s}'; one of: {', '.join(MMMU_SUBJECTS)}")

    def load():
        for subj in subjects:
            cols = [f"image_{k}" for k in range(1, 8)]
            for r in hf_dataset("MMMU/MMMU", subj, "validation", image_columns=cols):
                images = [Image(data=r[c]["bytes"]) for c in cols if r.get(c) and r[c].get("bytes")]
                options = ast.literal_eval(r["options"]) if r.get("options") else []
                mc = r.get("question_type") == "multiple-choice" and options
                yield Sample(id=r["id"], input=r["question"], choices=list(options) if mc else None,
                             target=r["answer"], group=None,
                             metadata={"images": images, "subject": subj, "difficulty": r.get("topic_difficulty")})

    def prompt(s: Sample):
        text = s.input
        if s.choices:
            opts = "\n".join(f"{LETTERS[i]}) {c}" for i, c in enumerate(s.choices))
            text = (f"{text}\n\n{opts}\n\nAnswer the multiple choice question about the image(s). The last line of "
                    f"your response should be 'Answer: $LETTER' where LETTER is one of "
                    f"{''.join(LETTERS[:len(s.choices)])}. Think step by step before answering.")
        else:
            text += "\n\nAnswer the question about the image(s). End with 'Answer: <your answer>'."
        return [Message("user", [*s.metadata["images"], text])]

    return Task(name=f"mmmu:{variant}" if variant != "all" else "mmmu", dataset=load, kind="generate",
                prompt=prompt, scorer=_MMMUScorer(), generate={"max_tokens": 4096, "temperature": 0.0},
                stratify="subject", requires={"vision"},
                oracle=lambda s: f"Answer: {s.target}",
                description="Massive Multi-discipline Multimodal Understanding: exam questions mixing text and "
                            "images (charts, diagrams, maps, tables, music sheets, chemical structures...).",
                source="https://huggingface.co/datasets/MMMU/MMMU", license="see the dataset card",
                citation="Yue et al., MMMU, CVPR (2024)", tags=["multimodal", "vision"], chance=None,
                notes=["Images are given in the order of their <image k> tags."])
