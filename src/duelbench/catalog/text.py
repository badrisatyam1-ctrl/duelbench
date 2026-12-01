"""Language-model benchmarks: knowledge, reasoning, maths, factuality.

Prompts follow the reference implementations (OpenAI simple-evals, MathArena,
TIGER-Lab, the HLE repository) in their zero-shot chain-of-thought form, so a
chat model may reason before answering. Datasets are downloaded on first use and
never redistributed.
"""

from __future__ import annotations

import ast
import random

from ..registry import task
from ..scorers import Choice, Judge, Math, Number
from ..tasks.base import Task
from ..tasks.data import fetch, hf_dataset, read_rows
from ..types import Image, Sample
from ..util import LETTERS

COT_CHOICE = ("Answer the following multiple choice question. The last line of your response should be of the "
              "form 'Answer: $LETTER' (without quotes) where LETTER is one of {letters}. Think step by step "
              "before answering.\n\n{question}\n\n{options}")


def _choice_prompt(s: Sample) -> str:
    n = len(s.choices or [])
    opts = "\n".join(f"{LETTERS[i]}) {c}" for i, c in enumerate(s.choices or []))
    return COT_CHOICE.format(letters="".join(LETTERS[:n]), question=s.input, options=opts)


# --------------------------------------------------------------------- GSM8K


@task("gsm8k", tags=["llm", "math"], description="Grade-school maths word problems (1,319, numeric answer)",
      needs="duelbench[hf]")
def gsm8k() -> Task:
    def load():
        for i, r in enumerate(hf_dataset("openai/gsm8k", "main", "test")):
            target = r["answer"].split("####")[-1].strip().replace(",", "")
            yield Sample(id=str(i), input=r["question"], target=target)

    return Task(
        name="gsm8k", dataset=load, kind="generate",
        prompt=("Solve the following math problem step by step. The last line of your response should be of the "
                "form \"ANSWER: $ANSWER\" (without quotes) where $ANSWER is the answer to the problem.\n\n"
                "{{ input }}"),
        scorer=Number(), generate={"max_tokens": 2048, "temperature": 0.0},
        oracle=lambda s: f"ANSWER: {s.target}",
        description="Grade-school maths word problems that need 2 to 8 steps. Saturated for frontier models, "
                    "still discriminating for small local models.",
        source="https://huggingface.co/datasets/openai/gsm8k", license="MIT",
        citation="Cobbe et al., Training Verifiers to Solve Math Word Problems, arXiv:2110.14168 (2021)",
        tags=["llm", "math"], chance=0.0)


# --------------------------------------------------------------------- MMLU-Pro


@task("mmlu_pro", tags=["llm", "knowledge", "reasoning"], variants=["<category>"],
      description="Harder 10-option MMLU across 14 fields (12,032 questions)", needs="duelbench[hf]")
def mmlu_pro(variant: str | None = None) -> Task:
    def load():
        for r in hf_dataset("TIGER-Lab/MMLU-Pro", None, "test"):
            if variant and r["category"].lower() != variant.lower():
                continue
            yield Sample(id=str(r["question_id"]), input=r["question"], choices=list(r["options"]),
                         target=LETTERS[int(r["answer_index"])], metadata={"category": r["category"]})

    return Task(
        name="mmlu_pro" + (f":{variant}" if variant else ""), dataset=load, kind="choice", prompt=_choice_prompt,
        scorer=Choice(), generate={"max_tokens": 4096, "temperature": 0.0}, stratify="category",
        description="Multiple-choice questions with 10 options over 14 fields (law, maths, physics, health...), "
                    "built to be harder and less noisy than MMLU.",
        source="https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro", license="MIT",
        citation="Wang et al., MMLU-Pro, NeurIPS Datasets and Benchmarks (2024)", tags=["llm", "knowledge"],
        chance=0.1, choice_instruction="")


# --------------------------------------------------------------------- ARC-Challenge


@task("arc_challenge", tags=["llm", "reasoning"], description="Grade-school science questions, challenge set (1,172)",
      needs="duelbench[hf]")
def arc_challenge() -> Task:
    def load():
        for r in hf_dataset("allenai/ai2_arc", "ARC-Challenge", "test"):
            labels = list(r["choices"]["label"])
            yield Sample(id=r["id"], input=r["question"], choices=list(r["choices"]["text"]),
                         target=LETTERS[labels.index(r["answerKey"])])

    return Task(name="arc_challenge", dataset=load, kind="choice", prompt=_choice_prompt, scorer=Choice(),
                generate={"max_tokens": 2048, "temperature": 0.0}, choice_instruction="",
                description="Science exam questions that retrieval and word co-occurrence methods fail on.",
                source="https://huggingface.co/datasets/allenai/ai2_arc", license="CC BY-SA 4.0",
                citation="Clark et al., Think you have Solved Question Answering? Try ARC, arXiv:1803.05457 (2018)",
                tags=["llm", "reasoning"], chance=0.25)


# --------------------------------------------------------------------- GPQA Diamond


@task("gpqa_diamond", tags=["llm", "reasoning", "frontier"],
      description="198 graduate-level 'Google-proof' science questions", needs="duelbench[hf] + HF token (gated)")
def gpqa_diamond() -> Task:
    def load():
        for i, r in enumerate(hf_dataset("Idavidrein/gpqa", "gpqa_diamond", "train")):
            options = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
            rid = str(r.get("Record ID") or i)
            order = list(range(4))
            random.Random(f"gpqa|{rid}").shuffle(order)  # fixed shuffle, identical for every contestant
            choices = [options[k].strip() for k in order]
            yield Sample(id=rid, input=r["Question"].strip(), choices=choices, target=LETTERS[order.index(0)],
                         metadata={"domain": r.get("High-level domain")})

    return Task(name="gpqa_diamond", dataset=load, kind="choice", prompt=_choice_prompt, scorer=Choice(),
                generate={"max_tokens": 8192, "temperature": 0.0}, choice_instruction="", redact=True,
                description="Questions written by PhD experts in biology, physics and chemistry; experts reach "
                            "65-74%, skilled non-experts with web access 34%.",
                source="https://huggingface.co/datasets/Idavidrein/gpqa", license="CC BY 4.0",
                citation="Rein et al., GPQA: A Graduate-Level Google-Proof Q&A Benchmark, COLM (2024)",
                tags=["llm", "reasoning", "frontier"], chance=0.25,
                notes=["The authors ask that the questions are not published online: reports show item ids only.",
                       "Near saturation for frontier models (above 90% in 2026)."])


# --------------------------------------------------------------------- AIME


@task("aime", tags=["llm", "math", "frontier"], variants=["2026", "2025"],
      description="American Invitational Mathematics Examination (30 problems/year, integer answers)",
      needs="duelbench[hf]")
def aime(variant: str = "2026") -> Task:
    repo = {"2025": "MathArena/aime_2025", "2026": "MathArena/aime_2026"}.get(str(variant))
    if repo is None:
        raise ValueError("aime variants: 2025, 2026")

    def load():
        for r in hf_dataset(repo, None, "train"):
            yield Sample(id=f"{variant}-{int(r['problem_idx']):02d}", input=r["problem"],
                         target=str(int(r["answer"])))

    return Task(name=f"aime:{variant}", dataset=load, kind="generate",
                prompt="{{ input }}\n\nPlease reason step by step, and put your final answer within \\boxed{}.",
                scorer=Number(), generate={"max_tokens": 16384, "temperature": 0.0},
                oracle=lambda s: f"\\boxed{{{s.target}}}",
                description="Competition maths; answers are integers from 0 to 999. Recent years are less likely "
                            "to be in older models' training data.",
                source=f"https://huggingface.co/datasets/{repo}", license="CC BY-NC-SA 4.0 (MathArena)",
                citation="MathArena (Balunović et al., 2025), problems by the MAA", tags=["llm", "math"],
                chance=0.0, notes=["30 problems give wide intervals (about ±17 points): use --epochs 4 and read "
                                   "the comparison, not the raw scores. Reasoning models need a large max_tokens."])


# --------------------------------------------------------------------- MATH-500


@task("math500", tags=["llm", "math"], description="500 competition problems from MATH, LaTeX answers",
      needs="duelbench[hf] (+ duelbench[math])")
def math500() -> Task:
    def load():
        for r in hf_dataset("HuggingFaceH4/MATH-500", None, "test"):
            yield Sample(id=r["unique_id"], input=r["problem"], target=r["answer"],
                         metadata={"subject": r["subject"], "level": r["level"]})

    return Task(name="math500", dataset=load, kind="generate",
                prompt="Solve the following math problem. Put your final answer within \\boxed{}.\n\n{{ input }}",
                scorer=Math(), generate={"max_tokens": 8192, "temperature": 0.0}, stratify="subject",
                oracle=lambda s: f"\\boxed{{{s.target}}}",
                description="The 500-problem subset of the MATH test set used by 'Let's Verify Step by Step'.",
                source="https://huggingface.co/datasets/HuggingFaceH4/MATH-500", license="MIT",
                citation="Hendrycks et al., MATH (2021); Lightman et al., Let's Verify Step by Step (2023)",
                tags=["llm", "math"], chance=0.0,
                notes=["Answer equivalence uses math-verify when installed (pip install 'duelbench[math]')."])


# --------------------------------------------------------------------- SimpleQA


SIMPLEQA_PROMPT = "{{ input }}\n\nAnswer the question as precisely as you can. If you are not sure, you may say so."


@task("simpleqa", tags=["llm", "factuality", "judge"], variants=["verified", "original"],
      description="Short factual questions; abstaining is better than a wrong answer (needs --judge)")
def simpleqa(variant: str = "verified") -> Task:
    def load():
        if variant == "verified":
            path = fetch("https://huggingface.co/datasets/google/simpleqa-verified/resolve/main/simpleqa_verified.csv",
                         "simpleqa_verified.csv")
            for r in read_rows(path):
                yield Sample(id=str(r["original_index"]), input=r["problem"], target=r["answer"],
                             metadata={"topic": r.get("topic"), "answer_type": r.get("answer_type")})
        else:
            path = fetch("https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv")
            for i, r in enumerate(read_rows(path)):
                meta = ast.literal_eval(r["metadata"]) if r.get("metadata") else {}
                yield Sample(id=str(i), input=r["problem"], target=r["answer"],
                             metadata={"topic": meta.get("topic"), "answer_type": meta.get("answer_type")})

    src = ("https://huggingface.co/datasets/google/simpleqa-verified" if variant == "verified"
           else "https://github.com/openai/simple-evals")
    return Task(name=f"simpleqa:{variant}", dataset=load, kind="generate", prompt=SIMPLEQA_PROMPT, scorer=Judge(),
                generate={"max_tokens": 2048, "temperature": 0.0}, stratify="topic",
                description="Short fact-seeking questions with a single indisputable answer. The judge grades "
                            "CORRECT / INCORRECT / NOT_ATTEMPTED; the secondary metrics show how often each model "
                            "abstains instead of guessing.",
                source=src, license="MIT",
                citation="Wei et al., SimpleQA, arXiv:2411.04368 (2024); Haas et al., SimpleQA Verified, "
                         "arXiv:2509.07968 (2025)",
                tags=["llm", "factuality"], chance=0.0, oracle=lambda s: str(s.target))


# --------------------------------------------------------------------- Humanity's Last Exam

HLE_SYSTEM_EXACT = ("Your response should be in the following format:\nExplanation: {your explanation for your final "
                    "answer}\nExact Answer: {your succinct, final answer}\nConfidence: {your confidence score between "
                    "0% and 100% for your answer}")
HLE_SYSTEM_MC = ("Your response should be in the following format:\nExplanation: {your explanation for your answer "
                 "choice}\nAnswer: {your chosen answer}\nConfidence: {your confidence score between 0% and 100% for "
                 "your answer}")
HLE_JUDGE = """Judge whether the following [response] to [question] is correct or not based on the precise and
unambiguous [correct_answer] below.

[question]: {{ question }}

[response]: {{ answer }}

[correct_answer]: {{ target }}

Extract the final exact answer from the response, then decide whether it matches the correct answer, allowing only
small margins of error for numerical problems. Any inconsistency, ambiguity or non-equivalence counts as incorrect.
End with one line: GRADE: CORRECT or GRADE: INCORRECT."""


@task("hle", tags=["llm", "frontier", "judge"], variants=["text", "all"],
      description="Humanity's Last Exam: 2,500 expert questions at the frontier (needs --judge)",
      needs="duelbench[hf] + HF token (gated) + --judge")
def hle(variant: str = "text") -> Task:
    def load():
        for r in hf_dataset("cais/hle", None, "test"):
            img = r.get("image") or ""
            if variant == "text" and img:
                continue
            meta = {"category": r.get("category"), "answer_type": r.get("answer_type"),
                    "system": HLE_SYSTEM_MC if r.get("answer_type") == "multipleChoice" else HLE_SYSTEM_EXACT}
            if img:
                meta["images"] = [Image(url=img)]
            yield Sample(id=r["id"], input=r["question"], target=r["answer"], metadata=meta)

    def prompt(s: Sample):
        from ..tasks.base import sample_images
        from ..types import Message

        imgs = sample_images(s)
        return [Message("system", s.metadata["system"]), Message("user", [*imgs, s.input] if imgs else s.input)]

    return Task(name=f"hle:{variant}", dataset=load, kind="generate", prompt=prompt,
                scorer=Judge(template=HLE_JUDGE, grades={"CORRECT": 1.0, "INCORRECT": 0.0}),
                generate={"max_tokens": 16384, "temperature": 0.0}, stratify="category", redact=True,
                description="Expert-written questions across maths, sciences and humanities, designed to be the "
                            "last closed-ended academic benchmark; frontier models score far from 100%.",
                source="https://huggingface.co/datasets/cais/hle", license="MIT",
                citation="Phan et al., Humanity's Last Exam, arXiv:2501.14249 (2025)", tags=["llm", "frontier"],
                chance=0.0, oracle=lambda s: f"Exact Answer: {s.target}",
                notes=["The dataset carries a canary string and asks not to be published: reports show ids only.",
                       "Graded by the --judge model with the HLE judging instructions."])
