"""A task written in Python: generated items, a parameter, an oracle.

    duel check examples/tasks/unit_conversion.py
    duel run -t examples/tasks/unit_conversion.py -T n=30 -m ollama:qwen3:1.7b
"""

from duelbench import Sample, Task, task
from duelbench.scorers import Number


@task("unit_conversion", tags=["example", "math"], description="Unit conversions (km, hours, kg)")
def unit_conversion(n: int = 60) -> Task:
    def load():
        for i in range(n):
            value = 3 + i * 7
            kind = i % 3
            if kind == 0:
                yield Sample(id=f"km{i}", input=f"How many metres are {value} km?", target=str(value * 1000))
            elif kind == 1:
                yield Sample(id=f"h{i}", input=f"How many seconds are {value} hours?", target=str(value * 3600))
            else:
                yield Sample(id=f"kg{i}", input=f"How many grams are {value} kg?", target=str(value * 1000))

    return Task(name="unit_conversion", dataset=load, kind="generate",
                prompt="{{ input }} Answer with the number only.", scorer=Number(),
                generate={"max_tokens": 64, "temperature": 0}, oracle=lambda s: s.target)
