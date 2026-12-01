"""duelbench: pit AI systems against each other on any task, with statistics that
say who really wins.

    from duelbench import Task, Sample, task, scorers

    @task(name="capitals")
    def capitals():
        return Task(name="capitals", dataset=[Sample(id="fr", input="Capital of France?", target="Paris")],
                    scorer=scorers.Includes())
"""

__version__ = "0.1.0"

from .registry import task  # noqa: E402
from .tasks.base import Task  # noqa: E402
from .types import (  # noqa: E402
    ClassifyRequest,
    ClassifyResult,
    EmbedRequest,
    EmbedResult,
    GenerateRequest,
    GenerateResult,
    Image,
    Message,
    Outcome,
    PredictRequest,
    PredictResult,
    Sample,
    Score,
    Tool,
    ToolCall,
    Usage,
)

__all__ = ["ClassifyRequest", "ClassifyResult", "EmbedRequest", "EmbedResult", "GenerateRequest", "GenerateResult",
           "Image", "Message", "Outcome", "PredictRequest", "PredictResult", "Sample", "Score", "Task", "Tool",
           "ToolCall", "Usage", "__version__", "task"]
