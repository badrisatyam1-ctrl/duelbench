# Examples

| Path | What it shows |
|---|---|
| `duels/small-llms.yaml` | two small local models (Ollama) on maths, reasoning and code |
| `duels/cnn-vs-vlm.yaml` | a CNN, a zero-shot CLIP and a vision-language chat model on the same photos |
| `duels/api-vs-local.yaml` | a frontier API against a local model, with a judge for open answers |
| `tasks/capitals/` | a task in two files: `task.yaml` + `data.jsonl` |
| `tasks/unit_conversion.py` | a task in Python, with a parameter |
| `models/echo_model.py` | any program as a contestant (`cmd:`), JSON on stdin and stdout |
| `models/keyword_classifier.py` | a Python class as a contestant (`py:`), here a rule-based classifier |

```bash
duel check examples/tasks/capitals
duel run -t examples/tasks/capitals -m oracle -m "py:examples/models/keyword_classifier.py:Echo"
duel run examples/duels/small-llms.yaml --limit 50
```
