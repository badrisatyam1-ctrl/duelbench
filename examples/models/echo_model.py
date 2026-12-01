"""Any program can be a contestant (cmd:). It reads one request as JSON on stdin and
prints one JSON answer on stdout. This one answers with the last word of the question.

    duel run -t examples/tasks/capitals -m "cmd:python examples/models/echo_model.py"
"""

import json
import sys

request = json.load(sys.stdin)
kind, req = request["kind"], request["request"]
if kind == "generate":
    content = req["messages"][-1]["content"]
    text = content if isinstance(content, str) else " ".join(p for p in content if isinstance(p, str))
    print(json.dumps({"text": text.rstrip("?. ").split()[-1]}))
elif kind == "classify":
    print(json.dumps({"label": req["labels"][0]}))
else:
    print(json.dumps({"output": None}))
