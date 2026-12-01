"""A Python class as a contestant (py:). duelbench instantiates it once and calls the
method matching the task: generate(request), classify(request), embed(request), predict(request).

    duel run -t examples/tasks/capitals -m "py:examples/models/keyword_classifier.py:Echo"
"""

CAPITALS = {"France": "Paris", "Australia": "Sydney", "Canada": "Toronto", "Turkey": "Istanbul"}  # deliberately naive


class Echo:
    def generate(self, request):
        question = request.messages[-1].text()
        for country, city in CAPITALS.items():
            if country in question:
                return city
        return "I don't know"

    def classify(self, request):
        text = str(request.input).lower()
        scores = [sum(word in text for word in label.lower().split()) for label in request.labels]
        return sorted(range(len(request.labels)), key=lambda i: -scores[i])
