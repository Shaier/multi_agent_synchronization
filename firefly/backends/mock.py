"""A free stand-in model for tests and dry runs: answers a random round time."""
import json
import random


class MockBackend:
    name = "mock"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def __call__(self, system, user):
        t = self.rng.choice(["09:00", "12:30", "15:00", "18:00", "19:30"])
        return {"text": json.dumps({"next_check": t}), "model_used": ["mock"], "cost_usd": 0.0}
