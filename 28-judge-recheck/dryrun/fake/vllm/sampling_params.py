class StructuredOutputsParams:
    def __init__(self, json):
        assert json["additionalProperties"] is False
        self.json = json
