""" abstract base class for evaluation metrics """




# Reference:
#           * https://github.com/vlbthambawita/ECGEN-Eval/tree/main

class BaseMetric:
    def __init__(self, name: str, **kwargs):
        self.name = name
        self.kwargs = kwargs

    def compute(self, *args, **kwargs):
        raise NotImplementedError("Subclasses must implement the compute method.")

    def _check_inputs(self, *args, **kwargs):
        # Optional method to check inputs before computation
        pass
    

