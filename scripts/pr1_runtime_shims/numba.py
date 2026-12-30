"""Minimal vLLM import shim when optional Numba ngram speculation is unused."""
def jit(function=None, *args, **kwargs):
    if function is None:
        return lambda wrapped: wrapped
    return function
