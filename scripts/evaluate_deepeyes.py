"""Evaluate DeepEyes on RGB or thermal images."""
from rec_evaluation import main, ROOT


def create_runtime(checkpoint, device):
    import torch
    from deepeyes_runtime import Runtime

    native = Runtime(checkpoint, device, ROOT)

    class SeededRuntime:
        loading = native.loading

        def __call__(self, path, expression, seed):
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            return native(path, expression)

    return SeededRuntime()


if __name__ == '__main__':
    main('deepeyes', create_runtime)
