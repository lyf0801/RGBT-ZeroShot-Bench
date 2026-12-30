"""Evaluate Keye-VL-1.5 on RGB or thermal images."""
from keye15_runtime import KeyeRuntime
from rec_evaluation import main


if __name__ == '__main__':
    main('keye15', KeyeRuntime)
