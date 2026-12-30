"""Evaluate GroundingGPT on RGB or thermal images."""
from groundinggpt_runtime import GroundingGPTRuntime
from rec_evaluation import main


if __name__ == '__main__':
    main('groundinggpt', GroundingGPTRuntime)
