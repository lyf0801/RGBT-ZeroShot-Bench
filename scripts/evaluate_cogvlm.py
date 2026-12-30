"""Evaluate CogVLM on RGB or thermal images."""
from cogvlm_groma_evaluation import main
from cogvlm_groma_runtime import CogVLM


if __name__ == '__main__':
    main('cogvlm', CogVLM)
