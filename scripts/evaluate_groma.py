"""Evaluate Groma on RGB or thermal images."""
from cogvlm_groma_evaluation import main
from cogvlm_groma_runtime import Groma


if __name__ == '__main__':
    main('groma', Groma)
