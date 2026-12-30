#!/usr/bin/env python3
"""Invoke local GLIP-L RGB evaluator with train added as inference-only split."""
import sys
from pathlib import Path

SOURCE=Path(__file__).resolve().parents[1]/'adapters/glip'
sys.path.insert(0,str(SOURCE))
import eval_glip_zeroshot as native

original_parser=native.parser
def parser():
    result=original_parser()
    for action in result._actions:
        if action.dest=='splits':
            action.choices=('train','val','test','testA','testB','testC')
    return result
native.parser=parser
native.main()
