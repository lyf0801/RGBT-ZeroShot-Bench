"""Native SGLang server with measurement-only get_server_info observations.

No model, processor, sampling, cache or CUDA-graph code is replaced. The native
profiling endpoints are used as-is; MACs are read from their operator shapes.
"""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))


def install_observer():
    import torch
    from sglang.srt.managers.scheduler import Scheduler
    if getattr(Scheduler, '_rgb_efficiency_observer', False):
        return
    original = Scheduler.get_internal_state

    def get_internal_state(self, recv_req):
        result = original(self, recv_req)
        # Copy the original return mapping; never mutate server arguments.
        result.internal_state = dict(result.internal_state)
        model = self.tp_worker.model_runner.model
        if not hasattr(self, '_rgb_efficiency_parameters'):
            unique = {id(p):p for p in model.parameters()}
            dtypes = {}
            for p in unique.values():
                key=str(p.dtype)
                dtypes[key]=dtypes.get(key,0)+p.numel()
            self._rgb_efficiency_parameters = dict(
                total_unique_parameters=sum(p.numel() for p in unique.values()),
                parameters_by_dtype=dtypes)
        control = Path(os.environ['EGM_RGB_EFFICIENCY_CONTROL'])
        request = json.loads(control.read_text()) if control.is_file() else {}
        clear_token = request.get('clear_visual_cache_token')
        cache_clear = None
        if clear_token is not None and clear_token != getattr(self, '_rgb_efficiency_visual_clear_token', None):
            # Clear the visual cache after timing, before profiling. Native
            # /flush_cache clears KV, but leaves this native visual LRU intact.
            from sglang.srt.managers import mm_utils
            cache = mm_utils.embedding_cache
            cache_clear = dict(entries_before=len(cache), bytes_before=cache.current_size)
            cache.clear()
            cache_clear.update(entries_after=len(cache), bytes_after=cache.current_size)
            self._rgb_efficiency_visual_clear_token = clear_token
            self._rgb_efficiency_visual_cache_clear = cache_clear
        token = request.get('reset_peak_token')
        if token is not None and token != getattr(self, '_rgb_efficiency_reset_token', None):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self._rgb_efficiency_reset_token = token
        result.internal_state['rgb_efficiency_observation'] = dict(
            worker_pid=os.getpid(), model_instance_id=id(model), model_class=type(model).__name__,
            parameters=self._rgb_efficiency_parameters,
            clear_visual_cache_token=getattr(self, '_rgb_efficiency_visual_clear_token', None),
            visual_cache_clear=getattr(self, '_rgb_efficiency_visual_cache_clear', None),
            reset_peak_token=getattr(self, '_rgb_efficiency_reset_token', None),
            allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved())
        return result

    Scheduler.get_internal_state = get_internal_state
    Scheduler._rgb_efficiency_observer = True


if os.environ.get('EGM_RGB_EFFICIENCY_SERVICE') == '1':
    install_observer()

if __name__ == '__main__':
    from sglang.srt.server_args import prepare_server_args
    from sglang.launch_server import run_server
    from sglang.srt.utils import kill_process_tree
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
