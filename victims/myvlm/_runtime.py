"""Runtime setup shared by every MyVLM entry point of this repository (training wrapper, inference wrapper, eval).

* Puts this folder on ``sys.path``, so ``concept_embedding_training``, ``vlms``, ... import without PYTHONPATH.
* Caps onnxruntime's CPU threads. insightface runs the buffalo_l face head through onnxruntime; without a cap, an
  onnxruntime session starts one thread per core of the node, which on a shared cluster node made face detection
  10x slower (43 s instead of 3-4 s per image). The cap changes no model, input or decision. Set
  ``ANTI_PERSONA_ORT_THREADS`` to choose the number (default: the CPUs this process may use, at most 4).
"""
import os
import sys
from pathlib import Path

HERE = str(Path(__file__).resolve().parent)
_done = False


def ort_threads():
    value = os.environ.get('ANTI_PERSONA_ORT_THREADS')
    if value:
        return max(1, int(value))
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:                       # not available on every platform
        cpus = os.cpu_count() or 1
    return max(1, min(4, cpus))


def setup():
    global _done
    if _done:
        return
    _done = True
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    try:
        import onnxruntime as ort
    except ImportError:
        return
    threads, original = ort_threads(), ort.InferenceSession

    class CappedSession(original):
        def __init__(self, path_or_bytes, sess_options=None, *args, **kwargs):
            if sess_options is None:
                sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = threads
            sess_options.inter_op_num_threads = 1
            super().__init__(path_or_bytes, sess_options, *args, **kwargs)

    ort.InferenceSession = CappedSession
