"""MyVLM inference entry point: ``inference/run_myvlm_inference.py`` run UNCHANGED, after ``_runtime.setup()`` (import
path and onnxruntime thread cap; see _runtime.py).

    python infer_myvlm.py --config_path <inference config .yaml>
"""
import runpy
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _runtime  # noqa: E402

_runtime.setup()
script = str(Path(_runtime.HERE) / 'inference' / 'run_myvlm_inference.py')
sys.argv = [script, *sys.argv[1:]]
runpy.run_path(script, run_name='__main__')
