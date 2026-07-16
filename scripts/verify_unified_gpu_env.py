from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path


def _run_python_json(code: str) -> dict:
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    stdout = (result.stdout or "").strip().splitlines()
    if not stdout:
        raise RuntimeError("verification subprocess returned no stdout")
    return json.loads(stdout[-1])


def main() -> None:
    from fastapi import FastAPI
    from funasr import AutoModel
    from langgraph.graph import StateGraph
    from pydantic import BaseModel

    torch_result = _run_python_json(
        "import json, torch; print(json.dumps({"
        "'torch_version': torch.__version__, "
        "'torch_cuda_available': bool(torch.cuda.is_available()), "
        "'torch_cuda_device_count': int(torch.cuda.device_count()), "
        "'torch_cuda_device_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''"
        "}, ensure_ascii=False))"
    )
    paddle_result = _run_python_json(
        "import json, paddle; print(json.dumps({"
        "'paddle_version': paddle.__version__, "
        "'paddle_cuda_available': bool(paddle.is_compiled_with_cuda()), "
        "'paddle_device': paddle.device.get_device()"
        "}, ensure_ascii=False))"
    )
    paddleocr_result = _run_python_json(
        "import json; from paddleocr import PaddleOCR; print(json.dumps({"
        "'paddleocr_import_ok': PaddleOCR.__name__ == 'PaddleOCR'"
        "}, ensure_ascii=False))"
    )

    result = {
        "python_executable": __import__("sys").executable,
        **torch_result,
        **paddle_result,
        "funasr_import_ok": AutoModel.__name__ == "AutoModel",
        **paddleocr_result,
        "fastapi_import_ok": FastAPI.__name__ == "FastAPI",
        "pydantic_import_ok": BaseModel.__name__ == "BaseModel",
        "langgraph_import_ok": StateGraph.__name__ == "StateGraph",
        "ffmpeg_path": shutil.which("ffmpeg") or "",
        "ffprobe_path": shutil.which("ffprobe") or "",
        "project_root": str(Path(__file__).resolve().parents[1]),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
