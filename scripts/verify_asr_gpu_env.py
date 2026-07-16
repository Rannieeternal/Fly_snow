from __future__ import annotations

import json


def main() -> None:
    import torch
    from funasr import AutoModel

    result = {
        "torch_version": torch.__version__,
        "cuda_compiled": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "funasr_import_ok": True,
        "automodel_class": AutoModel.__name__,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
