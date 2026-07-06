# Environment Setup

This project is configured on this host with a local uv virtual environment:

```powershell
uv python install 3.11
uv venv --python 3.11 .venv
uv pip install --reinstall --no-deps torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install -r requirements.txt
```

Use this interpreter in your IDE:

```text
F:\DiffSim-main - pro\.venv\Scripts\python.exe
```

Quick checks:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
.\.venv\Scripts\python.exe -c "from transformers import Qwen2_5_VLForConditionalGeneration; from qwen_vl_utils import process_vision_info; print('vlm ok')"
```

Run VLM ranking:

```powershell
.\.venv\Scripts\python.exe run_vlm_ranking.py `
  --image_path data/test_images/img_001.jpg `
  --world_cards_dir data/worlds `
  --output_path outputs/vlm_results.json
```

The first VLM run will download `Qwen/Qwen2.5-VL-7B-Instruct`. By default,
`run_vlm_ranking.py` stores Hugging Face cache files under:

```text
cache\huggingface
```

## Local Qwen3-VL OpenAI-Compatible VLM

This host is configured to run Qwen3-VL locally through a lightweight
OpenAI-compatible FastAPI server. The server environment and model cache live on
the E drive:

```text
E:\qwen3vl_server\.venv
E:\hf-cache
```

Start the local server:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_local_qwen3vl_server.ps1
```

Stop the local server:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\stop_local_qwen3vl_server.ps1
```

Set project-side API variables:

```powershell
$env:OPENAI_API_KEY="EMPTY"
$env:VLM_BASE_URL="http://127.0.0.1:8000/v1"
$env:VLM_MODEL="Qwen/Qwen3-VL-8B-Instruct"
```

Check whether the endpoint is reachable:

```powershell
Invoke-WebRequest -Uri http://127.0.0.1:8000/v1/models -UseBasicParsing
```

The first real image request downloads model weights into `E:\hf-cache` and
loads about 21GB of GPU memory on the RTX 4090. Later requests reuse the loaded
model.

Minimal API test:

```powershell
.\.venv\Scripts\python.exe scripts\test_vlm_api.py `
  --image_path data\queries\t1\image-01.jpg `
  --world_card data\manifests\world_cards.json `
  --prompt_protocol strict_structured_prompt_v3
```

Rank one candidate image against world cards:

```powershell
.\.venv\Scripts\python.exe scripts\rank_vlm_worlds.py `
  --image_path data\queries\t1\image-01.jpg `
  --world_cards_dir data\manifests `
  --output_json outputs\vlm_rank_t1.json `
  --output_csv outputs\vlm_rank_t1.csv `
  --provider openai_compatible `
  --cache_json outputs\vlm_cache.json `
  --prompt_protocol strict_structured_prompt_v3
```
