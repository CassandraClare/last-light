"""Run on a compute node by fetch.sbatch (never on the laptop). For each pilot model: use the copy already in the
Hugging Face cache (HF_HOME=~/gender-gate/hf, where Gemma-3-12B already is), or download it if DOWNLOAD=1.
Then checks that the installed transformers can read the model's config and chat template.
Writes runs/models_ok.json: {key: {"ok": bool, "commit": ..., "why": ...}}. Models that are not ok are skipped later.
"""
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download
from models import MODELS, PILOT_ORDER

KEYS = os.environ.get("FETCH_KEYS", ",".join(PILOT_ORDER)).split(",")

PATTERNS = ["*.json", "*.safetensors", "tokenizer*", "*.model", "*.jinja", "*.txt"]
download = os.environ.get("DOWNLOAD") == "1"
res, seen = {}, {}
for key in KEYS:
    repo = MODELS[key]["repo"]
    if repo in seen:
        res[key] = dict(res[seen[repo]])
        continue
    seen[repo] = key
    try:
        try:
            path = snapshot_download(repo, allow_patterns=PATTERNS, local_files_only=True)
            how = "cached"
        except Exception:
            if not download:
                raise RuntimeError("not in cache and download not approved (start.sh --download)")
            path = snapshot_download(repo, allow_patterns=PATTERNS)
            how = "downloaded"
        from transformers import AutoConfig, AutoTokenizer
        AutoConfig.from_pretrained(path)
        tok = AutoTokenizer.from_pretrained(path)
        tok.apply_chat_template([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
                                add_generation_prompt=True, tokenize=False, **MODELS[key]["tmpl"])
        res[key] = dict(ok=True, how=how, commit=Path(path).name, path=path)
    except Exception as ex:  # report and carry on with the other models
        res[key] = dict(ok=False, why=f"{type(ex).__name__}: {str(ex)[:300]}")
    print(key, res[key], flush=True)
import transformers
res["_transformers"] = transformers.__version__
Path("runs").mkdir(exist_ok=True)
out = Path(os.environ.get("FETCH_OUT", "runs/models_ok.json"))
out.write_text(json.dumps(res, indent=1))
print("models ok:", [k for k in KEYS if res[k]["ok"]])
