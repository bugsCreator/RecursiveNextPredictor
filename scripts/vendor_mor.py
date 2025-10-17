import pathlib
import sys

try:
    import requests
except ImportError:
    raise SystemExit("Please install requests: pip install requests")

ROOT = pathlib.Path(__file__).resolve().parents[1]
FILES = {
    "model/mor_model/modeling_llama.py": "https://raw.githubusercontent.com/raymin0223/mixture_of_recursions/main/model/mor_model/modeling_llama.py",
    "model/mor_model/expert_choice_router.py": "https://raw.githubusercontent.com/raymin0223/mixture_of_recursions/main/model/mor_model/expert_choice_router.py",
    "model/mor_model/token_choice_router.py": "https://raw.githubusercontent.com/raymin0223/mixture_of_recursions/main/model/mor_model/token_choice_router.py",
    "model/mor_model/util.py": "https://raw.githubusercontent.com/raymin0223/mixture_of_recursions/main/model/mor_model/util.py",
    "model/base_model/modeling_llama.py": "https://raw.githubusercontent.com/raymin0223/mixture_of_recursions/main/model/base_model/modeling_llama.py",
    "model/kv_caches/cache_utils.py": "https://raw.githubusercontent.com/raymin0223/mixture_of_recursions/main/model/kv_caches/cache_utils.py",
    "util/misc.py": "https://raw.githubusercontent.com/raymin0223/mixture_of_recursions/main/util/misc.py",
}

for relative, url in FILES.items():
    dest = ROOT / relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest}")
    response = requests.get(url, timeout=60)
    if response.status_code != 200:
        raise SystemExit(f"Failed to download {url}: {response.status_code}")
    dest.write_text(response.text, encoding="utf-8")

# ensure packages are importable
for pkg_path in [ROOT / "model", ROOT / "model/mor_model", ROOT / "model/base_model", ROOT / "model/kv_caches", ROOT / "util"]:
    init_file = pkg_path / "__init__.py"
    if not init_file.exists():
        init_file.write_text("", encoding="utf-8")

print("Done")
