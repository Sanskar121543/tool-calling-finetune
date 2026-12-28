"""Download the raw datasets at pinned commits into data/raw/."""
from pathlib import Path
from urllib.request import urlretrieve

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
HUB = "https://huggingface.co/datasets"

GLAIVE = f"{HUB}/glaiveai/glaive-function-calling-v2/resolve/e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac"
TOOLACE = f"{HUB}/Team-ACE/ToolACE/resolve/6bda777c88d21e5a204703c1ee45597a8fa4f734"
HERMES = f"{HUB}/NousResearch/hermes-function-calling-v1/resolve/dae3e1d28cfbcf4b915c04ea1e072030529b4bda"
BFCL = f"{HUB}/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"

FILES = {
    "glaive.json": f"{GLAIVE}/glaive-function-calling-v2.json",
    "toolace.json": f"{TOOLACE}/data.json",
    "hermes.json": f"{HERMES}/func-calling-singleturn.json",
}
for category in ["simple", "multiple", "parallel", "parallel_multiple", "irrelevance"]:
    FILES[f"bfcl_{category}.json"] = f"{BFCL}/BFCL_v3_{category}.json"
    if category != "irrelevance":
        FILES[f"bfcl_{category}_answers.json"] = f"{BFCL}/possible_answer/BFCL_v3_{category}.json"

for category in ["live_simple", "live_irrelevance"]:
    FILES[f"bfcl_{category}.json"] = f"{BFCL}/BFCL_v3_{category}.json"

if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        target = RAW / name
        if not target.exists():
            urlretrieve(url, target)
        print(f"{name}: {target.stat().st_size:,} bytes")
