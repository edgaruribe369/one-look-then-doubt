"""The six models and where their files lie: MODELS_DIR (one folder per model, named OWNER--MODEL), or the usual cache of the Hugging Face tools."""
import glob, os, re
REPO = {"qwen3-4b": "Qwen/Qwen3-4B", "smollm3-3b": "HuggingFaceTB/SmolLM3-3B", "granite-4.2-3b": "ibm-granite/granite-4.2-3b", "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B-Instruct", "qwen3-0.6b": "Qwen/Qwen3-0.6B", "smollm2-135m": "HuggingFaceTB/SmolLM2-135M-Instruct"}


def folder(name):
    r = REPO[name].replace("/", "--")
    for p in [os.path.join(os.environ.get("MODELS_DIR", "models"), r), *sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--" + r + "/snapshots/*")))]:
        if glob.glob(p + "/*.safetensors"): return p
    raise SystemExit("files of " + REPO[name] + " not found")


def clean(text):
    """One chat format writes today's date into the prompt. A fixed date keeps the prompts the same on every day."""
    return re.sub(r"Today Date: \d+ \w+ \d+", "Today Date: 22 December 2026", text)
