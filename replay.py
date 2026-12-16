"""Check a fresh validation slice and replay the released adapter without overwriting results."""
from pathlib import Path
from huggingface_hub import snapshot_download
import experiment
from prepare import read

hub=snapshot_download('strell67/qwen-hindi-ner-json',
    revision='d59faa643dfe69e34de4655db40a12a04d32ec8d',
    allow_patterns=['adapter_config.json','adapter_model.safetensors'])
experiment.read=lambda _: read('fresh.jsonl')
experiment.predict('fresh_model',hub)
experiment.read=read
experiment.predict('replay',hub)
