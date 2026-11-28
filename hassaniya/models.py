"""Resolve the first-party OmniVoice snapshot used by training and inference."""

from pathlib import Path

BASE_MODEL = "k2-fsa/OmniVoice"
BASE_REVISION = "3fc979d1cd72492cd679c5ac2611e0d7ac047ba1"
MMS_MODEL = "facebook/mms-tts-ara"
MMS_REVISION = "afba26a4b470f9ae64aeeea91b99f080dee410de"


def omnivoice_checkpoint(model):
    if model != BASE_MODEL:
        return model
    local = Path("data/models/omnivoice")
    if (local / "model.safetensors").is_file() and (local / "audio_tokenizer/model.safetensors").is_file():
        return str(local.resolve())

    from huggingface_hub import snapshot_download

    return snapshot_download(BASE_MODEL, revision=BASE_REVISION)
