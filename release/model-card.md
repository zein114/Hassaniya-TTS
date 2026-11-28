---
language:
- mey
license: cc-by-nc-4.0
pipeline_tag: text-to-speech
library_name: transformers
base_model: facebook/mms-tts-ara
datasets:
- MauriAI-lab/hassaniya-read-speech-v1
tags:
- hassaniya
- arabic
- vits
---

# Hassaniya MMS with a learned گ embedding

A lightweight Mauritanian Hassaniya adaptation of Meta’s single-speaker Arabic VITS model. This checkpoint accepts Arabic-script text including گ and generates mono 16 kHz speech. The sound of the archival speaker was excluded from training.

The modification adds one 192-dimensional embedding to the MMS vocabulary. It was initialized from ك and optimized on audio–text pairs containing گ. The checkpoint uses the original acoustic decoder, duration predictor, and other Arabic text embeddings. These constrain its vowels, rhythm, and dialect coverage. The tokenizer retains the base model’s handling of vowel marks.

The source model is [Meta MMS Arabic](https://huggingface.co/facebook/mms-tts-ara) at revision `afba26a4b470f9ae64aeeea91b99f080dee410de`. Training recordings are from Mohamed Lamine Bewa, MauriAI, *Hassaniya Read Speech v1* (2026), revision `4f2b76a43db5b71a047cf22512f0d234af02c83a`. The training pipeline filters clip lengths and withholds separate speakers for development and testing. Both upstream resources carry CC BY-NC 4.0 terms. [Dataset](https://huggingface.co/datasets/MauriAI-lab/hassaniya-read-speech-v1) · [License](https://creativecommons.org/licenses/by-nc/4.0/)

The accompanying `adaptation.json` identifies training and development utterances, objective values and checkpoint selection. Native-listener validation is needed to judge dialect accuracy, intelligibility, and naturalness.

```python
import soundfile as sf
import torch
from transformers import VitsModel, VitsTokenizer

path = "runs/mms-hassaniya-gaf"
tokenizer = VitsTokenizer.from_pretrained(path)
model = VitsModel.from_pretrained(path).eval()
inputs = tokenizer("لهو استقلالن وخروج فطتن هاذي لينگالها لوگيَه", return_tensors="pt")
with torch.inference_mode():
    waveform = model(**inputs).waveform[0].cpu().numpy()
sf.write("utterance.wav", waveform, model.config.sampling_rate)
```
