---
language:
- mey
base_model: k2-fsa/OmniVoice
datasets:
- MauriAI-lab/hassaniya-read-speech-v1
library_name: peft
pipeline_tag: text-to-speech
license: other
license_name: upstream-cc-by-nc
license_link: https://huggingface.co/k2-fsa/OmniVoice#license
tags:
- hassaniya
- lora
---

# Mauritanian Hassaniya OmniVoice adapter

This adapter takes Arabic-script Hassaniya text and synthesizes 24 kHz mono speech when loaded with the OmniVoice base model. The competition speaker and the historical recording were held out. For the demonstration, later phrases use the first generated phrase as a reference for voice consistency.

The base revision is `3fc979d1cd72492cd679c5ac2611e0d7ac047ba1`. The upstream repository identifies the weights as CC BY-NC and the code as Apache-2.0. The training corpus is Mohamed Lamine Bewa, MauriAI, *Hassaniya Read Speech v1* (2026), revision `4f2b76a43db5b71a047cf22512f0d234af02c83a`, CC BY-NC 4.0. These upstream terms limit reuse to noncommercial purposes. [Base model](https://huggingface.co/k2-fsa/OmniVoice) · [Corpus and attribution](https://huggingface.co/datasets/MauriAI-lab/hassaniya-read-speech-v1)

Training used a Colab Tesla T4, BF16 mixed precision as recorded by the trainer, rank 8, alpha 16 and dropout 0.05 on the attention and feed-forward projections. There are 5,046,272 adapter parameters. The training manifest has 719 clips from three speakers, with 716 clips from a single speaker. Development and test use separate speakers. The small corpus and concentration of voices limit coverage of regional accents and spontaneous speech. See the project evaluation report for checkpoint comparisons and the limitations of Arabic ASR on Hassaniya.

Use the project inference script with the matching base model, adapter directory and reviewed text. It explicitly loads the base model before merging the adapter.

```sh
python -m hassaniya.infer data/competition/reviewed-v2.txt demo.wav \
  --device cuda:0 --adapter PATH_TO_ADAPTER --consistent-voice --minimum-seconds 30
```
