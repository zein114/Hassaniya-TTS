# Results

## Data validation

The official QuickTime video contains 70.23 seconds of audio. Its AAC soundtrack was decoded to 16 kHz, mono PCM WAV for transcription and evaluation.

The pinned MauriAI release was downloaded and all 900 FLAC file checksums and the transcript manifest checksum matched. The preparation run retained 865 clips. Its 35 rejections exceeded the configured 30-second utterance limit. Source file durations, channels, sample rates, signal levels, and checksums were checked. No exact normalized prompt duplicates crossed the splits.

| Split | Clips | Hours | Speakers |
| --- | ---: | ---: | ---: |
| Train | 719 | 3.29 | 3 |
| Dev | 57 | 0.31 | 1 |
| Test | 89 | 0.42 | 1 |

The archive is held out. Speaker 02 contributes 716 of 719 training clips. The validation checks did not establish how closely individual speakers followed their written prompts.

## Synthesis and evaluation

The first run used an automatic draft. A human-supplied full transcript replaced it for the competition renders below.

| Render | Chunks | Generated audio excluding join pauses | WAV duration |
| --- | ---: | ---: | ---: |
| MMS Arabic from the competition ASR draft | 14 | 62.90 s | 65.76 s |
| MMS Arabic on six withheld-speaker texts | 7 | 83.58 s | 84.90 s |

MMS was run at 16 kHz on CPU. Its tokenizer dropped the letter گ on the withheld texts. The archival input was the timestamped Whisper Tiny draft, which has likely substitutions and omissions. The draft WAV duration establishes how much audio was synthesized. It cannot establish how many seconds of the original were reproduced accurately.

Whisper Tiny produced 85.1% WER and 25.3% CER on the MMS withheld-text renders. On the six corresponding natural Hassaniya recordings, it produced 99.2% WER and 50.3% CER against the published prompts. Both comparisons use 121 reference words and the same spelling-preserving scorer. The score can reward resemblance to speech Whisper recognizes and therefore cannot establish dialect accuracy, intelligibility to fluent listeners, or naturalness. Listener scores are pending.


## Human-transcribed competition render

The supplied transcript contains 76 words. Its two trailing backslashes indicated line breaks. The synthesis input preserves the words in order across eight phrases. All four instances of گ are present in the adapted token sequence. The full local WAV is mono 16 kHz PCM-16, lasts 61.54 seconds, and contains 60.00 seconds of generated audio before inter-phrase pauses. Its sample peak is 0.662 full scale.

The CPU run trained one 192-value input embedding using 123 training clips containing گ (301 occurrences). The 17 development clips came from a separate speaker. The mean acoustic negative log-likelihood on development frames aligned to گ improved from −0.2893 at initialization to −0.3389 after three epochs. The objective omits the constant Gaussian normalization term. Perceptual pronunciation and naturalness require listener review.

| Render on the 76-word transcript | Whisper Tiny word edits | Character edits | WER | CER |
| --- | ---: | ---: | ---: | ---: |
| Original MMS | 69 / 76 | 83 / 375 | 90.8% | 22.1% |
| MMS with learned گ | 65 / 76 | 78 / 375 | 85.5% | 20.8% |

These figures compare automatic transcriptions with the reviewed text. Word boundaries and spelling variation make the recognizer particularly unreliable on this dialect.

On the six held-out sentences, the adapted CPU render lasted 86.07 seconds across seven chunks. Whisper Tiny produced 95 word edits over 121 reference words (78.5% WER) and 119 character edits over 521 reference characters (22.8% CER). No held-out recordings were used for adaptation.

## Listener feedback and revised text

The transcript contributor listened to the local MMS version, judged its quality poor, and corrected the opening. The revisions specify the initial لَهِ, both occurrences of بعد ذالك, the doubled ل in املّي, the three language names, and the phrasing through اخْبارْها. The full revised text contains 78 words under the evaluator’s tokenization. Its eight synthesis prompts have no exact normalized match in any prepared split. Later phrases retain the original transcript. The CPU tokenizer drops vowel marks. Its separate pronunciation entry spells the doubled ل as two letters. The revised CPU waveform is retained for comparison. The contributor requested that further work use OmniVoice on Colab.

On the earlier 76-word text, the stock Colab OmniVoice render lasted 43.21 seconds at 24 kHz. Whisper Small produced 65.8% WER and 15.7% CER, compared with 77.6% WER and 18.1% CER for adapted MMS on that same text. These figures refer to the version before the listener supplied the new opening. On the six natural held-out recordings, Whisper Small produced 94.2% WER and 39.0% CER, illustrating substantial uncertainty in its judgments on this dialect.

## Colab fine-tuning and final competition audio

Training on the Tesla T4 completed 400 optimizer steps. Development losses at steps 100, 200, 300 and 400 were 4.6664, 5.1261, 4.8256 and 4.8161. The competition candidate uses step 100, selected by development loss. The generated file includes all eight corrected phrases in order, spans 41.80 seconds (40.26 seconds before joins), and is mono 24 kHz PCM-16. Its SHA-256 is `f30cda36cc23047a72f33af823854426196dba65748bcc38d3c271bb07d5fd3d`. The archive recording was excluded from both voice conditioning and training.

| Text | Model | WAV seconds | Small WER | Small CER | Tiny WER | Tiny CER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Corrected speech | OmniVoice baseline | 42.03 | 78.2% | 18.8% | 82.1% | 24.7% |
| Corrected speech | 100-step LoRA | 41.80 | 71.8% | 17.2% | 82.1% | 22.8% |
| Corrected speech | 400-step LoRA | 42.05 | 80.8% | 17.7% | 87.2% | 26.1% |
| Six unseen sentences | OmniVoice baseline | 58.82 | 63.6% | 17.1% | 80.2% | 24.2% |
| Six unseen sentences | 400-step LoRA | 58.27 | 66.9% | 14.8% | 77.7% | 24.4% |

The competition comparison uses 78 reference words. The separate unseen comparison uses 121 words and the final training checkpoint. The earlier checkpoint was evaluated on the competition transcript and development audio. The user judged the local CPU speech poor. No native-listener score has been recorded for the corrected GPU renders.

The git-ready source uses Apache-2.0. Upstream weights and corpus carry noncommercial terms. Hugging Face upload directories are `runs/omnivoice-colab/adapter-100` and `runs/omnivoice-colab/adapter`, each with its model card, pinned base-model reference and safetensors weights.

## Final word-by-word review

The last listener corrections supersede the eight prompts used in the comparison above. The final 400-step render lasts 41.34 seconds and the 100-step comparison lasts 39.75 seconds. Both contain the full revised transcript in the same eight phrases. Their local ZIP checksums passed, and each synthesis log was compared with the final transcript. Listener verification of the newly generated pronunciations is pending. The ASR results above apply to the previous wording.
