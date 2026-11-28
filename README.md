# Hassaniya-TTS | تحويل النص الحسّاني إلى كلام

مشروع لتوليد كلام باللهجة الحسّانية الموريتانية من نصّ مكتوب بالحرف العربي، أُنجز ضمن تحدّي NAIB لعيد الاستقلال. يعيد العرض النهائي قراءة خطاب الاستقلال كاملًا في **48.78 ثانية**. روجع النصّ كلمةً بكلمة لضبط النطق، بما في ذلك الشدّة في «وَسَرْغَلاويَّ». [النصّ النهائي](data/competition/reviewed-final-y.txt)

## النموذج والتدريب

استخدمنا نموذج OmniVoice ودرّبنا له أوزان تكييف بتقنية LoRA على بطاقة Tesla T4 في Google Colab. تضمّ بيانات التدريب 719 مقطعًا حسّانيًا، أي نحو 3 ساعات و17 دقيقة. خصّصنا متحدثًا مستقلًا للتطوير وآخر للاختبار، وأبقينا تسجيل الخطاب التاريخي خارج التدريب. استُخدمت أوزان الخطوة 400 لإنتاج العرض النهائي. [النموذج الأساسي](https://huggingface.co/k2-fsa/OmniVoice) · [بيانات MauriAI](https://huggingface.co/datasets/MauriAI-lab/hassaniya-read-speech-v1)

## توليد الخطاب

يتطلّب التشغيل Python 3.12 أو أحدث ونسختين متوافقتين من PyTorch وtorchaudio. تستخدم الأوامر التالية بطاقة تدعم CUDA. ضع ملفات المحوّل المدرّب، ومنها `adapter_model.safetensors` و`adapter_config.json`، في المجلد `release/Hassaniya-TTS/`. يحتاج التشغيل الأول إلى تنزيل النموذج الأساسي.

```sh
python -m pip install -r requirements.txt
python -m hassaniya.infer data/competition/reviewed-final-y.txt artifacts/speech.wav \
  --device cuda:0 --adapter release/Hassaniya-TTS --consistent-voice --minimum-seconds 30
python -m hassaniya.pace artifacts/speech_chunks artifacts/speech-final.wav \
  --tempo 0.87 --pause 0.36
```

ستجد التسجيل في `artifacts/speech-final.wav` بصيغة WAV أحادية القناة وتردّد 24 كيلوهرتز. يضبط الأمر الأخير سرعة الإلقاء عند 87٪ من السرعة الأصلية ويضع وقفة مدّتها 0.36 ثانية بين العبارات. لتوليد نصّ آخر، استبدل مسار النصّ واحذف خيار الحدّ الأدنى للمدّة إذا كان النصّ قصيرًا.

## إعادة التدريب والتقييم

يتضمّن [دفتر Colab](notebooks/train_colab.ipynb) خطوات تجهيز البيانات، وتوليد عيّنة مرجعية، وتدريب المحوّل، وتصدير الأوزان. شغّله باستخدام وحدة معالجة رسومية. يتضمّن [تقرير التقييم](reports/results.md) نتائج المقارنة على ستّ جمل من متحدث محجوز للاختبار. تقيس نسب أخطاء الكلمات والحروف مدى تطابق التفريغ الآلي مع النصّ، أمّا دقّة النطق الحسّاني وطبيعية الإلقاء فيُحكم عليهما بالاستماع.

## الترخيص

الشيفرة منشورة بترخيص Apache-2.0. تخضع أوزان OmniVoice وبيانات MauriAI لشروط استخدام غير تجاري. يوضّح وصف المحوّل مصدر الأوزان والبيانات والقيود على إعادة استخدامها. [ترخيص الشيفرة](LICENSE) · [بطاقة النموذج](release/omnivoice-model-card.md)
