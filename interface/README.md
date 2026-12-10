---
title: Sentence roles in RCT abstracts
emoji: 📄
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Course prototype that labels sentences of RCT abstracts
---

# Sentence roles in RCT abstracts (course prototype)

**Course prototype for research and educational purposes only. It is not a medical device and it is not for
clinical use.**

This Space runs the best model of an EXSU 500 team project (McGill University, Fall 2026): PubMedBERT
(`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`, MIT licence) fine-tuned on PubMed 20k RCT
(Dernoncourt & Lee, 2017), reading each sentence together with its position and its neighbouring sentences.
It labels each sentence of an English abstract of a randomised controlled trial as BACKGROUND, OBJECTIVE,
METHODS, RESULTS or CONCLUSIONS, and shows the confidence of each prediction and the words that most
supported it (gradient × input saliency).

- Code, data instructions, results and model card:
  https://github.com/gabrielcabanilla1/EXSU-500-Clinical-NLP-large-language-models-rct
- `model/` holds the fine-tuned weights saved by `03c_pubmedbert` (best epoch on the validation split).
- The example abstracts in the app are fictional.
