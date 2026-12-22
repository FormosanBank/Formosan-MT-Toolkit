---
title: Formosan Translation
emoji: 🌿
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 5.50.0
python_version: "3.12"
app_file: app.py
pinned: true
license: cc-by-nc-4.0
short_description: Translate 15 Formosan languages to/from English and Chinese
models:
- FormosanBank/nllb200-formosan-en-spm8k
- FormosanBank/nllb200-en-formosan-spm8k
- FormosanBank/nllb200-formosan-zh-spm8k
- FormosanBank/nllb200-zh-formosan-spm8k
datasets:
- FormosanBank/formosan-mt
tags:
- translation
- nllb
- formosan-languages
- low-resource
---

# Formosan Translation

Translate between 15 Formosan languages and English or Traditional Chinese with FormosanBank's four NLLB-200 600M models, one per direction. Each model card lists its test scores by language.

The source for this Space lives in [Formosan-MT-Toolkit](https://github.com/FormosanBank/Formosan-MT-Toolkit) under `space/`. Outputs are drafts; check them with a fluent speaker before using them anywhere it matters.
