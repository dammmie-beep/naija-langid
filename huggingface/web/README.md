---
title: naija-langid
emoji: 🌍
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: cc-by-nc-4.0
short_description: Language ID for Pidgin, Hausa, Igbo, Yorùbá and English
---

# naija-langid demo

Sentence-level language identification for Nigerian Pidgin, Hausa, Igbo,
Yorùbá and English. The model runs entirely in the browser (`langid.js`), so
nothing you type is sent to a server.

`langid.js` reimplements the scikit-learn model from
[naija-langid](https://github.com/dammmie-beep/naija-langid), using weights
exported by `python -m src.model.export_web`. On all 96,651 evaluation
sentences it gives the same language as the Python model.

- Model: https://huggingface.co/damilola2104/naija-langid
- Licence: CC BY-NC 4.0 (non-commercial), inherited from the MasakhaNEWS training data.
