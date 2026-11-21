# Driver monitoring: cloud handoff

Updated 2026-09-30. Repository: https://github.com/toafn11/driver-monitoring-system

## Current state
- RLDD: 122 binary-labelled videos, 60 people. Extraction completed at 10 FPS.
- processed20_v4: train 43374 windows /36 people, validation 15005 /12, test 15226 /12. Each window 40x20. No subject overlap.
- Kaggle dataset: toznf11/rldd-processed20-v4 (requires account access if private). Do not assume credentials are available.
- All 12 validation experiments completed. Mean macro-F1: baseline12 .69619, baseline20 .66773, regularized12 .75081, regularized20 .72238.
- Selected frozen checkpoint: models/selected20/best.pt (GRU12, hidden32, dropout.4, seed43, epoch8). Validation macro-F1 .76687; drowsy recall .75983. Normalizer is stored inside checkpoint.
- UPDATE 2026-10-02: Test evaluated with locked threshold0.45; macro-F1 .61956, recall .70995, false-positive rate .46737. See BAO_CAO_KHOA_MODEL_20261002.md. Earlier plan below is superseded. Next task: create a separate evaluation notebook using this exact checkpoint, existing processed20_v4 and training.train20.evaluate; no retraining or threshold selection on test.
- Subjects40/47 are hard validation cases despite 100% detected faces. Do not silently remove them. Subject47 drowsy recall for selected model ~27.5%.
- Legacy demo is NOT integrated with this new geometric20-v2 model. GRU12 takes full (B,40,20) schema and internally selects 12 inputs, retaining face mask handling.

## Working rules
User wants Vietnamese instructions and manual Kaggle actions. Do not control browser. Preserve local files. Do not claim production reliability from validation. Do not upload raw video or secrets to Git. Cloud workspace does not have Windows D: paths or previous chat history.

## Setup and validation
Python 3.11/3.12: python -m pip install -r requirements-kaggle20.txt
Run: python -m unittest discover -s tests
GPU training stays on Kaggle; cloud code work can use CPU. Webcam testing requires laptop.

## Artifacts
- kaggle_04_validation20.ipynb embeds its experiment runner and bootstraps shared code at 04aa1f5.
- training/validation_experiment20.py is the same runner.
- reports/validation20 holds aggregate results; models/selected20 holds selected checkpoint and validation report.
- Original cache/output ZIPs and virtual environments remain local; processed training data remains on Kaggle.
