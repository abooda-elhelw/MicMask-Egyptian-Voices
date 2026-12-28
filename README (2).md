# MicMask — Egyptian voices (ONNX)

Model repository for the MicMask app: add this URL in «المستودع النموذجي»:

```
https://raw.githubusercontent.com/abooda-elhelw/MicMask-Egyptian-Voices/main/models.json
```

Voices: طارق حسن (tarek-hassans), الدحيح (Da7ee7) — RVC v2 / 40k converted to MicMask streaming ONNX,
power-save tier (`<voice>_stream_b50_qdq.onnx`, 0.5 s blocks) for smooth realtime on mid-range phones.

Each ONNX is split into two `parts` (GitHub web-upload limit); the app concatenates them and checks size + sha256.

`base` points at the official MicMask base models (HuBERT + RMVPE) on ModelScope.

Sources: tarekhassan/TarekhassanEG (CC-BY-NC-4.0) and MAKHLWF/RVC on Hugging Face. Personal, non-commercial use only.
