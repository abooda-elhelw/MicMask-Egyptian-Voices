# MicMask — Egyptian / Arabic / English voices (ONNX)

A ready-to-use model repository for [MicMask](https://github.com/Taocrypt/MicMask) (Android real-time RVC voice changer).
Add this URL in the app: **«المستودع النموذجي» → «إضافة مستودع»**

```
https://raw.githubusercontent.com/abooda-elhelw/MicMask-Egyptian-Voices/main/models.json
```

Everything the app needs is in this repo: the voices **and** the base models (HuBERT + RMVPE), so no other repository
or external host is required.

---

## 1. What is in here

| id | name | language / type | sr | source |
|---|---|---|---|---|
| `tarek-hassans` | طارق حسن | Egyptian, male, broadcast speech | 40k | tarekhassan/TarekhassanEG (CC-BY-NC-4.0) |
| `Da7ee7` | الدحيح | Egyptian, male, talk | 40k | MAKHLWF/RVC (HF Space) |
| `henedy` | محمد هنيدي | Egyptian, male, actor/comedy | 48k | MAKHLWF/RVC (HF Space) |
| `amrdiab` | عمرو دياب | Egyptian, male, singing | 40k | binant/AmrDiab |
| `hussain` | حسين عبدالله | Gulf (Saudi), male, speech | 40k | niobures/RVC-Models |
| `hafeez` | حفيظ الدراجي | Iraqi, male, singing | 40k | MAKHLWF/RVC (HF Space) |
| `balqis` | بلقيس | Yemeni/Gulf, female, singing | 40k | niobures/RVC-Models |
| `fayrouz` | فيروز | Lebanese, female, singing | 40k | seema4786/arabic-rvc-models |
| `nancy` | نانسي عجرم | Lebanese, female, singing | 40k | seema4786/arabic-rvc-models |
| `barry` | باري تيوب | Arabic YouTuber, male, speech | 48k | niobures/RVC-Models (zip) |
| `hnood` | هنودة | Arabic YouTuber, female, speech | 48k | niobures/RVC-Models (zip) |
| `tiki` | تيكي | Arabic YouTuber, male, speech | 48k | niobures/RVC-Models (zip) |
| `nar` | نار | Arabic YouTuber, male, speech | 40k | niobures/RVC-Models (zip) |
| `ntts` | NTTS | English (US), male, commentary | 40k (v1) | TheOriginalBox/NTTS-AI-Voice-RVC |
| `rivet` | Rivet | English, female, calm | **32k** (lightest) | MAKHLWF/RVC (HF Space) |

All voices ship the **power-save tier only** (`<id>_stream_b50_qdq.onnx`, 0.5 s blocks) — the lightest variant, chosen
because the target phone (Snapdragon 865) cannot hold realtime at 40k/0.3 s. Models are community-made; most carry no
explicit licence, so treat them as personal, non-commercial use.

Retrieval indexes (`.index`) are **not** in the manifest (the app rejects that filename). They are imported by hand:
download the raw RVC `.index`, rename it so the filename **contains the voice id** (e.g. `fayrouz.index`,
`nancy.index`, `ntts.index`), then app → تبويب AI → «نموذج الاستيراد». After that set «نسبة البحث (الفهرس)» to ~0.5–0.7.
`fayrouz.index` is already hosted here.

---

## 2. Conversion recipe (.pth → MicMask streaming ONNX)

This reproduces exactly what the app does on-device (`PthConvert` / `PthImport` in the MicMask source), but on a PC,
with no torch and no GPU. Only `numpy` + `onnxruntime` are needed.

### 2.1 Requirements on the input model

* RVC **v1 or v2**, `f0 = 1` (pitch-guided), sample rate **32k / 40k / 48k**, vocoder **HiFi-GAN / NSF-HiFi-GAN**
  (MRF HiFi-GAN and RefineGAN templates are not supported by the app).
* `torch.save` **zip format** (file starts with `PK`). Old pre-1.6 `.pth` cannot be read.
* Root dict contains `weight` (the state dict, keys without a `model.` prefix), `config`, `sr` (`40000` or `"40k"`),
  `version` (`v1`/`v2`, may be missing → infer from `enc_p.emb_phone.weight` shape: 256 → v1, 768 → v2), `f0`.

### 2.2 Reading the .pth without torch

The zip holds `archive/data.pkl` plus `archive/data/<key>` storages. Unpickle `data.pkl` with a custom `Unpickler`:

* `persistent_load(pid)` → `pid = ('storage', StorageClass, key, location, numel)` → keep `(class_name, key)`.
* `find_class` maps `torch._utils._rebuild_tensor_v2` → `Tensor(storage, offset, shape, stride)`
  and `_rebuild_parameter` → pass-through.
* Storage bytes: `zip.read(prefix + 'data/' + key)`; dtype from the storage class name
  (`FloatStorage` f32, `HalfStorage` f16, `DoubleStorage` f64, `BFloat16Storage` bf16).
* Honor `offset` and `stride` when the tensor is not contiguous.

### 2.3 Templates and plans

Take them from the app: `app/src/main/assets/pthkit.zip`. For a model of version `v` and rate `sr`:

```
v2_40k_L35_f32.onnx / v2_40k_L35_qdq.onnx / v2_40k_L35.plan     <- standard tier (0.35 s window)
v2_40k_L55_f32.onnx / v2_40k_L55_qdq.onnx / v2_40k_L55.plan     <- power-save tier (0.55 s)  -> *_stream_b50_qdq.onnx
cal.bin                                                          <- 8 calibration clips
```

A `.plan` is tab-separated, one op per line:

```
R <target_initializer> <source tensor in .pth> <op> <dims, comma separated>
W <initializer> <axis>          # per-channel int8 quantization axis
B <bias> <activation> <weight>  # int32 bias quantization
A <activation>                  # activation to calibrate (uint8 asymmetric)
F <initializer>                 # keep fp32 in the qdq model
```

Ops: `plain` (copy), `wn` (weight-norm fold: `g[c] / ||v[c]||` applied per output channel using
`<src>_g` and `<src>_v`), `T` (2-D transpose), `row0` (first row only). `emb_g.weight` may have fewer speaker rows
than the template's 109 — tile row 0 to fill.

### 2.4 Building the fp32 graph (no protobuf library needed)

The template ONNX **contains no weights**. Writing them is pure append: protobuf merges a repeated message field, so
appending a `ModelProto.graph { initializer { … } }` block to the file adds that initializer to the graph.

```
TensorProto header : field 1 (dims, repeated varint) | field 2 (data_type=1 FLOAT) | field 8 (name)
Initializer block  : field 7 (graph) { field 5 (initializer) { header, field 9 (raw_data) } }
```

Repeat once per `R` line, in plan order. Result = valid standalone ONNX (`phone`, `pitch`, `pitchf` → `audio`).

### 2.5 Quantizing to QDQ (what the app ships)

1. Build the fp32 graph **plus** appended `graph.output { name: <act> }` messages for every `A` line.
2. Run it on the 8 clips in `cal.bin` (`n` clips: `phone` f16 100×768, then f16 100×256, `pitch` i16 100,
   `pitchf` f32 100 — little endian, `n` as int32 first). Collect per-activation min/max over all clips.
3. Append to the `*_qdq.onnx` template:
   * activations: `uint8` asymmetric, `scale = (hi-lo)/255`, `zero_point = round(-lo/scale)`
     (`<act>_scale`, `<act>_zero_point`);
   * `F` list: fp32 as-is;
   * `W` list: int8 symmetric per channel, `scale[c] = 2*amax[c]/254`, `q = round(w/scale)` clipped to ±127
     (`<w>_quantized`, `<w>_scale`, `<w>_zero_point`);
   * `B` list: int32 `q = round(b / (act_scale * w_scale))` (`<b>_quantized`, `<b>_quantized_scale`,
     `<b>_quantized_zero_point`).

Sanity check with onnxruntime: the qdq output should be speech-like (RMS ≈ 0.01–0.1) and correlate with the fp32
output spectrally (raw waveform correlation is low by nature).

### 2.6 Output names

```
<voice>_stream_qdq.onnx       <- L35 (standard, 0.35 s)
<voice>_stream_b50_qdq.onnx   <- L55 (power save, 0.55 s)
```

The app only accepts file names matching `^(.+?)_stream(_b50)?_(qdq|fp32|d8|compat)\.onnx$`, and the voice id is
group 1 — so the `.pth` display name must be the voice id you want (`amrdiab.pth` → id `amrdiab`).

---

## 3. Publishing: chunks + manifest

GitHub's web uploader caps a file at ~25 MiB, and an ONNX voice is ~38–43 MB, so every voice is split:

```bash
split -b 19500000 -d -a 1 amrdiab_stream_b50_qdq.onnx up/amrdiab-b50.part
# -> amrdiab-b50.part0, amrdiab-b50.part1
sha256sum amrdiab_stream_b50_qdq.onnx   # sha256 of the WHOLE file, not of the parts
```

Manifest entry (the app concatenates `parts` in order, then verifies `size` and `sha256` of the whole):

```json
{
  "id": "amrdiab",
  "name": "عمرو دياب",
  "author": "binant/AmrDiab (Hugging Face)",
  "desc": "…",
  "license": "unset — personal use",
  "sr": 40000,
  "gender": "male",
  "files": [{
    "name": "amrdiab_stream_b50_qdq.onnx",
    "url":  "https://raw.githubusercontent.com/…/amrdiab-b50.part0",
    "size": 38063463,
    "sha256": "2c70b689…",
    "parts": [
      "https://raw.githubusercontent.com/…/amrdiab-b50.part0",
      "https://raw.githubusercontent.com/…/amrdiab-b50.part1"
    ]
  }]
}
```

Rules that matter:

* `url` must be the **first part** (older app versions only read `url`; current ones use `parts`).
* `name` must satisfy the voice regex above — this is the only thing the app will accept.
* `size` / `sha256` describe the **joined** file.
* Top-level `base` entries use the same shape (this repo mirrors `hubert_dyn8.onnx` = `hub.part0..4` and
  `rmvpe_q8.onnx` = `rmv.part0..3`, sha256/size identical to the official ModelScope files).
* A manifest **cannot** carry an `.index`: `<voice>_stream_index.bin` is not in the accepted name list and the whole
  manifest is rejected («اسم الملف الموجود في القائمة غير قانوني»). Indexes are manual imports.

Full manifest: [`models.json`](models.json).

### Upload gotchas (learned the hard way)

* Uploading two files back-to-back makes the second replace the first **while it is still uploading** — wait until
  the upload row clears (~40 s for 19.5 MB) before the next file, or upload one file per commit.
* GitHub silently renames a duplicate to `name (2).part2`. That name is unusable in a URL (spaces break the app's URL
  parser), so open a **fresh browser tab** for the upload page to reset the uploader state.

---

## 4. Verification used before publishing

```python
import json, urllib.request, hashlib
man = json.load(urllib.request.urlopen(MANIFEST_URL))
for m in man["models"]:
    f = m["files"][0]
    data = b"".join(urllib.request.urlopen(u).read() for u in f["parts"])
    assert len(data) == f["size"] and hashlib.sha256(data).hexdigest() == f["sha256"], m["id"]
```

Then confirm the joined file still loads as ONNX:

```python
import onnxruntime as ort
s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
assert [i.name for i in s.get_inputs()] == ["phone", "pitch", "pitchf"]
assert [o.name for o in s.get_outputs()] == ["audio"]
```

---

## 5. Source models

| voice | source URL |
|---|---|
| tarek-hassans | https://huggingface.co/tarekhassan/TarekhassanEG (index: `tarek-hassan.index` in tarekhassan/Egyptian_voice) |
| Da7ee7 | https://huggingface.co/spaces/MAKHLWF/RVC (weights/Da7ee7.pth) |
| henedy / hafeez / rivet | https://huggingface.co/spaces/MAKHLWF/RVC (weights/*.pth) |
| amrdiab | https://huggingface.co/binant/AmrDiab |
| hussain / balqis / barry / hnood / tiki / nar | https://huggingface.co/niobures/RVC-Models (`Arabs/…`) |
| fayrouz / nancy | https://huggingface.co/seema4786/arabic-rvc-models |
| ntts | https://huggingface.co/TheOriginalBox/NTTS-AI-Voice-RVC |

Base models (unchanged, official): https://www.modelscope.ai/models/Taocrypt/MicMask

## 6. Not available (searched, nothing found)

Mortada Mansour, Mohamed Ramadan, Adel Emam, Omar Elmasry — no public RVC checkpoints on Hugging Face or in the Arabic
RVC collections as of December 2026. Cloning those needs training: RVC wants ≥10–15 min of clean speech; a 74 s clip is only
enough for zero-shot conversion (Seed-VC), which produces audio files, not a MicMask model.
