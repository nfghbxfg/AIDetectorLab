# AIDetectorLab

[中文](README.md) | **English**

![Android CI](https://github.com/nfghbxfg/AIDetectorLab/actions/workflows/android-ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Platform: Android arm64](https://img.shields.io/badge/platform-Android%20arm64-3ddc84.svg)

An AI-generated content detector that **runs official PyTorch `.pth` weights directly on Android devices**, with two independent modes: **OmniAID-Mirage** (images, 6-expert MoE) and **VINA** (images + video frames, DINOv3).

- **No model conversion**: no ONNX / TFLite / TorchScript export — the app parses the ZIP + pickle container on device and runs the forward pass itself;
- **No bundled weights**: the APK is 13 MB and contains only code and arm64 native libraries; models are downloaded on first use via links and verified with SHA-256;
- **Fully local inference**: images and videos are never uploaded; the only network access is for downloading models;
- **Reproducible numbers**: output differs from official PyTorch by at most 0.007, with desktop parity tools included.

## Documentation

| Document | Content |
| --- | --- |
| [OPEN_SOURCE_GUIDE.md](OPEN_SOURCE_GUIDE.md) | Complete open-source steps, from safety checks to first Release |
| [docs/FEASIBILITY.md](docs/FEASIBILITY.md) | Feasibility report: why no conversion, dependency choices, numerical validation |
| [docs/MODEL_LINKS.md](docs/MODEL_LINKS.md) | Model link list (HF mirror / GitHub main site) and SHA-256 |
| [docs/FALLBACK.md](docs/FALLBACK.md) | Fallback plan when direct execution fails |
| [CHANGELOG.md](CHANGELOG.md) | Version history |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Contribution guide (including parity requirements) |
| [SECURITY.md](SECURITY.md) | Vulnerability disclosure and security model |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | Upstream licenses of dependencies and models |

## 1. The two modes

| | OmniAID-Mirage | VINA |
| --- | --- | --- |
| Backbone | CLIP ViT-L/14 @336 (dual tower) | DINOv3 ViT-L/16 @256 |
| Classification head | 6-expert MoE, top-2 + fixed artifact expert | Linear binary head |
| Input | Two-stage PIL bilinear resize to 512 → 336, CLIP normalization | Short side 256 + center crop, ImageNet normalization |
| Weights | `checkpoint_omniaid_v1.pth` · 3,269,036,790 B | `VINA_DINOv3-L_140k+DDA.pth` · 1,212,678,500 B |
| Video | Not supported (image model) | Supported, per-frame + mean-logit fusion |
| License | MIT | Neither repo nor model card declares a license (see Section 10) |

The two modes are fully independent in UI, files, and inference sessions: entering a mode downloads and loads only that mode's weights, with no cross-model mixing. OmniAID results also show the routed **semantic expert direction** (person / animal / object / scene / anime) and the always-active artifact expert.

## 2. VINA video detection

The official VINA treats a video as a sequence of frames (`VideoFrameDataset` in `dataset/dataloader.py`), and `test.py` averages frame-level logits over time before sigmoid. The app follows the same approach and adds an adaptive recheck:

1. **First pass**: sample 4 frames uniformly across the video (official `uniform` strategy, including first and last);
2. **Fusion**: `mean_logit = mean(frame logits)`, `P(AI) = sigmoid(mean_logit)` — averaging in logit space, not probability space;
3. **Recheck**: if `P(AI) ≥ 0.35` (uncertain band or already judged AI), add one frame before and after each of the two most suspicious frames from the first pass, then re-fuse all 8 frames with the same formula (matching the official default `select_frame_nums=8`);
4. **Verdict**: `P(AI) ≥ 0.5` decides; the UI lists each frame as "time · P(AI) · logit".

## 3. Why no conversion is needed

Both repositories publish only `.pth` files (PyTorch `state_dict`), with no ONNX / TFLite / TorchScript versions. This project chooses **not to convert**, and instead reimplements the execution path on device:

1. `PthArchive` reads the `.pth` ZIP container and pickle tensor table directly (PyTorch stores each tensor as a separate STORED entry, readable randomly on demand);
2. `ClipVit` / `DinoVit` reproduce the forward pass in Java (including 2D RoPE, LayerScale, quick-GELU, and MoE SVD low-rank experts);
3. GEMM is delegated to **OpenBLAS for Android arm64** (JNI bindings provided by JavaCPP 1.5.11).

Weights are streamed from disk layer by layer, so only the current layer's parameters are ever in memory — this lets the 3 GB OmniAID model run on a phone.

## 4. Build

Requirements: JDK 17+, Android SDK Platform 34, Build-Tools 34.0.0.

```bash
# SDK path: either write local.properties or export ANDROID_HOME
echo "sdk.dir=/path/to/Android/Sdk" > local.properties

./gradlew :app:assembleDebug
# Output: app/build/outputs/apk/debug/app-debug.apk

adb install -r app/build/outputs/apk/debug/app-debug.apk
```

Release build: `./gradlew :app:assembleRelease`. The repo uses debug signing by default for easy installation; before a formal release, switch to your own keystore as described in Section 7 of [OPEN_SOURCE_GUIDE.md](OPEN_SOURCE_GUIDE.md).

> The build scripts prefer Aliyun / Tencent Cloud Maven mirrors by default, because some networks cannot reach `dl.google.com`. If your network has direct access, simply move `google()` to the top in `settings.gradle`.

## 5. First use

1. Open the app and select **OmniAID-Mirage** or **VINA**;
2. Tap "Download model" — downloads the corresponding `.pth` from hf-mirror.com, with resumable transfer, limited retries, and pause support;
3. After download, SHA-256 is computed and compared with the built-in hash; on success the status becomes "Ready";
4. Choose "Pick image from gallery" (VINA also supports video), then start inference;
5. The result card shows the verdict, P(AI), elapsed time, backend, and (for OmniAID) the routed expert and gate values.

Model storage location:

```
/sdcard/Android/data/com.aidetector.lab/files/models/
```

Uninstalling the app deletes the models. The app requests no storage permission and only reads/writes its own private directory.

> To bypass in-app download, you can also `adb push` the `.pth` into the directory above, then tap "Verify" in the app.
> On Android 11+, access restrictions to `Android/data` vary by vendor; if it fails, rely on the in-app download.

## 6. Upgrade install and model retention

An over-the-top install (`adb install -r` or tapping a new APK to upgrade) **does not invalidate downloaded models**:

| Aspect | Implementation | Behavior after upgrade |
| --- | --- | --- |
| App identity | `applicationId = com.aidetector.lab` fixed | Recognized as the same app, upgraded rather than freshly installed |
| Signature | Same signing key across versions | OTA install allowed; a different signature is rejected by the system |
| Version | `versionCode` increments each release | System accepts the upgrade |
| Model files | `getExternalFilesDir("models")`, path includes package name | App data directory retained, files untouched |
| Verify record | `SharedPreferences("model_verify")` | Retained with app data, "verified" state kept |
| Model spec | File name / byte count / SHA-256 unchanged across versions | No false "re-download required" after upgrade |

Only **uninstalling** the app (or manually tapping "Delete") clears the model files.

## 7. Directory structure

```
app/src/main/java/com/aidetector/lab/
├── App.java                     JavaCPP native library cache + process-level serial executor
├── MainActivity.java            Mode selection
├── DetectorActivity.java        Full single-mode flow: download / verify / pick image / pick video / infer / result
├── ImageLoader.java             SAF decode + EXIF rotation + long-side limit
├── model/
│   ├── ModelCatalog.java        ★ All download links, sizes, and SHA-256 live here
│   ├── ModelSpec.java
│   ├── ModelStore.java          File layout and SHA-256 verification
│   └── ModelDownloader.java     Range-based resumable download + retries
├── ml/
│   ├── PthArchive.java          .pth (ZIP+pickle) parsing and streaming tensor reads
│   ├── Nn.java                  GEMM / LayerNorm / softmax / activations (batched copies)
│   ├── ImageOps.java            PIL / torchvision-consistent resize and normalization
│   ├── ClipVit.java             CLIP ViT-L/14 dual tower + SVD-MoE
│   ├── DinoVit.java             DINOv3 ViT-L/16 + 2D RoPE
│   ├── OmniAidModel.java        OmniAID-Mirage assembly and forward
│   ├── VinaModel.java           VINA assembly and forward
│   ├── Engine.java              Unified Bitmap → result entry (model handle reuse)
│   ├── Detection.java           Model-agnostic image result object
│   ├── VideoAggregation.java    Video-level mean-logit fusion (aligned with official test.py)
│   └── VideoResult.java         Video result (per-frame + fused value)
├── video/
│   ├── VideoFrameSampler.java   MediaMetadataRetriever frame sampling (max resolution 1600)
│   └── VideoAnalyzer.java       Two-stage sampling orchestration + per-frame inference
└── ui/ProbabilityBar.java       Real / AI two-color probability bar

tools/parity/                    Desktop numerical parity (shares the same ml code as the app)
docs/                            Feasibility report, link list, fallback notes
```

**Changing a download link only requires editing the single file `ModelCatalog.java`.**

## 8. Correctness validation

Correctness is checked by "the same Java inference code + official PyTorch" parity on a desktop JVM:

| Model | Official PyTorch | This project (Java) | Difference |
| --- | --- | --- | --- |
| VINA | logit −4.9298 · P(fake) 0.00718 | logit −4.9228 · P(fake) 0.00723 | 0.007 |
| OmniAID-Mirage | 0.9692 / −1.5552 · P(fake) 0.07416 | 0.9649 / −1.5565 · P(fake) 0.07437 | ≤0.006 |

OmniAID routing is identical on both sides: expert 2 (0.87) + expert 3 (0.13) + artifact 5.
See `tools/parity/README.md` for reproduction steps.

Two real bugs found and fixed during parity work (already in the code):

- BLAS output sharing the same buffer as input (`Nn.linear(o, …, o)`) caused the result to be overwritten to 0;
- PIL performs two passes of resampling on uint8 images, rounding back to 8 bit each pass, while a pure-float implementation drifts by about 1 gray level, which after 24 layers made MoE route to the wrong expert. `ImageOps` now quantizes to 8 bit after each pass.

## 9. Known limitations

- Only `arm64-v8a` is supported (JavaCPP's OpenBLAS artifacts are 64-bit ARM only). x86 emulators cannot install it.
- A single OmniAID inference takes about 8 s on an 8-core desktop; video detection time grows linearly with the number of sampled frames (one forward per frame).
- Input images are limited to a long side of 1536 px (downsampled at decode), slightly different from the official "full original image" approach but far larger than the network input size.
- Video frame extraction caps the long side at 1600 px to constrain memory; for 4K footage this means downsampling before preprocessing.
- If OpenBLAS fails to load, it automatically falls back to pure-Java GEMM (correct results but very slow); the main UI shows the actual backend.
- Detection results are statistical judgments and cannot be the sole evidence; heavy compression and re-editing reduce confidence.

## 10. License and compliance

- **Code**: [MIT](LICENSE). Upstream licenses of third-party dependencies and models are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **OmniAID-Mirage**: both code and weights are MIT.
- **VINA**: neither the repository nor the model card declares a license. This project only provides download and runtime capability and **does not distribute the weights**; obtain authorization from the author before commercial use, app-store publishing, or redistribution.
- The app does not upload any image or video; models are downloaded over HTTPS; all inference happens locally.

## 11. Contributing

Issues and PRs are welcome; please read [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) first. Any change touching inference must include `tools/parity` numbers.

## 12. Acknowledgments

- [OmniAID](https://github.com/yunncheng/OmniAID) (Yunncheng) — model, weights, and semantic expert definitions;
- [VINA](https://github.com/mgiant/VINA) (mgiant) — model, weights, and video inference approach;
- [Meta DINOv3](https://github.com/facebookresearch/dinov3) and [OpenAI CLIP](https://github.com/openai/CLIP);
- [JavaCPP](https://github.com/bytedeco/javacpp) and [OpenBLAS](https://www.openblas.net/).

## 13. Disclaimer

This project is not affiliated with, nor endorsed by, the authors or organizations mentioned above. Detection results are for technical research and assistive judgment only, and do not constitute legal evidence, a basis for platform enforcement, or a content-compliance conclusion. Users bear their own compliance responsibility.
