# AIDetectorLab

[English](README_EN.md) | 中文

![Android CI](https://github.com/nfghbxfg/AIDetectorLab/actions/workflows/android-ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Platform: Android arm64](https://img.shields.io/badge/platform-Android%20arm64-3ddc84.svg)

在 Android 设备上**直接执行官方 PyTorch `.pth` 权重**的 AI 生成内容检测器，内置
**OmniAID-Mirage**（图像，MoE 六专家）与 **VINA**（图像 + 视频帧，DINOv3）两个独立模式。

- **不做模型转换**：不导出 ONNX/TFLite/TorchScript，端侧自行解析 ZIP + pickle 并执行前向；
- **不打包权重**：APK 13 MB，只有代码与 arm64 原生库；模型首次使用时按链接下载并校验 SHA-256；
- **完全本地推理**：图像与视频不上传，仅联网下载模型；
- **数值可复现**：与官方 PyTorch 的输出差异在 0.007 以内，桌面端提供对拍工具。


## 文档导航

| 文档 | 内容 |
| --- | --- |
| [OPEN_SOURCE_GUIDE.md](OPEN_SOURCE_GUIDE.md) | 从安全检查到首个 Release 的完整开源步骤 |
| [docs/FEASIBILITY.md](docs/FEASIBILITY.md) | 可行性报告：为何不转换、依赖选型、数值验证 |
| [docs/MODEL_LINKS.md](docs/MODEL_LINKS.md) | 模型链接清单（HF 镜像 / GitHub 主站）与 SHA-256 |
| [docs/FALLBACK.md](docs/FALLBACK.md) | 失败回退：直接执行失败时怎么办 |
| [CHANGELOG.md](CHANGELOG.md) | 版本变更记录 |
| [CONTRIBUTING.md](CONTRIBUTING.md) | 贡献指南（含对拍要求） |
| [SECURITY.md](SECURITY.md) | 漏洞披露与安全模型 |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | 依赖与模型的上游许可 |

## 1. 两个模式

| | OmniAID-Mirage | VINA |
| --- | --- | --- |
| 骨干 | CLIP ViT-L/14 @336（双塔） | DINOv3 ViT-L/16 @256 |
| 判别头 | 6 专家 MoE，top-2 + 固定 artifact 专家 | 线性二分类头 |
| 输入 | 两段 PIL 双线性缩放至 512 → 336，CLIP 归一化 | 短边 256 + 中心裁剪，ImageNet 归一化 |
| 权重 | `checkpoint_omniaid_v1.pth` · 3,269,036,790 B | `VINA_DINOv3-L_140k+DDA.pth` · 1,212,678,500 B |
| 视频 | 不支持（图像模型） | 支持，逐帧 + logit 均值融合 |
| 许可 | MIT | 仓库与模型卡均未声明（见第 10 节） |

两个模式在 UI、文件、推理会话上完全独立：进入哪个模式就只下载、只加载那个模式的权重，
不会串模型。OmniAID 的结果会显示路由到的**语义专家方向**（人物/动物/物体/场景/动漫）
与恒激活的 artifact 专家。

## 2. VINA 视频检测

VINA 官方把视频当作帧序列（`dataset/dataloader.py` 的 `VideoFrameDataset`），`test.py`
把帧级 logits 在时间维取均值后 sigmoid。App 沿用该口径并加一层自适应复核：

1. **首轮**：全片均匀取 4 帧（官方 `uniform` 策略，含首尾）；
2. **融合**：`mean_logit = mean(帧 logits)`，`P(AI) = sigmoid(mean_logit)`——在 logit 空间平均，不是概率平均；
3. **复核**：若 `P(AI) ≥ 0.35`（不确定带或已判 AI），取首轮最可疑的两帧前后各补 1 帧，8 帧按同一公式重新融合（与官方默认 `select_frame_nums=8` 一致）；
4. **结论**：`P(AI) ≥ 0.5` 判定，界面列出每帧"时间 · P(AI) · logit"。

## 3. 为什么不需要转换

两个仓库都只发布 `.pth`（PyTorch `state_dict`），没有 ONNX / TFLite / TorchScript 版本。
本项目选择**不转换**，而是在端侧重新实现执行路径：

1. `PthArchive` 直接读 `.pth` 的 ZIP 容器与 pickle 张量表（PyTorch 把每个张量存成独立的
   STORED 条目，可按需随机读取）；
2. `ClipVit` / `DinoVit` 用 Java 复现前向（含 2D RoPE、LayerScale、quick-GELU、MoE 的
   SVD 低秩专家）；
3. GEMM 交给 **OpenBLAS for Android arm64**（JavaCPP 1.5.11 提供 JNI 绑定）。

权重按层从磁盘流式读入，内存里始终只有当前层的参数，因此 3 GB 的 OmniAID 也能在手机上跑。

## 4. 构建

要求：JDK 17+、Android SDK Platform 34、Build-Tools 34.0.0。

```bash
# SDK 路径二选一：写进 local.properties，或导出 ANDROID_HOME
echo "sdk.dir=/path/to/Android/Sdk" > local.properties

./gradlew :app:assembleDebug
# 产物：app/build/outputs/apk/debug/app-debug.apk

adb install -r app/build/outputs/apk/debug/app-debug.apk
```

Release 包：`./gradlew :app:assembleRelease`。仓库默认用 debug 签名，方便直接安装；
正式发布前请按 [OPEN_SOURCE_GUIDE.md](OPEN_SOURCE_GUIDE.md) 第 7 节换成自己的 keystore。

> 构建脚本默认优先使用阿里云 / 腾讯云的 Maven 镜像，因为部分网络无法访问
> `dl.google.com`。如果你的网络可以直连，把 `settings.gradle` 里的 `google()` 提前即可。

## 5. 首次使用

1. 打开应用，选择 **OmniAID-Mirage** 或 **VINA**；
2. 点「下载模型」——从 hf-mirror.com 下载对应 `.pth`，支持断点续传、限次重试、暂停；
3. 下载完成后自动计算 SHA-256 并与内置哈希比对，通过后状态变为「已就绪」；
4. 「从相册选择图片」（VINA 还可选择视频），再点开始推理；
5. 结果卡展示判定、P(AI)、耗时、后端，以及（OmniAID）路由专家与门控值。

模型存放位置：

```
/sdcard/Android/data/com.aidetector.lab/files/models/
```

卸载应用即删除模型。应用不申请存储权限，只读写自己的私有目录。

> 想绕过应用内下载时，也可以用 `adb push` 把 `.pth` 放到上面的目录，再回应用里点「校验」。
> Android 11+ 对 `Android/data` 的访问限制因厂商而异，失败时请以应用内下载为准。

## 6. 升级安装与模型保留

覆盖安装（`adb install -r` 或点击新 APK 升级）**不会使已下载的模型失效**：

| 环节 | 实现 | 覆盖安装后的行为 |
| --- | --- | --- |
| 应用身份 | `applicationId = com.aidetector.lab` 固定 | 识别为同一应用，走升级而非新装 |
| 签名 | 各版本使用同一签名密钥 | 允许覆盖安装；签名不同会被系统拒绝 |
| 版本号 | `versionCode` 逐版递增 | 系统接受升级 |
| 模型文件 | `getExternalFilesDir("models")`，路径含包名 | 应用数据目录保留，文件不动 |
| 校验记录 | `SharedPreferences("model_verify")` | 随应用数据保留，「已校验」状态不丢 |
| 模型规格 | 文件名 / 字节数 / SHA-256 各版本不变 | 升级后不会误判要求重下 |

只有**卸载**应用（或手动点「删除」）才会清除模型文件。

## 7. 目录结构

```
app/src/main/java/com/aidetector/lab/
├── App.java                     JavaCPP 原生库缓存 + 进程级串行执行器
├── MainActivity.java            模式选择
├── DetectorActivity.java        单模式完整流程：下载 / 校验 / 选图 / 选视频 / 推理 / 结果
├── ImageLoader.java             SAF 解码 + EXIF 旋转 + 长边限制
├── model/
│   ├── ModelCatalog.java        ★ 所有下载链接、大小、SHA-256 集中在这里
│   ├── ModelSpec.java
│   ├── ModelStore.java          文件布局与 SHA-256 校验
│   └── ModelDownloader.java     Range 断点续传 + 重试
├── ml/
│   ├── PthArchive.java          .pth (ZIP+pickle) 解析与张量流式读取
│   ├── Nn.java                  GEMM / LayerNorm / softmax / 激活函数（批量拷贝）
│   ├── ImageOps.java            PIL / torchvision 一致的缩放与归一化
│   ├── ClipVit.java             CLIP ViT-L/14 双塔 + SVD-MoE
│   ├── DinoVit.java             DINOv3 ViT-L/16 + 2D RoPE
│   ├── OmniAidModel.java        OmniAID-Mirage 组装与前向
│   ├── VinaModel.java           VINA 组装与前向
│   ├── Engine.java              Bitmap → 结果的统一入口（模型句柄复用）
│   ├── Detection.java           模型无关的图片结果对象
│   ├── VideoAggregation.java    视频级 logit 均值融合（对齐官方 test.py）
│   └── VideoResult.java         视频结果（逐帧 + 融合值）
├── video/
│   ├── VideoFrameSampler.java   MediaMetadataRetriever 抽帧（分辨率上限 1600）
│   └── VideoAnalyzer.java       两级采样编排 + 逐帧推理
└── ui/ProbabilityBar.java       真实 / AI 双色概率条

tools/parity/                    桌面端数值对拍（与 App 共用同一份 ml 代码）
docs/                            可行性报告、链接清单、回退说明
```

**改下载链接只需要动 `ModelCatalog.java` 一个文件。**

## 8. 正确性验证

正确性用「同一份 Java 推理代码 + 官方 PyTorch」在桌面 JVM 上对拍：

| 模型 | 官方 PyTorch | 本项目 Java | 差异 |
| --- | --- | --- | --- |
| VINA | logit −4.9298 · P(fake) 0.00718 | logit −4.9228 · P(fake) 0.00723 | 0.007 |
| OmniAID-Mirage | 0.9692 / −1.5552 · P(fake) 0.07416 | 0.9649 / −1.5565 · P(fake) 0.07437 | ≤0.006 |

OmniAID 的路由结果两边一致：expert 2 (0.87) + expert 3 (0.13) + artifact 5。
复现方式见 `tools/parity/README.md`。

对拍过程中修掉的两个真实 bug（已进入代码）：

- BLAS 输出与输入同址（`Nn.linear(o, …, o)`）导致结果被覆盖成 0；
- PIL 在 uint8 图像上分两趟重采样、每趟都舍入回 8 bit，而纯 float 实现会偏差约 1 个灰阶，
  经 24 层放大后使 MoE 路由选错专家。现在 `ImageOps` 在每趟之后做 8 bit 量化。

## 9. 已知限制

- 只支持 `arm64-v8a`（JavaCPP 的 OpenBLAS 构件只有 64 位 ARM）。x86 模拟器无法安装。
- OmniAID 单次推理在桌面 8 核约 8 s；视频检测耗时随采样帧数线性增长（每帧一次前向）。
- 输入图长边限制为 1536 px（解码时降采样），与官方「原图直送」略有差异，但远大于网络输入尺寸。
- 视频抽帧长边上限 1600 px，以约束内存；对 4K 素材相当于先降采样再预处理。
- 若 OpenBLAS 加载失败，会自动退到纯 Java GEMM（结果正确但非常慢），主界面显示实际后端。
- 检测结果是统计判断，不能作为唯一证据；强压缩、二次编辑会降低置信度。

## 10. 许可证与合规

- **代码**：[MIT](LICENSE)。第三方依赖与模型的上游许可见
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- **OmniAID-Mirage**：代码与权重均为 MIT。
- **VINA**：仓库与模型卡均未声明许可证。本项目只提供下载与运行能力，**不分发权重**；
  商用、上架应用商店或再分发前，请向作者取得授权。
- 应用不上传任何图像或视频；模型通过 HTTPS 下载；所有推理在本地完成。

## 11. 贡献

欢迎 Issue 与 PR，请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 与
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。触及推理的改动必须附 `tools/parity` 对拍数字。

## 12. 致谢

- [OmniAID](https://github.com/yunncheng/OmniAID)（Yunncheng）——模型、权重与语义专家定义；
- [VINA](https://github.com/mgiant/VINA)（mgiant）——模型、权重与视频推理口径；
- [Meta DINOv3](https://github.com/facebookresearch/dinov3) 与 [OpenAI CLIP](https://github.com/openai/CLIP)；
- [JavaCPP](https://github.com/bytedeco/javacpp) 与 [OpenBLAS](https://www.openblas.net/)。

## 13. 免责声明

本项目与上述作者及组织无隶属关系，未获其背书。检测结果仅供技术研究与辅助判断，
不构成法律证据、平台处罚依据或内容合规结论。使用者需自行承担合规责任。
