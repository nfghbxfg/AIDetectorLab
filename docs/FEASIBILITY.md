# 可行性报告

> 结论先行：两个模型都能**不做任何模型转换**，在 Android arm64 上直接读取官方 `.pth` 并完成推理。
> 已实现、已构建、已与官方 PyTorch 逐值对拍。没有使用任何第三方转换权重。

## 1. 调查对象

| | OmniAID-Mirage | VINA |
| --- | --- | --- |
| 任务 | AI 生成图像检测（二分类） | AI 生成图像 / 视频帧检测（二分类） |
| 论文 | arXiv:2511.08423 | arXiv:2605.21977（任务给定） |
| 官方代码 | github.com/yunncheng/OmniAID | github.com/mgiant/VINA |
| 权重仓库 | hf-mirror.com/Yunncheng/OmniAID | hf-mirror.com/mgiant/VINA_checkpoints |
| 权重文件 | `ckpt/checkpoint_omniaid_v1.pth` | `VINA_DINOv3-L_140k+DDA.pth` |
| 体积 / 张量数 | 3,269,036,790 B · 2804 个张量 | 1,212,678,500 B · 417 个张量 |
| 结构 | CLIP ViT-L/14@336 双塔 + 6 专家 SVD-MoE（rank 8，top-2，固定 artifact 专家） | DINOv3 ViT-L/16@256 + 线性头 |

两个都不是 LLM，而是视觉分类网络，所以 llama.cpp / MLC 这类 LLM 运行时完全不适用。

## 2. 官方发布格式调查（证据）

直接查 Hugging Face API 的 `siblings` 字段，两个仓库的完整文件列表如下：

```
Yunncheng/OmniAID
  .gitattributes
  README.md
  ckpt/checkpoint_omniaid_dino_v1.pth
  ckpt/checkpoint_omniaid_dino_v2.pth
  ckpt/checkpoint_omniaid_genimage_sd14.pth
  ckpt/checkpoint_omniaid_v1.pth
  ckpt/checkpoint_omniaid_v2.pth
  config/config_omniaid_dino_v1.json
  config/config_omniaid_dino_v2.json
  config/config_omniaid_genimage_paper.json
  config/config_omniaid_v1.json
  config/config_omniaid_v2.json

mgiant/VINA_checkpoints
  .gitattributes
  README.md
  VINA_DINOv3-L_140k+DDA.pth
```

**只有 `.pth`，没有 ONNX、TFLite、TorchScript、CoreML 或 GGUF。** 在 HF 上按 `OmniAID`
检索也只返回这一个（官方）仓库，没有第三方转换版本。

## 3. 各条路线为什么可行 / 不可行

| 路线 | 判断 | 原因 |
| --- | --- | --- |
| PyTorch Mobile (`org.pytorch`) | 不可行 | 只接受 TorchScript `.ptl`，必须先用 PyTorch 导出，属于模型转换 |
| ONNX Runtime Mobile | 不可行 | 需要 `torch.onnx.export`，且 MoE 的动态专家选择要改写图 |
| TFLite / LiteRT | 不可行 | 需要转换；SVD 低秩专家与双塔路由没有现成算子组合，需自定义算子 |
| 第三方转换权重 | 不存在 | 见第 2 节，两个模型都没有公开的 ONNX/TFLite 版本 |
| **自己解析 `.pth` 并实现前向** | **可行** | 见下 |

### 3.1 `.pth` 本身就是一个可按需读取的容器

PyTorch 的 `.pth` 是 ZIP：

- `archive/data.pkl` 保存 pickle 形式的张量表（名字、dtype、shape、storage 偏移）；
- 每个张量对应 `archive/data/<n>` 一个 **STORED（未压缩）** 条目，可以 `seek` 到任意偏移读取。

实测：`vina.pth` 的 417 个 storage 全部是 `compress_type=0`。这意味着不需要把 3 GB 读进内存，
可以逐层 `seek + read`。这也是端侧内存可行的关键。

### 3.2 需要的算子都能手写

| 算子 | 说明 |
| --- | --- |
| patch embedding | 用 im2col + GEMM 表达 14×14 / 16×16 卷积 |
| LayerNorm / softmax / GELU / quick-GELU | 逐元素或按行归约 |
| 多头注意力 | 每个头两次 GEMM（S×S×64 与 S×64×S） |
| 2D RoPE（DINOv3） | 按 patch 坐标生成 cos/sin，作用在 q/k 的 2D 子空间 |
| LayerScale（DINOv3） | 逐通道乘 lambda |
| SVD-MoE（OmniAID） | `W_main` + Σ gate_e · U_e · diag(S_e) · V_eᵀ，全部是 GEMM |

### 3.3 端侧 BLAS 有现成依赖

`org.bytedeco:openblas:0.3.28-1.5.11:android-arm64` 提供了
`libopenblas.so` / `libjniopenblas.so`，`org.bytedeco:javacpp:1.5.11:android-arm64` 提供
`libjnijavacpp.so`。实测依赖只有 `liblog/libdl/libm/libc`，全部是 Android 系统库：

```
libjniopenblas.so  NEEDED libopenblas.so, liblog.so, libdl.so, libm.so, libc.so   (AArch64)
libopenblas.so     NEEDED libdl.so, libm.so, libc.so                              (AArch64)
```

这带来一个重要好处：**同一份推理代码可以在桌面 JVM 上用 linux-x86_64 版 OpenBLAS 跑**，
从而在没有手机的情况下完成数值验证。

## 4. 最终选择的运行路径

```
.pth 文件
  └─ PthArchive        解析 ZIP + pickle，建立 名字→(storage, offset, shape, dtype) 索引
      └─ ClipVit / DinoVit   逐层流式加载权重，Java 实现前向
          └─ Nn → JavaCPP → OpenBLAS(arm64)   GEMM
```

不转换、不落地中间格式、不内置权重。APK 里只有代码与约 35 MB 原生库（压缩后 13 MB）。

## 5. 数值验证

环境：桌面 JVM（OpenJDK 20，5 线程 OpenBLAS），同一张 640×480 合成图，官方权重。
参考值由官方代码（`models/OmniAID.py`、`models/DINOv3.py`）+ transformers 官方实现生成。

| 模型 | 指标 | 官方 PyTorch | 本项目 Java | 绝对差 |
| --- | --- | --- | --- | --- |
| VINA | logit | −4.9298 | −4.9228 | 0.0070 |
| VINA | P(fake) | 0.00718 | 0.00723 | 0.00005 |
| OmniAID | logit(real) | 0.9692 | 0.9649 | 0.0043 |
| OmniAID | logit(fake) | −1.5552 | −1.5565 | 0.0013 |
| OmniAID | P(fake) | 0.07416 | 0.07437 | 0.00021 |
| OmniAID | 专家路由 | expert 2 / 3 + artifact | expert 2 / 3 + artifact | 一致 |
| OmniAID | 门控权重 | 0.8708 / 0.1292 | 0.8700 / 0.1300 | ≤0.001 |

对拍过程中定位并修复了两个真实缺陷：

1. **GEMM 输入输出同址**：`Nn.linear(o, …, o)` 时 BLAS 先把输出清零，结果只剩 bias。
   DINOv3 第 0 层的 attention 输出因此变成常量。改为写入独立缓冲区。
2. **PIL 的 8 bit 中间量化**：PIL 对 uint8 图像做两趟重采样，每趟都舍入回 uint8；
   纯 float 实现会差约 1 个灰阶，经 24 层放大后 OmniAID 的路由从 expert 3 翻到 expert 4。
   现在 `ImageOps.resize` 在两趟之后都做同样的量化，路由恢复一致。

## 6. 第三方转换模型的调查结果与许可

- 未找到任何第三方转换版本（ONNX/TFLite）。两个 HF 仓库都只有 `.pth`。
- 因此**没有启用**第三方权重路径；应用只接受官方 `.pth`，并用结构校验拒绝错误的文件
  （OmniAID 要求存在 `feature_extractor.embeddings.class_embedding`，VINA 要求
  `backbone.embeddings.cls_token`）。
- 许可：
  - OmniAID：MIT（仓库 LICENSE 与 HF `license: mit` 一致）。
  - VINA：仓库没有 LICENSE 文件，HF 模型卡未声明 license。**本项目不分发权重**，
    仅提供下载与本地执行；再分发或商用前需向作者确认。
  - 运行时依赖：JavaCPP（Apache-2.0）、OpenBLAS（BSD-3-Clause）、AndroidX 与 Material（Apache-2.0）。

## 7. 已知风险与边界

| 风险 | 影响 | 现状 |
| --- | --- | --- |
| 设备不是 arm64 | 无法安装/加载 | 只打包 `arm64-v8a`，`minSdk 26` |
| OpenBLAS 加载失败 | 推理极慢 | 自动退到纯 Java 分块 GEMM，主界面显示实际后端 |
| 内存不足 | 推理中断 | 权重逐层流式读取；捕获 `OutOfMemoryError` 并提示关闭后台应用 |
| 首次推理耗时长 | 用户体验 | OmniAID 桌面约 8 s（1.1.0 批量化后，1.0.0 约 49 s）、手机通常在数十秒内；界面实时显示阶段与秒数 |
| 图片被降采样 | 与官方原图直送略有差异 | 长边上限 1536 px，远大于网络输入（336/256） |
| VINA 许可未声明 | 合规风险 | 已在 README 与本节标注 |

## 8. 复现方式

见 `tools/parity/README.md`：编译 `app/src/main/java/com/aidetector/lab/ml` 与
`ParityCheck.java`，用 linux-x86_64 的 JavaCPP/OpenBLAS 运行；Python 参考脚本
`ref_vina.py` / `ref_omniaid.py` 读取同一份官方权重。
