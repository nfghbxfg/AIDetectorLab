# 第三方组件与模型许可声明

本项目**不包含**任何模型权重。APK 中只有代码与原生库；权重由用户在应用内按链接下载，
并分别遵循其上游许可。

## 运行时依赖

| 组件 | 版本 | 许可证 | 用途 |
| --- | --- | --- | --- |
| AndroidX AppCompat | 1.6.1 | Apache-2.0 | 界面基础 |
| Material Components for Android | 1.11.0 | Apache-2.0 | 界面组件 |
| AndroidX ExifInterface | 1.3.7 | Apache-2.0 | 读取照片方向 |
| JavaCPP | 1.5.11 | Apache-2.0 | JNI 绑定与原生内存访问 |
| OpenBLAS (bytedeco build) | 0.3.28 | BSD-3-Clause | GEMM 内核（arm64） |

JavaCPP / OpenBLAS 以 Maven 构件形式引入，构建时由 Gradle 下载，源码不内置其二进制。

## 模型与参考实现

| 资源 | 来源 | 许可证 | 说明 |
| --- | --- | --- | --- |
| OmniAID-Mirage 权重 `checkpoint_omniaid_v1.pth` | [Yunncheng/OmniAID](https://huggingface.co/Yunncheng/OmniAID) | **MIT**（仓库 LICENSE） | 用户自行下载，不随本项目分发 |
| OmniAID 架构 / 预处理约定 | [github.com/yunncheng/OmniAID](https://github.com/yunncheng/OmniAID) | MIT | 本项目为独立的 Java 前向实现，参考其公开的模型结构与推理约定 |
| VINA 权重 `VINA_DINOv3-L_140k+DDA.pth` | [mgiant/VINA_checkpoints](https://huggingface.co/mgiant/VINA_checkpoints) | **仓库未声明许可证** | 用户自行下载；商用或再分发前须联系作者取得授权 |
| VINA 架构 / 视频推理约定 | [github.com/mgiant/VINA](https://github.com/mgiant/VINA) | 未声明 | 视频帧采样与 logit 均值融合参照其 `test.py` 的公开行为 |
| DINOv3 ViT 结构参考 | Hugging Face Transformers `dinov3_vit` | Apache-2.0 | 仅参考公开的结构定义（RoPE/LayerScale 布局） |

## 合规提示

1. **不要把模型权重提交进仓库**。`.gitignore` 已排除 `*.pth` / `*.onnx` / `*.tflite`。
2. VINA 权重未声明许可证，若你的发行渠道需要明确授权（如应用商店），请先联系 VINA 作者；
   OmniAID 为 MIT，保留其版权与许可声明即可。
3. 本项目与 OmniAID、VINA、Meta DINOv3、OpenAI CLIP 的作者均无隶属关系，也未获其背书。
4. 检测结果仅供技术研究与辅助判断，不构成法律证据或内容合规结论。
