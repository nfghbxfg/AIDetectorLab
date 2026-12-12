# 模型链接清单

所有链接集中在 `app/src/main/java/com/aidetector/lab/model/ModelCatalog.java`，改地址只需要改这一处。
APK 内不打包任何权重。

## 1. 权重下载（Hugging Face 镜像站）

| 模式 | 文件 | 下载地址 | 大小 | SHA-256 |
| --- | --- | --- | --- | --- |
| OmniAID-Mirage | `checkpoint_omniaid_v1.pth` | `https://hf-mirror.com/Yunncheng/OmniAID/resolve/main/ckpt/checkpoint_omniaid_v1.pth` | 3,269,036,790 B（3.05 GB） | `b616d6511b52b855ea92f4952e0d46dc26082515bd658fc9545fdfd044bad9b7` |
| VINA | `VINA_DINOv3-L_140k+DDA.pth` | `https://hf-mirror.com/mgiant/VINA_checkpoints/resolve/main/VINA_DINOv3-L_140k%2BDDA.pth` | 1,212,678,500 B（1.13 GB） | `1c46c9d82be7d4ecb618b2735d9701f09321dfc90c3b338ee88af32033d1c59d` |

说明：

- 域名统一为 **hf-mirror.com**（Hugging Face 镜像站），不是 huggingface.co。
- VINA 文件名里的 `+` 在 URL 中必须编码为 `%2B`，否则服务器会把它解释成空格。
- 两个文件都是官方发布的原始 PyTorch `state_dict`，未做任何转换或重新打包。
- 哈希由本地完整下载后计算，应用会在下载结束后重新计算并比对。

## 2. 项目主页（GitHub 主站）

| 内容 | 地址 |
| --- | --- |
| OmniAID 官方代码 | `https://github.com/yunncheng/OmniAID` |
| VINA 官方代码 | `https://github.com/mgiant/VINA` |

按要求，GitHub 相关资源一律使用 **github.com 主站**，不使用任何 GitHub 镜像。

## 3. 模型卡 / 论文

| 内容 | 地址 |
| --- | --- |
| OmniAID 模型卡（镜像） | `https://hf-mirror.com/Yunncheng/OmniAID` |
| VINA 权重仓库（镜像） | `https://hf-mirror.com/mgiant/VINA_checkpoints` |
| OmniAID 论文 | arXiv:2511.08423 |
| VINA 论文 | arXiv:2605.21977 |

## 4. 第三方转换版本

**不存在可用的第三方转换版本。** 两个 HF 仓库的文件清单里只有 `.pth`，没有 ONNX / TFLite /
TorchScript；在 HF 检索 `OmniAID` 也只返回官方仓库。因此应用不提供“第三方模型”下载项，
也不虚构链接。

如果后续出现了可靠的转换版本，接入方式见 `docs/FALLBACK.md` 第 4 节。

## 5. 许可

| 模型 | 许可 | 依据 |
| --- | --- | --- |
| OmniAID-Mirage | MIT | 仓库 `LICENSE` 与 HF 模型卡 `license: mit` |
| VINA | 未声明 | 仓库无 `LICENSE`，HF 模型卡无 license 字段 |

应用只下载、不内嵌、不再分发权重。VINA 用于商业场景前请先联系作者确认授权。
