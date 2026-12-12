# 桌面数值对拍工具

这里放的是**在电脑上验证端侧推理代码**的工具。它们和 App 使用同一份
`app/src/main/java/com/aidetector/lab/ml/*.java`，只是把 OpenBLAS 换成 Linux x86_64 版本，
所以能在没有手机的情况下检查数值正确性。

| 文件 | 用途 |
| --- | --- |
| `ParityCheck.java` | 跑完整推理，输出 logit / 概率 / 路由 |
| `ParityClip.java` | 打印 CLIP 塔的 embedding 与 pooled 特征，用于逐段比对 |
| `ParityImage.java` | 导出预处理后的 CHW 张量，供 Python 侧做逐元素 diff |
| `ref_vina.py` | 用官方 VINA 代码 + 官方权重生成参考输出 |
| `ref_omniaid.py` | 用官方 OmniAID 代码 + 官方权重生成参考输出 |

## 1. 准备依赖

```bash
cd tools/parity
mkdir -p libs && cd libs
BASE=https://repo1.maven.org/maven2
curl -LO $BASE/org/bytedeco/javacpp/1.5.11/javacpp-1.5.11.jar
curl -LO $BASE/org/bytedeco/javacpp/1.5.11/javacpp-1.5.11-linux-x86_64.jar
curl -LO $BASE/org/bytedeco/openblas/0.3.28-1.5.11/openblas-0.3.28-1.5.11.jar
curl -LO $BASE/org/bytedeco/openblas/0.3.28-1.5.11/openblas-0.3.28-1.5.11-linux-x86_64.jar
```

## 2. 编译并运行

```bash
cd tools/parity
CP="libs/javacpp-1.5.11.jar:libs/javacpp-1.5.11-linux-x86_64.jar:libs/openblas-0.3.28-1.5.11.jar:libs/openblas-0.3.28-1.5.11-linux-x86_64.jar"
mkdir -p out
javac -nowarn -cp "$CP" -d out $(find ../../app/src/main/java/com/aidetector/lab/ml -name '*.java') ParityCheck.java
java -Xmx3g -cp "$CP:out" ParityCheck vina   /path/to/image.png /path/to/vina.pth
java -Xmx3g -cp "$CP:out" ParityCheck omniaid /path/to/image.png /path/to/checkpoint_omniaid_v1.pth
```

三个工具的图像路径与权重路径均需通过命令行参数显式传入，源码中不含任何本机绝对路径。

```bash
java -Xmx3g -cp "$CP:out" ParityImage /path/to/image.png /path/to/output-dir
java -Xmx3g -cp "$CP:out" ParityClip  /path/to/image.png /path/to/omniaid_v1.pth
```

## 3. Python 参考实现

需要 `torch`、`torchvision`、`transformers`、`Pillow`，以及两个官方仓库的源码：

```bash
export OMNIAID_REPO=/path/to/OmniAID     # github.com/yunncheng/OmniAID
export VINA_REPO=/path/to/VINA           # github.com/mgiant/VINA
export CKPT_DIR=/path/to/ckpt
python3 ref_vina.py
python3 ref_omniaid.py
```

## 4. 2026-12 的实测结果

同一张 640×480 合成图、同一组官方权重：

| 模型 | 官方 PyTorch | 本项目 Java | 差异 |
| --- | --- | --- | --- |
| VINA | logit −4.9298 · P(fake) 0.00718 | logit −4.9228 · P(fake) 0.00723 | 0.007 |
| OmniAID-Mirage | logit real 0.9692 / fake −1.5552 · P(fake) 0.07416 | 0.9649 / −1.5565 · P(fake) 0.07437 | ≤0.006 |

OmniAID 的专家路由在两边都是 expert 2 / expert 3 + artifact，门控权重 0.87 / 0.13。
