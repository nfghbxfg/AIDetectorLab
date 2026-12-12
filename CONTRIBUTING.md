# 贡献指南

感谢你愿意改进 AIDetectorLab。以下是让改动顺利合并的约定。

## 开始之前

- 先搜索现有 Issue，避免重复；
- 大改动（新模型、架构调整、UI 重构）请先开 Issue 讨论方案，再动手；
- 小修复（拼写、文档、单点 bug）可以直接提 PR。

## 环境

- JDK 17、Android SDK 34、Gradle 8.7（仓库自带 Wrapper）；
- 仅支持 `arm64-v8a` 设备（Android 8.0+），模拟器需要 arm64 镜像；
- 首次构建会从 Google Maven / Maven Central 下载依赖。

```bash
./gradlew :app:assembleDebug
./gradlew :app:assembleRelease
```

## 代码约定

1. **纯 Java**（无 Kotlin），`sourceCompatibility 17`；
2. **推理代码与 Android 解耦**：`com.aidetector.lab.ml` 里的类不得引用 `android.*`，
   以便桌面端对拍（`tools/parity`）；
3. **数值优先**：任何触及前向计算的改动，必须附 `tools/parity` 的对拍结果
   （VINA 与 OmniAID 各一次），证明与官方 PyTorch 输出的差异不扩大；
4. **不引入模型转换格式**（ONNX/TFLite/TorchScript）。本项目的核心承诺是
   直接执行官方 `.pth`；
5. 不在代码或资源中写入下载链接的拷贝——链接只存在于 `ModelCatalog.java`；
6. 不提交权重、keystore、`local.properties`、构建产物。

## 提交信息

采用 Conventional Commits 风格，例如：

```
feat(video): 支持按 fps 策略抽帧
fix(download): 修复 416 后续传位置未重置
perf(nn): LayerNorm 改用批量拷贝
docs(readme): 补充升级安装说明
```

## Pull Request

- 一个 PR 只做一件事；
- 描述里写清：动机、改动点、验证方式（命令与输出）、影响的模块；
- UI 改动请附截图；
- 触及推理的改动请附对拍数字（差值表）；
- 合并前保持 CI 绿色。

## 行为准则

参与本项目即表示同意遵守 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。
