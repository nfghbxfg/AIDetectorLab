# 安全策略

## 报告漏洞

请**不要**通过公开 Issue 报告安全问题。任选其一：

1. GitHub 仓库的 **Security → Report a vulnerability**（私密披露，推荐）；
2. 邮件联系维护者（在仓库 About 或提交记录中可见）。

请在报告中包含：受影响版本（`versionName` + 提交号）、复现步骤、影响面评估、
以及可选的修复建议。我们会在 7 天内确认收到，30 天内给出处理结论。

## 支持范围

| 版本 | 安全修复 |
| --- | --- |
| 最新 release | ✅ |
| 更早版本 | 仅关键问题，建议升级 |

## 本项目的安全模型

- **不内置权重**：APK 不含模型文件；权重由用户在应用内下载并做 SHA-256 校验。
- **不用 `torch.load`**：`.pth` 由自实现的 ZIP + pickle 解析器只读解析，
  不会执行任意 Python 代码（`torch.load` 的历史 RCE 风险不适用于本项目）。
- **模型来源固定**：下载链接集中在 `ModelCatalog.java`，全部为 HTTPS。
- **无明文流量**：`targetSdk 34`，未开启 `usesCleartextTraffic`。
- **最小权限**：仅 `INTERNET` 与 `ACCESS_NETWORK_STATE`，不申请存储/相机权限
  （图片/视频经系统选择器读取）。
- **不导出多余组件**：仅 `MainActivity` 为 launcher 导出。

## 供应链

- 依赖通过 Gradle 从 Maven Central / Google Maven 解析，版本在 `app/build.gradle` 锁定。
- 原生库来自 JavaCPP 官方 Maven 构件（`javacpp` / `openblas` 的 `android-arm64` 分类器）。
- 模型权重通过 SHA-256 固定校验值锁定（见 `ModelCatalog.java`），任何不一致都会被拒绝。

## 发布前检查（维护者）

1. 确认 `git status` 中没有 `*.pth` / `*.jks` / `local.properties` / `build/` 产物；
2. 确认 `ModelCatalog.java` 的 URL 与 SHA-256 仍指向官方发布；
3. 用正式 keystore 签名（当前仓库默认复用 debug 签名，仅用于本地测试）；
4. 在 arm64 真机上完成一次"安装 → 下载 → 校验 → 推理"全链路验证。
