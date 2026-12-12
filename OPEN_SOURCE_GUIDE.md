# AIDetectorLab 开源发布教程

本教程按顺序执行即可把项目发布到 GitHub（含 CI 与首个 Release）。
全部命令在项目根目录 `AIDetectorLab/` 下运行。

> 预计耗时：首次约 30–60 分钟（不含 CI 排队与真机验收）。
> 需要：Git、JDK 17、Android SDK 34、一个 GitHub 账号（可选 `gh` CLI）。

---

## 第 0 步：发布前安全检查（必做）

**目标**：确认仓库里没有不该公开的东西。以下命令应全部通过。

```bash
# 0.1 不得存在模型权重、密钥、构建产物、本机配置
git ls-files 2>/dev/null | grep -E '\.(pth|onnx|tflite|jks|keystore|apk|aab)$' && echo "!! 有敏感文件" || echo "OK: 无敏感文件"
ls -la local.properties 2>/dev/null && echo "注意: local.properties 存在，确认已在 .gitignore"

# 0.2 不得含个人绝对路径或密钥字面量
grep -rn "/Users/\|/home/\|/root/" --include="*.java" --include="*.gradle" --include="*.xml" . || echo "OK: 无绝对路径"

# 0.3 下载链接必须集中在 ModelCatalog.java
grep -rn "hf-mirror.com" app/src/main/java | grep -v ModelCatalog.java || echo "OK: 链接已集中"

# 0.4 构建目录不在版本控制内
git status --porcelain 2>/dev/null | grep -E "app/build|\.gradle/" && echo "!! 构建产物被跟踪" || echo "OK"
```

**判定**：出现 `!!` 必须先清理（`git rm --cached ...` 或补 `.gitignore`），否则推送后历史里会永久留存。

`.gitignore` 已覆盖：`build/`、`app/build/`、`.gradle/`、`local.properties`、`*.pth`、`*.apk`、
`*.jks`、`*.keystore`。若你新增了其他本机文件，先补进去。

---

## 第 1 步：确认许可证

仓库已附带：

| 文件 | 作用 |
| --- | --- |
| `LICENSE` | 代码采用 **MIT**；文末注明"不覆盖模型权重" |
| `THIRD_PARTY_NOTICES.md` | 依赖与模型的上游许可清单 |

**为什么是 MIT**：与上游 OmniAID（MIT）兼容，条款最短，商用/修改/再分发都允许，
只需保留版权与许可声明。

**必须知道的边界**：

- OmniAID 权重：MIT，可随你二次分发（但本项目约定仍不打包进 APK）。
- **VINA 权重：上游未声明许可证**。本项目不随仓库/APK 分发它，只提供官方链接。
  若你要在应用商店上架或商业分发，请先联系 VINA 作者取得书面授权，否则有合规风险。
- 若你希望代码也采用 Apache-2.0（含专利授权条款），把 `LICENSE` 换成 Apache-2.0 全文，
  并同步修改 README 的许可证段落即可。

---

## 第 2 步：本地 Git 初始化与首次提交

```bash
cd AIDetectorLab
git init -b main
git add .
git status            # 逐项确认：没有 build/、local.properties、*.apk、*.pth
git commit -m "feat: initial open-source release (v1.4.0)"
```

若 `git status` 里出现 `local.properties`，说明 `.gitignore` 未生效，检查文件名拼写
（必须是仓库根目录的 `.gitignore`）。

---

## 第 3 步：创建 GitHub 仓库

### 方式 A：网页

1. 打开 https://github.com/new
2. Repository name：`AIDetectorLab`（或你喜欢的名字）
3. 可见性选 **Public**
4. **不要**勾选 "Add a README / .gitignore / license"（本地已有）
5. 点击 Create repository

### 方式 B：gh CLI

```bash
gh auth login          # 首次使用需登录
gh repo create AIDetectorLab --public --source=. --remote=origin --push
```

方式 B 会直接推送，可跳过第 4 步。

---

## 第 4 步：推送代码

```bash
git remote add origin https://github.com/<你的用户名>/AIDetectorLab.git
git push -u origin main
```

推送后确认：

- 仓库首页能正确渲染 README（表格、代码块）；
- 文件列表里**没有** `app/build/`、`local.properties`；
- 右侧 "About" 里 GitHub 自动识别到 **MIT license**。

---

## 第 5 步：配置仓库

在仓库页面逐项设置：

1. **About（右上角齿轮）**
   - Description：`在 Android 端直接执行官方 .pth 的 AI 生成图像/视频检测器（OmniAID-Mirage + VINA）`
   - Topics：`android` `on-device-ai` `ai-generated-image-detection` `deepfake-detection`
     `clip` `dinov3` `mixture-of-experts` `pytorch` `java` `openblas`
2. **Settings → General**
   - Features：按需开启 Issues、Discussions；
   - Pull Requests：开启 "Allow squash merging"，关闭其余合并方式（保持线性历史）。
3. **Settings → Actions → General**
   - Workflow permissions 选 **Read and write permissions**（Release 工作流需要写权限）。
4. **Settings → Branches**（可选）
   - 给 `main` 加保护规则：要求 PR + CI 通过后才能合并。
5. **Security**
   - 开启 **Private vulnerability reporting**（对应 `SECURITY.md` 的披露渠道）；
   - 开启 **Dependabot alerts**（依赖漏洞提醒）。

---

## 第 6 步：验证 CI

推送后打开 **Actions** 标签页，应看到 `Android CI` 正在运行：

| 步骤 | 预期 |
| --- | --- |
| Set up JDK 17 | 成功 |
| Set up Android SDK | 成功 |
| Build debug APK | `BUILD SUCCESSFUL` |
| Upload debug APK | 产物 `app-debug` 可下载 |

首次运行约 5–10 分钟（下载 Gradle 与依赖）。若失败，常见原因：

- **依赖下载超时**：`settings.gradle` 已配置阿里云/腾讯镜像，GitHub runner 上通常可用；
  仍失败可在仓库 Settings → Actions → General 里重跑。
- **SDK license 未接受**：工作流已含 `yes | sdkmanager --licenses`，一般不会触发。

CI 通过后，在 README 顶部加状态徽章（把 `<user>` 换成你的用户名）：

```markdown
![Android CI](https://github.com/<user>/AIDetectorLab/actions/workflows/android-ci.yml/badge.svg)
```

---

## 第 7 步：生成正式签名并发布 v1.4.0

> 仓库当前 `release` 构建复用 debug 签名，只为"开箱即可安装"。正式开源发布请改用
> 你自己的密钥（**绝对不要提交进仓库**）。

### 7.1 生成 keystore（只做一次，务必备份）

```bash
keytool -genkeypair -v \
  -keystore aidetector-release.jks \
  -alias aidetector \
  -keyalg RSA -keysize 4096 -validity 10000 \
  -dname "CN=AIDetectorLab, OU=OSS, O=AIDetectorLab, L=Beijing, ST=Beijing, C=CN"
```

### 7.2 让 Gradle 从环境变量读取（可选改造）

把 `app/build.gradle` 的 `signingConfigs` 改为：

```gradle
signingConfigs {
    release {
        def ks = System.getenv("AIDETECTOR_KEYSTORE")
        if (ks != null) {
            storeFile file(ks)
            storePassword System.getenv("AIDETECTOR_STORE_PASSWORD")
            keyAlias System.getenv("AIDETECTOR_KEY_ALIAS") ?: "aidetector"
            keyPassword System.getenv("AIDETECTOR_KEY_PASSWORD")
        }
    }
}
buildTypes {
    release {
        signingConfig System.getenv("AIDETECTOR_KEYSTORE") != null
            ? signingConfigs.release : signingConfigs.debug
        minifyEnabled false
    }
}
```

本机构建：

```bash
export AIDETECTOR_KEYSTORE=$PWD/aidetector-release.jks
export AIDETECTOR_STORE_PASSWORD='你的密码'
export AIDETECTOR_KEY_PASSWORD='你的密码'
./gradlew :app:assembleRelease
```

### 7.3 在 GitHub Actions 中使用密钥（可选）

`Settings → Secrets and variables → Actions` 新增：

| Secret | 值 |
| --- | --- |
| `KEYSTORE_BASE64` | `base64 -w0 aidetector-release.jks` 的输出 |
| `KEYSTORE_PASSWORD` | store 密码 |
| `KEY_ALIAS` | `aidetector` |
| `KEY_PASSWORD` | key 密码 |

并在 `.github/workflows/release.yml` 的构建步骤前插入解码步骤：

```yaml
      - name: Decode keystore
        if: ${{ secrets.KEYSTORE_BASE64 != '' }}
        run: echo "${{ secrets.KEYSTORE_BASE64 }}" | base64 -d > $RUNNER_TEMP/release.jks
```

（同时给构建步骤加上对应的 `env:`。）若不配置，Release 工作流会产出 debug 签名的 APK，
仅供测试，README 中请注明。

### 7.4 本地验收（发布前最后一步）

```bash
./gradlew :app:assembleRelease
APK=app/build/outputs/apk/release/app-release.apk
unzip -l "$APK" | grep -E '\.pth|\.onnx|\.tflite' && echo "!! APK 含模型文件" || echo "OK: 无模型文件"
$ANDROID_HOME/build-tools/34.0.0/apksigner verify --print-certs "$APK"
```

真机（arm64，Android 8.0+）走一遍：安装 → 下载模型（约 1.2 GB / 3.3 GB）→ SHA-256 校验
→ 图片推理 → 视频推理（VINA）→ 升级安装旧版本确认模型保留。

### 7.5 打标签并发布

```bash
git tag -a v1.4.0 -m "AIDetectorLab v1.4.0: VINA 视频检测"
git push origin v1.4.0
```

推送 tag 后 `Release APK` 工作流会构建并把 APK 附到 Release 草稿。
到 **Releases** 页面检查并编辑发布说明（建议直接从 `CHANGELOG.md` 对应版本复制），
重点写清：

- 支持设备：**arm64-v8a，Android 8.0+**；
- **APK 不含模型**，首次使用需在应用内下载；
- 模型链接与 SHA-256（见 `docs/MODEL_LINKS.md`）；
- 已知限制（见 README「已知限制」）。

---

## 第 8 步：模型权重的分发策略（不要提交进仓库）

本项目刻意**不**把权重纳入版本控制，原因：单文件 1.2–3.3 GB，Git 历史会不可逆膨胀，
且 VINA 权重许可未明。

正确做法（仓库已实现）：

1. 链接集中在 `app/src/main/java/com/aidetector/lab/model/ModelCatalog.java`；
2. Hugging Face 走 **hf-mirror.com** 镜像，GitHub 引用一律主站 `github.com`；
3. 每个模型固定 `sizeBytes` + `sha256`，下载后强制校验，不一致拒绝使用；
4. README / `docs/MODEL_LINKS.md` 写明来源、体积、哈希与许可状态。

若模型作者更新权重，只需改 `ModelCatalog.java` 一处（URL、体积、哈希），
再在 `CHANGELOG.md` 记录。

---

## 第 9 步：日常维护流程

1. **版本号**：`versionCode` 每次发布 +1（不可回退），`versionName` 按语义化版本；
2. **CHANGELOG**：每次合并面向用户的改动就补一条（Added / Changed / Fixed / Removed）；
3. **Issue**：用模板收集（已在 `.github/ISSUE_TEMPLATE/`），打 `bug` / `enhancement` /
   `question` 标签；安全问题转到私密披露；
4. **PR**：检查清单在 `.github/PULL_REQUEST_TEMPLATE.md`，触及推理必须附对拍数字；
5. **依赖升级**：Dependabot 提 PR 后，重点回归 `tools/parity` 的对拍差值；
6. **发版**：更新 CHANGELOG → 改 `versionCode/versionName` → 打 tag → 等 Release 工作流。

---

## 第 10 步：合规与免责（务必保留在 README）

- 本项目与 OmniAID、VINA、Meta DINOv3、OpenAI CLIP 的作者无隶属关系，未获背书；
- VINA 权重上游未声明许可证，商用/上架前须取得作者授权；
- 检测结果仅供研究与辅助判断，**不构成法律证据或平台处罚依据**；
- 不上传用户图像/视频：所有推理在设备本地完成，应用只访问网络下载模型。

遇到 DMCA 或作者异议时：先下架相关链接（改 `ModelCatalog.java` 并发布补丁版本），
与对方沟通后再决定是否恢复。代码本身是独立实现，但仍应尊重上游意愿。

---

## 附录 A：命令速查

```bash
# 构建
./gradlew :app:assembleDebug
./gradlew :app:assembleRelease

# 校验产物
unzip -l app/build/outputs/apk/release/app-release.apk | grep -E '\.pth|\.onnx|\.tflite' || echo clean
$ANDROID_HOME/build-tools/34.0.0/apksigner verify app/build/outputs/apk/release/app-release.apk

# 安装到设备
adb install -r app/build/outputs/apk/release/app-release.apk

# 查看日志
adb logcat -s AIDetectorLab

# 桌面对拍（数值回归）
cd tools/parity && cat README.md

# 发布
git tag -a v1.4.0 -m "v1.4.0" && git push origin v1.4.0
```

## 附录 B：发布检查表

```
[ ] 第 0 步安全检查全部通过（无权重/密钥/构建产物/绝对路径）
[ ] LICENSE 与 THIRD_PARTY_NOTICES 已确认
[ ] git status 干净，首次提交完成
[ ] GitHub 仓库为 Public，默认分支 main
[ ] About 描述 + topics 已填
[ ] Actions 权限为 Read and write
[ ] CI（Android CI）绿色
[ ] 正式 keystore 已生成并离线备份
[ ] Release APK 通过 apksigner 校验，且不含模型文件
[ ] arm64 真机完成 安装→下载→校验→图片推理→视频推理→覆盖升级 全链路
[ ] CHANGELOG 与 README 的版本号一致
[ ] Release 说明包含：支持设备、模型下载说明、已知限制、许可提示
[ ] 已开启私密漏洞披露与 Dependabot
```
