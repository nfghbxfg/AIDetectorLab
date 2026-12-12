# 更新日志

本项目版本号遵循语义化版本（MAJOR.MINOR.PATCH）：
破坏性变更升 MAJOR，新功能升 MINOR，修复与优化升 PATCH。Android `versionCode` 逐版递增。

## [1.4.0] - 2026-12-12

### 新增
- VINA 模式支持导入视频，按官方 `test.py` 口径做视频级 AI 检测：
  均匀抽帧 → 逐帧前向 → **帧级 logit 时间维均值** → sigmoid 判定。
- 两级采样：首轮均匀 4 帧；`P(AI) ≥ 0.35`（不确定带或已判 AI）时对最可疑的两帧
  前后各补 1 帧复核，最多 8 帧（与官方默认 `select_frame_nums=8` 一致）。
- 结果界面展示每帧"时间 · P(AI) · logit"列表与采样说明。

### 变更
- `versionCode 5`。

## [1.3.0] - 2026-12-12

### 变更
- 模型状态刷新合并为单次文件 `stat` + 单次 SharedPreferences 读取。
- CLIP embedding 复用前向缓冲，每次推理减少约 7 MB 临时分配。

### 移除
- 未使用的公共 API：`Engine.describe`、`Detection.verdict`、`PthArchive.getPrefix/fileSize`、
  `ModelDownloader.isCancelled`；`ImageOps` 只写不读的参数。

### 修复
- 无（版本升级与模型保留机制在 README「升级安装与模型保留」中说明）。

## [1.2.0] - 2026-12-12

### 新增
- OmniAID 检测结果展示每个路由专家的**语义方向**（人物/动物/物体/场景/动漫）与
  其关注的伪造类型；Artifact 专家标注为"低级生成器指纹，始终参与判定"。
  映射依据官方训练代码 `domain2label`。

### 变更
- 热点算子（LayerNorm/Softmax/GELU/残差/RoPE）改用模型实例持有的复用缓冲，
  每次推理减少约 350 MB 临时数组分配。

### 修复
- scratch 写回按数组全长写导致原生内存越界（`malloc(): invalid size`）。
- RoPE 快照读取起点错误导致 patch 行错位 5 行。

## [1.1.0] - 2026-12-12

### 变更
- elementwise 算子全部改为批量 JNI 拷贝，OmniAID 推理 49 s → 8 s（约 5.9×），
  数值位级不变。
- 会话内复用已打开的模型句柄，文件删除/替换后自动失效。
- "暂停下载"即时断开连接；`versionCode 2`。

### 修复
- `.pth` 压缩条目按未压缩大小分配缓冲区（潜伏越界读）。
- Activity 销毁后弹对话框导致 `BadTokenException`。
- 3 GB 级下载/校验任务持有 Activity 引用（内存泄漏）。
- 推理/下载随 Activity 销毁被中断（改为进程级串行执行器）。

## [1.0.0] - 2026-12-11

### 新增
- 首个版本：OmniAID-Mirage 与 VINA 两个独立模式，直接解析官方 `.pth` 权重在设备上推理。
- 模型下载（HF 镜像）、断点续传、SHA-256 校验、失败重试与回退提示。
- 桌面数值对拍工具（`tools/parity`）。
