## 这个 PR 做了什么

<!-- 一两句话说明动机与改动 -->

## 改动类型

- [ ] 修复 bug
- [ ] 新功能
- [ ] 性能优化
- [ ] 重构 / 清理
- [ ] 文档

## 验证方式

<!-- 命令、对拍数字、截图、真机结果，任选适用项 -->

```bash
./gradlew :app:assembleDebug
```

## 对拍结果（仅触及推理时填写）

| 模型 | 官方 | 本 PR | 差值 |
| --- | --- | --- | --- |
| VINA | | | |
| OmniAID | | | |

## 检查清单

- [ ] 未提交模型权重、keystore、`local.properties`、构建产物
- [ ] `ml` 包未引入 `android.*` 依赖
- [ ] 下载链接仍集中在 `ModelCatalog.java`
- [ ] 已更新 CHANGELOG（面向用户的改动）
- [ ] CI 通过
