# 中文盲文 OCR MVP：模块拆分与里程碑（场景 A / CLI）

更新时间：2026-02-05  
对应 PRD：`codex/01-中文盲文OCR/PRD-MVP.md`

---

## 0. 原则

- **先跑通端到端**：哪怕效果一般，也要完整输出“中间结果 + 候选 + 置信度”，便于迭代。
- **优先复用开源轮子**：能直接用就不重写；必须重写时也要保持接口可替换。
- **可解释优先**：每个阶段都能导出可视化与结构化信息，方便定位问题。

---

## 1. 里程碑（Milestones）

### M0（0.5 天）：工程脚手架与 CLI
交付：
- `recognize` 子命令（单图/批量）+ 参数解析
- 标准化输出目录结构（txt/json/debug）

验收：
- 对任意图片能跑到输出（哪怕内容为空），不会崩溃；失败会记录原因并继续批处理。

### M1（1 天）：输入/输出协议（JSON Schema 级别）
交付：
- `result.json` 字段稳定（meta/image/lines/candidates/warnings）
- `result.txt` 输出最佳候选文本

验收：
- 输出 JSON 可被后续 UI/校对工具直接消费（字段不随意变更）。

### M2（1 天）：预处理（最小可行）
交付：
- 灰度化 + 光照校正 + 纹理增强（可切换开关/参数）
- `debug/` 输出预处理图

验收：
- 同一张图在不同参数下能对比效果；日志记录参数。

### M3（1–2 天）：点检测 baseline（经典方法）
交付：
- 生成 `dots.json`（x/y/score）
- `debug/` 叠加可视化（点覆盖在原图）

验收：
- 在合成样例上 dot 检测召回率可接受（后续真实数据再调）。

### M4（2–3 天）：栅格恢复与 cell 构造
交付：
- 从 dots 估计行/列间距与网格
- 输出 `cells`（bits/confidence/bbox）
- 对异常区域输出 warnings

验收：
- 合成样例上 cell bits 可还原；真实图上至少能得到“近似网格 + 可视化”。

### M5（1 天）：解码接入（liblouis 优先 + 降级策略）
交付：
- 输出盲文 Unicode（逐 cell/逐行）
- 若 liblouis 可用：输出拼音/符号序列（逐行）
- 若不可用：明确降级并输出可复现的中间结果

验收：
- 解码模块可独立单测（输入 cell bits → 输出字符串）。

### M6（0.5–1 天）：拼音→汉字候选（Pinyin2Hanzi）
交付：
- top‑k 候选与 score
- `result.txt` = top‑1

验收：
- 输入一段拼音能稳定生成候选（与视觉模块解耦）。

### M7（0.5 天）：置信度聚合与告警
交付：
- dot/cell/text 三层置信度计算
- 低置信度行/区域自动告警

验收：
- JSON 中置信度字段齐全；阈值可配置。

### M8（0.5–1 天）：Debug 可视化与定位
交付：
- 预处理、dot、grid、cell bbox overlay
- 行级坐标映射（点击/定位的基础数据：bbox）

验收：
- 任何一行的候选都能回溯到原图区域（至少 bbox）。

### M9（可选，0.5 天）：CER 评测脚本
交付：
- `--gt-text` 输入时输出 CER/WER

验收：
- 能在你提供的 GT 文本上跑通并出报告（json/console）。

---

## 2. 模块拆分（代码层）

建议目录（可按实现微调）：
- `mvp/braille_ocr/cli.py`：命令行入口
- `mvp/braille_ocr/pipeline/preprocess.py`
- `mvp/braille_ocr/pipeline/dots.py`
- `mvp/braille_ocr/pipeline/grid.py`
- `mvp/braille_ocr/pipeline/decode.py`
- `mvp/braille_ocr/pipeline/hanzi.py`
- `mvp/braille_ocr/io.py`：输入/输出协议（JSON/TXT/Debug）
- `mvp/braille_ocr/eval.py`：CER/WER（可选）

每个模块要求：
- 输入输出为纯数据结构（dict/dataclass），方便单测与替换
- 禁止在模块内写文件（统一由 `io.py` 控制）

---

## 3. 你需要准备/下载的东西（用于后续快速落地与验证）

### 3.1 推荐先下载（开源代码/数据）
- OpticalBrailleRecognition：[antony-jr/OpticalBrailleRecognition](https://github.com/antony-jr/OpticalBrailleRecognition)
- AngelinaReader：[IlyaOvodov/AngelinaReader](https://github.com/IlyaOvodov/AngelinaReader)
- liblouis：[liblouis/liblouis](https://github.com/liblouis/liblouis)
- Pinyin2Hanzi：[letiantian/Pinyin2Hanzi](https://github.com/letiantian/Pinyin2Hanzi)
- （可选）DSBI：[yeluo1994/DSBI](https://github.com/yeluo1994/DSBI)
- （可选）AngelinaDataset：[IlyaOvodov/AngelinaDataset](https://github.com/IlyaOvodov/AngelinaDataset)

### 3.2 你一旦拿到真实数据，请优先给我这些
- 每张图片：原图（尽量保留原始分辨率）
- 对应 GT：按“整页/逐行”都行（UTF‑8 文本）
- 若有：拍摄条件信息（是否闪光、角度、纸张年代/破损类型）

