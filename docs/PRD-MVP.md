# MVP PRD：中文盲文 OCR 识别与转换（场景 A / CLI / 单张照片）

状态：Draft  
作者：Codex（根据现有调研/技术方案整理）  
更新时间：2026-02-05  

---

## 1. 背景与目标

盲文古籍与盲校作业常为“仅靠压印凸点、没有墨迹”的纸面内容。传统扫描/通用 OCR 难以识别，当前主要依靠志愿者/老师手工触读与录入，成本高且易错。

**MVP 目标（场景 A）**：输入一张古旧盲文书页照片，输出**可读的汉字文本**；同时输出**可校对的中间结果**（盲文 cell/盲文 Unicode/拼音候选等）与**置信度**，降低“错而不自知”的风险。

---

## 2. MVP 定义（你已确认的选择）

- 主场景：**场景 A（古籍抢救队 / 静态高精度）**
- 形态：**CLI 批处理工具**
- 输入：**单张照片**（先不做多角度连拍/光度立体）
- 输出：最简单可用方案，但**必须包含：**
  - 盲文/拼音等可校对中间结果
  - 汉字 **top‑k 候选**与**置信度/评分**
- 开源复用：允许直接复用开源框架/代码/数据集（许可证都可接受）
- 性能：单页处理**不超过 10 分钟**即可（更快更好）
- 部署：不要求纯离线；允许本地保存与持续改进

---

## 3. 用户与使用场景

### 3.1 目标用户
- 古籍整理志愿者：需要批量把照片转为可读文本，并能快速发现/定位错误。
- 项目研发人员：需要可复现的评测与调参入口。

### 3.2 典型任务（User Stories）
1. 我有一张盲文古籍照片，想快速得到汉字文本并导出。
2. 我怀疑某行识别有误，希望看到该行的盲文 cell/拼音候选，并定位到原图位置。
3. 我有一批图片，想批量跑完并生成统一格式的 JSON 结果，便于后续做 UI 或人工校对工具。

---

## 4. MVP 用户流程（CLI）

1. 用户执行命令，输入图片路径与输出目录
2. 工具完成：预处理 → 点检测 → 栅格恢复 → cell 解码 → 拼音/汉字候选生成
3. 输出：
   - `result.txt`：最佳汉字文本
   - `result.json`：结构化全量结果（含中间结果、置信度、坐标）
   - `debug/`：可视化与中间图（可选开关）

---

## 5. 功能需求（FR）

### FR-1 输入与批处理
- 支持输入：`jpg/png/webp/tiff`（至少 jpg/png）
- 支持单文件与目录批处理：
  - `--image <path>`：单张
  - `--input-dir <dir>`：批量（递归可选）
- 可选：`--glob` 过滤（如 `*.jpg`）

### FR-2 预处理（最小可行）
目标：让压印凸点纹理更稳定可见，为点检测提供更干净的输入。

MVP 必须包含：
- 灰度化
- 光照校正/局部对比度增强（Retinex/同态滤波/CLAHE 选其一）
- 去噪与小尺度纹理增强（DoG/LoG/top-hat 选其一）

MVP 可选（按效果再加）：
- 自动页面裁切与透视矫正（检测四边形）
- 去弯曲（dewarp）与背景建模（古籍增强，非 MVP 必需）

### FR-3 盲文点（dot）检测
输出：点中心坐标 `(x, y)`、置信度 `score`、可选半径/面积。

MVP 策略：
- 优先采用**经典图像处理基线**（快速跑通、可解释、便于调参）
- 预留接口替换为轻量学习模型（后续用 DotNeuralNet 等）

### FR-4 栅格恢复（cell grouping）
目标：从散点恢复盲文行列网格，构造 cell（2 列 × 3 行点位）并输出 6‑bit 点阵。

MVP 必须包含：
- 行/列间距估计（基于点的投影峰值/聚类）
- 点到网格的分配（最近邻/阈值 + 一致性约束）
- cell 级输出：`bits`（0–63）、`cell_confidence`、`bbox`（在原图坐标）

MVP 必须有异常检测：
- 局部间距异常、缺点/多点、无法构造 cell 时，标记 `cell_confidence` 降低并输出告警信息到 JSON。

### FR-5 盲文解码（cell → 拼音/符号序列）
目标：把 6‑bit cell 序列转换为**可校对**的盲文/拼音/符号结果。

MVP 要求（按优先级）：
1. 输出 **盲文 Unicode**（逐 cell），用于人工复核与定位
2. 输出 **拼音/符号序列**（允许阶段性不完美，但需可用）

实现策略：
- **优先复用 liblouis**（含中文表），减少自研规则风险。
- 若 liblouis 环境不可用：MVP 允许先降级为“盲文 Unicode + cell 6‑bit 序列”输出，但需要在 README 明确说明与安装步骤。

### FR-6 候选生成（拼音/符号 → 汉字）
目标：把拼音序列转为可读汉字，并提供 top‑k 候选与评分。

MVP 方案（优先低工程量）：
- 先接入 **Pinyin2Hanzi** 生成 top‑k 候选（每行/整页两种模式择一）
- 输出：
  - `candidates[0].text` 作为默认结果
  - `candidates[i].score` 与置信度解释字段（来源：语言模型分数/路径分数）

### FR-7 置信度（Confidence）
MVP 必须输出三层置信度：
- `dot_score`：点检测置信度（来自 blob 响应/分类器输出）
- `cell_confidence`：cell 级置信度（由点置信度 + 栅格一致性综合）
- `text_confidence`：文本级置信度（由 cell_confidence 聚合 + 候选 score 归一化）

并在 JSON 中输出 `warnings[]`：
- 低置信度行/段落
- 栅格异常区域（建议人工重点校对）

### FR-8 输出与导出
MVP 输出文件（每张图一个子目录或同名前缀）：
- `result.txt`：最佳汉字文本（UTF‑8）
- `result.json`：结构化结果（UTF‑8）
- `intermediate.txt`（可选）：盲文 Unicode / 拼音中间结果
- `debug/*.png`（可选）：预处理图、点叠加图、栅格叠加图、cell bbox 可视化

JSON 最小字段（建议）：
```json
{
  "meta": { "version": "0.1.0", "runtime_ms": 0 },
  "image": { "path": "xxx.jpg", "width": 0, "height": 0 },
  "lines": [
    {
      "cells": [{"bits": 0, "confidence": 0.0, "bbox": [0,0,0,0]}],
      "braille_unicode": "⠿⠿…",
      "pinyin": "ni hao …",
      "candidates": [{"text": "你好…", "score": 0.0}],
      "text_confidence": 0.0,
      "warnings": []
    }
  ],
  "warnings": []
}
```

### FR-9 调试与可解释性
- `--debug` 开关：保存关键中间图与 overlay
- `--dump-intermediate`：导出点列表、网格参数、cell 序列，便于复现问题

### FR-10 评测（可选，但建议 MVP 就预留接口）
- 若用户提供 `--gt-text <file>`：输出 CER/WER（整页）
- 若未来提供点级 GT：输出 dot‑F1（非 MVP 必需）

---

## 6. 非功能需求（NFR）

### NFR-1 性能
- 单页处理时间 ≤ 10 分钟（默认 CPU 即可）
- 支持批处理不中断：单张失败不影响后续（记录错误到 `failures.jsonl`）

### NFR-2 可复现与可追溯
- JSON 中记录：版本号、关键参数、依赖版本、耗时、随机种子（如有）

### NFR-3 可扩展
必须保持模块化，便于替换：
- 点检测：经典方法 → 轻量学习模型
- 解码：liblouis → 其它引擎/表
- 汉字生成：Pinyin2Hanzi → Rime/更强 LM

### NFR-4 合规与许可证
- 复用开源代码需保留 LICENSE 与来源说明（建议统一放 `third_party/`）

---

## 7. 技术架构与选型（不重复造轮子）

### 7.1 总体架构
```
Image
  -> preprocess (illumination / enhance)
  -> dot_detect (centers + score)
  -> grid_recover (rows/cols/cells + confidence)
  -> decode (cells -> braille unicode / pinyin)
  -> hanzi_candidates (pinyin -> top-k hanzi)
  -> export (txt/json/debug)
```

### 7.2 复用/参考的开源轮子（建议你提前下载）
- OpticalBrailleRecognition（OpenCV 基线管线，MVP 对照）：[antony-jr/OpticalBrailleRecognition](https://github.com/antony-jr/OpticalBrailleRecognition)
- AngelinaReader（端到端工程参考 + 光照经验）：[IlyaOvodov/AngelinaReader](https://github.com/IlyaOvodov/AngelinaReader)
- DotNeuralNet（点检测网络与训练范式，迭代用）：[snoop2head/DotNeuralNet](https://github.com/snoop2head/DotNeuralNet)
- liblouis（盲文翻译/回译引擎，含中文表）：[liblouis/liblouis](https://github.com/liblouis/liblouis)
- Pinyin2Hanzi（拼音→汉字候选，低工程量）：[letiantian/Pinyin2Hanzi](https://github.com/letiantian/Pinyin2Hanzi)
- DSBI 数据集（双面盲文、点检测基准）：[yeluo1994/DSBI](https://github.com/yeluo1994/DSBI)
- AngelinaDataset（更贴近真实拍摄的图片）：[IlyaOvodov/AngelinaDataset](https://github.com/IlyaOvodov/AngelinaDataset)

> 说明：MVP 会优先落地“经典方法 + liblouis + Pinyin2Hanzi”的最短路径；当你拿到真实数据后，再决定是否引入 DotNeuralNet 训练/微调。

### 7.3 技术栈建议
- 语言：Python（便于快速迭代、复用研究代码）
- 关键依赖（MVP 建议）：
  - `opencv-python`（图像处理/检测）
  - `numpy`（数组计算）
  - `python-louis` 或系统 `liblouis`（解码）
  - （可选）直接 vendoring Pinyin2Hanzi 源码以降低安装不确定性

---

## 8. 数据与评测计划（等你拿到数据即可启动）

### 8.1 最小数据需求（MVP 验收用）
- 古籍照片：≥ 10 页（越多越好，覆盖发黄/霉斑/褶皱/浅压印）
- 每页对应 GT：人工整理的“正确汉字文本”（允许先按行）

### 8.2 标注与反馈闭环
- 先只做文本 GT（用于 CER），不做点级标注
- 把低置信度行自动汇总，优先人工校对与回流（主动学习式迭代）

---

## 9. 风险与对策

1. **古籍域差异极大**：MVP 先可解释基线 + 强先验栅格约束；后续再引入合成数据与学习模型。  
2. **解码规则复杂**：优先 liblouis；必要时把“拼音中间结果”定义为可用的最小粒度（逐行 token），并保持可替换。  
3. **错误不可见**：强制输出置信度/告警与可视化 overlay，默认引导“人机协同校对”。  

---

## 10. MVP 交付物

1. CLI 工具源码（含模块化管线）
2. 示例命令与说明文档
3. 输出格式定义（JSON schema 或字段说明）
4. （可选）评测脚本：输入 GT 文本计算 CER

