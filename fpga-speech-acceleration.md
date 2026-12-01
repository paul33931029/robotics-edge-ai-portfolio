# FPGA 語音辨識加速

[回作品集首頁](README.md) · [原始碼](projects/aaml-fpga/README.md)

原始碼目錄包含脈動陣列、運算元件與 TPU 頂層 Verilog，建置與執行依賴列在目錄說明。

國立陽明交通大學「機器學習加速器架構」期末小組專題。使用 Nexys A7-100T FPGA 與 CFU-Playground，加速剪枝與量化後的 Wav2Letter 自動語音辨識模型。

## 硬體架構與我的實作

- 以 Verilog 建置 **4×4 脈動陣列**，把模型卷積的矩陣運算交給硬體執行。
- 負責動態分塊緩衝、迴圈展開與稀疏零值跳過，減少重複運算與資料傳輸。
- 將分塊規模由 **128×128** 擴至 **256×256**，增加每次分塊處理的資料量。

## 專題測試

| 指標 | 專題紀錄 |
| --- | --- |
| 測試延遲 | 1,056,574 ms → 21,333 ms |
| 相對加速 | 約 49 倍 |
| 語音辨識評分 | 72.22%，評分方式為 1 減詞錯誤率（WER） |

[公開小組專題程式碼](https://github.com/paul33931029/AAML-2025-Project) · [陽明交大課程題目與評測方式](https://nycu-caslab.github.io/AAML2025/project/final_project.html)
