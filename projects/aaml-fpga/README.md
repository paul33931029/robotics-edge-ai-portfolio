# AAML FPGA 語音辨識加速 RTL

這是國立陽明交通大學「機器學習加速器架構」期末小組專題的部分 Verilog 原始碼。小組在 Nexys A7-100T FPGA 的 CFU-Playground 環境中，以 4×4 脈動陣列加速 Wav2Letter 語音辨識模型。小組專題與作者資訊見[原始小組儲存庫](https://github.com/paul33931029/AAML-2025-Project)，王永祥的分工與測試紀錄見[作品說明](../../fpga-speech-acceleration.md)。

| 檔案 | 功能 |
| --- | --- |
| [`PE.v`](PE.v) | 有號 INT8 乘加運算與累加結果輸出。 |
| [`systolic_array.v`](systolic_array.v) | 4×4 陣列的控制、矩陣讀取與結果寫回。 |
| [`TPU.v`](TPU.v) | 陣列的頂層介面，連接控制訊號和矩陣緩衝區訊號。 |

`TPU.v` 引入 `systolic_array.v`，後者引入 `PE.v`。板上整合另外使用小組儲存庫的 `cfu.v`、課程提供的 FPGA BRAM 緩衝模組，以及 CFU-Playground 的韌體與 FPGA 工具鏈。完整建置與評測請依小組儲存庫和課程文件的版本配置。

- [NYCU CAS-Lab 期末專題模板](https://github.com/nycu-caslab/AAML-2025-Project)
- [NYCU CAS-Lab 期末專題說明](https://nycu-caslab.github.io/AAML2025/project/final_project.html)
- [NYCU CAS-Lab Lab 5 BRAM 緩衝模組與整合說明](https://nycu-caslab.github.io/AAML2025/labs/lab_5.html#intergration-and-verification-20)
- [Google CFU-Playground 上游](https://github.com/google/CFU-Playground)
