# 機器人與邊緣 AI 作品集

我的專題涵蓋 ROS 2 機器人系統整合、嵌入式視覺模型部署，以及 FPGA 推論加速。

| 專題 | 成果與重點 | 展示 |
| --- | --- | --- |
| **ROS 2／Unity 移動機器人與 WildBot** | 帶隊參與 WildBot，進行實機整合與測試。Group 3 課程期末展示記錄三項任務完成、測試 100 分。 | [系統與任務說明](wildbot.md) · [原始碼](projects/wildbot-ros2/README.md) · [Group 3 期末展示影片](https://www.youtube.com/watch?v=JSNcTpImv3o) |
| **Raspberry Pi 5＋Hailo-8 邊緣唇語辨識** | 部署八類中文唇語辨識，實作 INT8 量化、ARM NEON 前處理及解碼與推論並行。模型輸入元素減少 **83.3%**。 | [架構與實作說明](edge-lip-reading.md) · [原始碼](projects/edge-lip-reading/README.md) |
| **FPGA 語音辨識加速** | 在 Nexys A7-100T 實作 4×4 脈動陣列。專題紀錄的測試延遲由 1,056,574 ms 降至 21,333 ms，約 **49 倍加速**。 | [加速器與量測說明](fpga-speech-acceleration.md) · [原始碼](projects/aaml-fpga/README.md) · [公開專題程式碼](https://github.com/paul33931029/AAML-2025-Project) |

三項專題分別展示如何把感知結果接到機器人的動作、把模型部署到邊緣裝置，以及把推論的主要運算移到專用硬體。
