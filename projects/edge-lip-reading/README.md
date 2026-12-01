# 邊緣唇語辨識｜原始碼摘錄

[專題架構與實作說明](../../edge-lip-reading.md)

這份摘錄展示 Raspberry Pi 5 上的資料路徑。程式將影片解碼為灰階影格，整理為 INT8 模型的輸入張量，再透過 PCIe 送入 Hailo-8 辨識八種中文詞。`source/` 內沿用專題交付包的路徑與檔案內容。

| 環節 | 原始檔 | 實作 |
| --- | --- | --- |
| 影片解碼 | [fast_decode.cpp](source/pi5_hailo_kit/pi5_hailo_rework/runner/fast_decode.cpp) · [video_decode.cpp](source/pi5_hailo_kit/shared/core/src/video_decode.cpp) | 使用 FFmpeg 解碼並產生灰階影格。 |
| 模型輸入 | [preprocessing.cpp](source/pi5_hailo_kit/shared/core/src/preprocessing.cpp) · [input_shape.hpp](source/pi5_hailo_kit/shared/core/src/input_shape.hpp) | 用 ARM NEON 將多幀灰階影像整理為輸入張量。 |
| 排程與傳輸 | [native.cpp](source/pi5_hailo_kit/pi5_hailo_rework/runner/native.cpp) · [raw_device.hpp](source/pi5_hailo_kit/pi5_hailo_rework/runner/raw_device.hpp) · [device.hpp](source/pi5_hailo_kit/pi5_hailo_rework/runner/device.hpp) | 讓解碼與同步推論重疊，並重用 HailoRT 的輸入與輸出緩衝區。 |
| 模型部署 | [compile_hef.py](source/pi5_hailo_kit/pi5_hailo_rework/model/compile_hef.py) · [fold_offset.py](source/pi5_hailo_kit/pi5_hailo_rework/model/fold_offset.py) | 檢查量化校準輸入、編譯模型及整合分類分數的修正係數。 |

完整建置需 Linux ARM64、HailoRT、OpenCV 與 FFmpeg，以及原專題的其餘標頭與建置設定。模型編譯需 Hailo Dataflow Compiler、NumPy、浮點模型與校準資料。完整推論還需要已編譯模型與素材，可沿著上述來源檔了解各段實作。
