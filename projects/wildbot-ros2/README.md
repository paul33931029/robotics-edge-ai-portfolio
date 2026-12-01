# WildBot｜ROS 2 移動機器人團隊專題

本目錄收錄機器導航與探索課程團隊專題中，與 WildBot 備賽相關的任務控制器、設定及啟動檔。我在 WildBot 參賽隊伍擔任隊長。[完整案例與期末展示影片](../../wildbot.md)

| 檔案 | 內容 |
| --- | --- |
| [`final_task_controller.py`](final_task_controller.py) | 串接 Nav2 導航、視覺伺服與機械臂動作的狀態機，涵蓋玩偶取回、跨橋取放與開門三項模擬任務。 |
| [`final_tasks.yaml`](final_tasks.yaml) | 各任務使用的目標標籤、路徑點、距離閾值及動作序列參數。 |
| [`final_task.launch.py`](final_task.launch.py) | 在原 ROS 2 工作區選擇單一任務或連續任務，並載入參數。 |

## 執行環境

這些節錄需放回原課程的 PROS ROS 2 工作區，並以該工作區已註冊的 `final_task_controller` 入口點啟動。依賴包含 `rclpy`、`launch_ros`、Nav2／AMCL、PROS 的 `pros_car_py` 與 `action_interface`，以及提供 `/yolo/target_info` 的 YOLO 感知節點。模擬環境為 Unity／PROS Twin，機械臂動作透過 `ArmGoal` 介面執行。

課程工作空間和 PROS 平台由各原作者維護。這些檔案以團隊專題節錄呈現，搭配上方的案例說明閱讀。
