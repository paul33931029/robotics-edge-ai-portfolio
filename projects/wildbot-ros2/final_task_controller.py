import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import rclpy
from action_interface.action import ArmGoal
from rclpy.action import ActionClient
from std_msgs.msg import String

from pros_car_py.data_processor import DataProcessor
from pros_car_py.nav_processing import Nav2Processing
from pros_car_py.nav2_utils import get_yaw_from_quaternion
from pros_car_py.ros_communicator import RosCommunicator


@dataclass
class TargetInfo:
    found: bool
    distance_m: float
    delta_x_px: float


@dataclass
class Task1TargetObservation:
    distance_m: float
    delta_x_px: float
    stamp_s: float


class FinalTaskController(RosCommunicator):
    """High-level final-project state machine.

    This node intentionally keeps navigation coarse and uses vision/depth for the
    last meters. It publishes the same wheel topics as robot_control, so run only
    one active driver at a time.
    """

    TASK1_TARGET_SMOOTHING_ALPHA = 0.45
    TASK1_OBSTACLE_STOP_DISTANCE_M = 0.42

    def __init__(self):
        super().__init__()
        self.data_processor = DataProcessor(self)
        self.nav_processing = Nav2Processing(self, self.data_processor)
        self.arm_client = ActionClient(self, ArmGoal, "arm_action_server")
        self.state_pub = self.create_publisher(String, "/final_project/state", 10)

        self.declare_parameter("task", "task1")
        self.declare_parameter("start_x", 0.0)
        self.declare_parameter("start_y", 0.0)
        self.declare_parameter("use_start_pose_param", False)
        self.declare_parameter("recovery_enabled", True)
        self.declare_parameter("bear_label", "bear")
        self.declare_parameter("door_label", "door")
        self.declare_parameter("knob_label", "knob")
        self.declare_parameter("bridge_label", "bridge")
        self.declare_parameter("observe_seconds", 5.0)
        self.declare_parameter("align_deadband_px", 80.0)
        self.declare_parameter("approach_stop_distance_m", 0.55)
        self.declare_parameter("door_stop_distance_m", 0.8)
        self.declare_parameter("knob_stop_distance_m", 0.45)
        self.declare_parameter("bridge_cross_seconds", 8.0)
        self.declare_parameter("clear_push_seconds", 3.0)
        self.declare_parameter("nav_goal_republish_sec", 1.0)
        self.declare_parameter("pickup_arm_mode", "catch2")
        self.declare_parameter("unlock_arm_mode", "forward")
        self.declare_parameter("final_sequence", "task2,task1,task3")
        self.declare_parameter("chain_setup_enabled", True)
        self.declare_parameter("chain_setup_before_tasks", "task1,task3")
        self.declare_parameter("chain_setup_use_task2_pre_entry", True)
        self.declare_parameter("chain_setup_goal_x", 0.0)
        self.declare_parameter("chain_setup_goal_y", 0.0)
        self.declare_parameter("chain_setup_goal_tolerance_m", 0.20)
        self.declare_parameter("chain_setup_forward_action", "FORWARD_SLOW")
        self.declare_parameter("chain_setup_forward_seconds", 2.0)
        self.declare_parameter("chain_skip_task1_pre_search", True)
        self.declare_parameter("chain_skip_task3_pre_nav", True)

        self.declare_parameter("task1_detect_depth_m", 1.5)
        self.declare_parameter("task1_search_lock_depth_m", 1.8)
        self.declare_parameter("task1_near_depth_m", 0.5)
        self.declare_parameter("task1_pickup_trigger_distance_m", 0.42)
        self.declare_parameter("task1_pre_search_enabled", True)
        self.declare_parameter("task1_pre_search_seconds", 2.0)
        self.declare_parameter("task1_pre_search_forward_speed", 120.0)
        self.declare_parameter("task1_lock_confirm_seconds", 0.45)
        self.declare_parameter("task1_lock_switch_closer_margin_m", 0.12)
        self.declare_parameter("task1_use_drop_goal", True)
        self.declare_parameter("task1_drop_goal_x", 0.0)
        self.declare_parameter("task1_drop_goal_y", 0.0)
        self.declare_parameter("task1_drop_goal_tolerance_m", 0.35)
        self.declare_parameter("task1_target_timeout_s", 0.8)
        self.declare_parameter("task1_align_deadband_px", 30.0)
        self.declare_parameter("task1_align_pause_seconds", 5.0)
        self.declare_parameter("task1_depth_stable_window_s", 2.0)
        self.declare_parameter("task1_depth_stable_delta_m", 0.02)
        self.declare_parameter("task1_scan_left_seconds", 1.7)
        self.declare_parameter("task1_scan_right_seconds", 1.7)
        self.declare_parameter("task1_wander_seconds", 3.0)
        self.declare_parameter("task1_fast_wheel_speed", 200.0)
        self.declare_parameter("task1_slow_wheel_speed", 100.0)
        self.declare_parameter("task1_wander_wheel_speed", 300.0)
        self.declare_parameter("task1_return_home_wheel_speed", 150.0)
        self.declare_parameter("task1_rotate_wheel_speed", 350.0)
        self.declare_parameter("task1_align_rotate_min_speed", 220.0)
        self.declare_parameter("task1_return_obstacle_stop_distance_m", 0.40)
        self.declare_parameter("task1_return_avoid_forward_speed", 90.0)
        self.declare_parameter("task1_return_avoid_turn_speed", 220.0)
        self.declare_parameter("task1_return_avoid_stuck_seconds", 1.2)
        self.declare_parameter("task1_return_avoid_clearance_gain_m", 0.08)
        self.declare_parameter("task1_return_escape_reverse_seconds", 0.8)
        self.declare_parameter("task1_return_escape_reverse_speed", 90.0)
        self.declare_parameter("task1_home_save_delay_s", 2.0)
        self.declare_parameter("task1_home_pose_sample_window_s", 1.5)
        self.declare_parameter("task1_home_tolerance_m", 0.10)
        self.declare_parameter("task1_yaw_tolerance_rad", 0.08)
        self.declare_parameter("task1_pickup_strategy", "sequence")
        self.declare_parameter("task1_return_mode", "nav2")
        self.declare_parameter(
            "task1_pre_grasp_sequence", "angles=150/60/145/180/70"
        )
        self.declare_parameter("task1_grip_sequence", "angles=150/60/145/180/10")
        self.declare_parameter("task1_lift_sequence", "angles=100/90/145/180/10")
        self.declare_parameter("task1_drop_sequence", "angles=150/60/145/180/10")
        self.declare_parameter("task1_release_sequence", "angles=150/60/145/180/70")

        self.declare_parameter("task2_pre_grasp_enabled", True)
        self.declare_parameter("task2_pre_bridge_enabled", False)
        self.declare_parameter("task2_pre_bridge_action", "FORWARD_SLOW")
        self.declare_parameter("task2_pre_bridge_seconds", 0.0)
        self.declare_parameter("task2_pre_entry_enabled", False)
        self.declare_parameter("task2_pre_entry_x", 0.0)
        self.declare_parameter("task2_pre_entry_y", 0.0)
        self.declare_parameter("task2_pre_entry_tolerance_m", 0.35)
        self.declare_parameter("task2_bridge_entry_x", 0.0)
        self.declare_parameter("task2_bridge_entry_y", 0.0)
        self.declare_parameter("task2_bridge_entry_tolerance_m", 0.35)
        self.declare_parameter("task2_bridge_entry_yaw_deg", 0.0)
        self.declare_parameter("task2_bridge_entry_yaw_tolerance_deg", 6.0)
        self.declare_parameter("task2_bridge_mount_action", "FORWARD_SLOW")
        self.declare_parameter("task2_bridge_mount_seconds", 4.0)
        self.declare_parameter("task2_bridge_exit_action", "FORWARD_SLOW")
        self.declare_parameter("task2_bridge_exit_seconds", 4.0)
        self.declare_parameter("task2_bridge_pickup_mode", "scripted")
        self.declare_parameter("task2_scripted_pickup_pause_seconds", 0.3)
        self.declare_parameter("task2_detect_depth_m", 2.5)
        self.declare_parameter("task2_search_lock_depth_m", 2.5)
        self.declare_parameter("task2_near_depth_m", 0.5)
        self.declare_parameter("task2_pickup_trigger_distance_m", 0.42)
        self.declare_parameter("task2_target_timeout_s", 0.8)
        self.declare_parameter("task2_bridge_scan_left_seconds", 1.5)
        self.declare_parameter("task2_bridge_scan_right_seconds", 1.5)
        self.declare_parameter("task2_bridge_nudge_forward_seconds", 0.8)
        self.declare_parameter("task2_align_deadband_px", 30.0)
        self.declare_parameter("task2_align_pause_seconds", 5.0)
        self.declare_parameter("task2_depth_stable_window_s", 2.0)
        self.declare_parameter("task2_depth_stable_delta_m", 0.02)
        self.declare_parameter("task2_fast_wheel_speed", 200.0)
        self.declare_parameter("task2_slow_wheel_speed", 100.0)
        self.declare_parameter("task2_rotate_wheel_speed", 350.0)
        self.declare_parameter("task2_align_rotate_min_speed", 220.0)
        self.declare_parameter("task2_nav_return_staging_enabled", False)
        self.declare_parameter("task2_return_staging_x", 0.0)
        self.declare_parameter("task2_return_staging_y", 0.0)
        self.declare_parameter("task2_return_staging_tolerance_m", 0.35)
        self.declare_parameter("task2_return_escape_enabled", False)
        self.declare_parameter("task2_return_escape_action", "LEFT_FRONT")
        self.declare_parameter("task2_return_escape_seconds", 1.2)
        self.declare_parameter("task2_nav_return_rejoin_enabled", True)
        self.declare_parameter("task2_return_rejoin_x", 0.0)
        self.declare_parameter("task2_return_rejoin_y", 0.0)
        self.declare_parameter("task2_return_rejoin_tolerance_m", 0.35)

        self.declare_parameter("task3_use_nav_goal", False)
        self.declare_parameter("task3_door_goal_x", 0.0)
        self.declare_parameter("task3_door_goal_y", 0.0)
        self.declare_parameter("task3_goal_tolerance_m", 0.6)
        self.declare_parameter("task3_search_action", "CLOCKWISE_ROTATION_SLOW")
        self.declare_parameter("task3_clear_action", "FORWARD_SLOW")
        self.declare_parameter("task3_preset_at_start", True)
        self.declare_parameter("task3_pre_nav_enabled", False)
        self.declare_parameter("task3_pre_nav_action", "FORWARD_SLOW")
        self.declare_parameter("task3_pre_nav_seconds", 0.0)
        self.declare_parameter("task3_unlock_sequence", "")
        self.declare_parameter("task3_post_unlock_sequence", "backward,init_pose")
        self.declare_parameter("task3_goal_only_mode", False)
        self.declare_parameter("task3_use_knob_detection", True)
        self.declare_parameter("task3_align_to_start_yaw", True)
        self.declare_parameter("task3_goal_yaw_deg", 0.0)
        self.declare_parameter("task3_goal_yaw_tolerance_deg", 8.0)
        self.declare_parameter("task3_preset_sequence", "")
        self.declare_parameter("task3_raise_sequence", "")
        self.declare_parameter("task3_lower_sequence", "")
        self.declare_parameter("task3_contact_drive_action", "FORWARD_SLOW")
        self.declare_parameter("task3_contact_drive_seconds", 1.8)
        self.declare_parameter("task3_pre_lower_yaw_nudge_enabled", False)
        self.declare_parameter("task3_pre_lower_yaw_offset_deg", 3.0)
        self.declare_parameter("task3_pre_lower_yaw_tolerance_deg", 1.5)
        self.declare_parameter("task3_clear_until_manual_stop", False)

        self.requested_task = str(self.get_parameter("task").value).strip().lower()
        self.final_sequence = self._parse_task_list_parameter("final_sequence")
        if not self.final_sequence:
            self.final_sequence = ["task2", "task1", "task3"]
        self.sequence_mode = self.requested_task == "all"
        self.sequence_tasks = (
            list(self.final_sequence) if self.sequence_mode else [self.requested_task]
        )
        self.sequence_index = 0
        self.task = self.sequence_tasks[0] if self.sequence_tasks else "task1"
        if self.task not in {"task1", "task2", "task3"}:
            self.get_logger().warn(
                "Unknown task '%s'; falling back to task1." % self.task
            )
            self.task = "task1"
        self.chain_setup_enabled = bool(
            self.get_parameter("chain_setup_enabled").value
        )
        self.chain_setup_before_tasks = set(
            self._parse_task_list_parameter("chain_setup_before_tasks")
        )
        self.chain_setup_use_task2_pre_entry = bool(
            self.get_parameter("chain_setup_use_task2_pre_entry").value
        )
        self.chain_setup_goal = [
            float(self.get_parameter("chain_setup_goal_x").value),
            float(self.get_parameter("chain_setup_goal_y").value),
        ]
        self.chain_setup_goal_tolerance_m = float(
            self.get_parameter("chain_setup_goal_tolerance_m").value
        )
        self.chain_setup_forward_action = self.get_parameter(
            "chain_setup_forward_action"
        ).value
        self.chain_setup_forward_seconds = float(
            self.get_parameter("chain_setup_forward_seconds").value
        )
        self.chain_skip_task1_pre_search_enabled = bool(
            self.get_parameter("chain_skip_task1_pre_search").value
        )
        self.chain_skip_task3_pre_nav_enabled = bool(
            self.get_parameter("chain_skip_task3_pre_nav").value
        )
        self.recovery_enabled = bool(self.get_parameter("recovery_enabled").value)
        self.observe_seconds = float(self.get_parameter("observe_seconds").value)
        self.align_deadband_px = float(self.get_parameter("align_deadband_px").value)
        self.approach_stop_distance_m = float(
            self.get_parameter("approach_stop_distance_m").value
        )
        self.door_stop_distance_m = float(self.get_parameter("door_stop_distance_m").value)
        self.knob_stop_distance_m = float(self.get_parameter("knob_stop_distance_m").value)
        self.bridge_cross_seconds = float(
            self.get_parameter("bridge_cross_seconds").value
        )
        self.clear_push_seconds = float(self.get_parameter("clear_push_seconds").value)
        self.nav_goal_republish_sec = float(
            self.get_parameter("nav_goal_republish_sec").value
        )
        self.nav_processing.goal_republish_interval_sec = max(
            0.1, self.nav_goal_republish_sec
        )
        self.pickup_arm_mode = self.get_parameter("pickup_arm_mode").value
        self.unlock_arm_mode = self.get_parameter("unlock_arm_mode").value

        self.task1_detect_depth_m = float(
            self.get_parameter("task1_detect_depth_m").value
        )
        self.task1_search_lock_depth_m = float(
            self.get_parameter("task1_search_lock_depth_m").value
        )
        self.task1_near_depth_m = float(
            self.get_parameter("task1_near_depth_m").value
        )
        self.task1_pickup_trigger_distance_m = float(
            self.get_parameter("task1_pickup_trigger_distance_m").value
        )
        self.task1_pre_search_enabled = bool(
            self.get_parameter("task1_pre_search_enabled").value
        )
        self.task1_pre_search_seconds = float(
            self.get_parameter("task1_pre_search_seconds").value
        )
        self.task1_pre_search_forward_speed = float(
            self.get_parameter("task1_pre_search_forward_speed").value
        )
        self.task1_lock_confirm_seconds = float(
            self.get_parameter("task1_lock_confirm_seconds").value
        )
        self.task1_lock_switch_closer_margin_m = float(
            self.get_parameter("task1_lock_switch_closer_margin_m").value
        )
        self.task1_use_drop_goal = bool(
            self.get_parameter("task1_use_drop_goal").value
        )
        self.task1_drop_goal = [
            float(self.get_parameter("task1_drop_goal_x").value),
            float(self.get_parameter("task1_drop_goal_y").value),
        ]
        self.task1_drop_goal_tolerance_m = float(
            self.get_parameter("task1_drop_goal_tolerance_m").value
        )
        self.task1_target_timeout_s = float(
            self.get_parameter("task1_target_timeout_s").value
        )
        self.task1_align_deadband_px = float(
            self.get_parameter("task1_align_deadband_px").value
        )
        self.task1_align_pause_seconds = float(
            self.get_parameter("task1_align_pause_seconds").value
        )
        self.task1_depth_stable_window_s = float(
            self.get_parameter("task1_depth_stable_window_s").value
        )
        self.task1_depth_stable_delta_m = float(
            self.get_parameter("task1_depth_stable_delta_m").value
        )
        self.task1_scan_left_seconds = float(
            self.get_parameter("task1_scan_left_seconds").value
        )
        self.task1_scan_right_seconds = float(
            self.get_parameter("task1_scan_right_seconds").value
        )
        self.task1_wander_seconds = float(
            self.get_parameter("task1_wander_seconds").value
        )
        self.task1_fast_wheel_speed = float(
            self.get_parameter("task1_fast_wheel_speed").value
        )
        self.task1_slow_wheel_speed = float(
            self.get_parameter("task1_slow_wheel_speed").value
        )
        self.task1_wander_wheel_speed = float(
            self.get_parameter("task1_wander_wheel_speed").value
        )
        self.task1_return_home_wheel_speed = float(
            self.get_parameter("task1_return_home_wheel_speed").value
        )
        self.task1_rotate_wheel_speed = float(
            self.get_parameter("task1_rotate_wheel_speed").value
        )
        self.task1_align_rotate_min_speed = float(
            self.get_parameter("task1_align_rotate_min_speed").value
        )
        self.task1_return_obstacle_stop_distance_m = float(
            self.get_parameter("task1_return_obstacle_stop_distance_m").value
        )
        self.task1_return_avoid_forward_speed = float(
            self.get_parameter("task1_return_avoid_forward_speed").value
        )
        self.task1_return_avoid_turn_speed = float(
            self.get_parameter("task1_return_avoid_turn_speed").value
        )
        self.task1_return_avoid_stuck_seconds = float(
            self.get_parameter("task1_return_avoid_stuck_seconds").value
        )
        self.task1_return_avoid_clearance_gain_m = float(
            self.get_parameter("task1_return_avoid_clearance_gain_m").value
        )
        self.task1_return_escape_reverse_seconds = float(
            self.get_parameter("task1_return_escape_reverse_seconds").value
        )
        self.task1_return_escape_reverse_speed = float(
            self.get_parameter("task1_return_escape_reverse_speed").value
        )
        self.task1_home_save_delay_s = float(
            self.get_parameter("task1_home_save_delay_s").value
        )
        self.task1_home_pose_sample_window_s = float(
            self.get_parameter("task1_home_pose_sample_window_s").value
        )
        self.task1_home_tolerance_m = float(
            self.get_parameter("task1_home_tolerance_m").value
        )
        self.task1_yaw_tolerance_rad = float(
            self.get_parameter("task1_yaw_tolerance_rad").value
        )
        self.task1_pickup_strategy = str(
            self.get_parameter("task1_pickup_strategy").value
        ).strip().lower()
        if self.task1_pickup_strategy not in {"sequence", "catch2"}:
            self.task1_pickup_strategy = "sequence"
        self.task1_return_mode = str(
            self.get_parameter("task1_return_mode").value
        ).strip().lower()
        if self.task1_return_mode not in {"nav2", "amcl_home"}:
            self.task1_return_mode = "nav2"
        self.task1_pre_grasp_sequence = self._parse_mode_sequence(
            "task1_pre_grasp_sequence"
        )
        self.task1_grip_sequence = self._parse_mode_sequence("task1_grip_sequence")
        self.task1_lift_sequence = self._parse_mode_sequence("task1_lift_sequence")
        self.task1_drop_sequence = self._parse_mode_sequence("task1_drop_sequence")
        self.task1_release_sequence = self._parse_mode_sequence(
            "task1_release_sequence"
        )

        self.task2_pre_grasp_enabled = bool(
            self.get_parameter("task2_pre_grasp_enabled").value
        )
        self.task2_pre_bridge_enabled = bool(
            self.get_parameter("task2_pre_bridge_enabled").value
        )
        self.task2_pre_bridge_action = self.get_parameter(
            "task2_pre_bridge_action"
        ).value
        self.task2_pre_bridge_seconds = float(
            self.get_parameter("task2_pre_bridge_seconds").value
        )
        self.task2_pre_entry_enabled = bool(
            self.get_parameter("task2_pre_entry_enabled").value
        )
        self.task2_pre_entry_goal = [
            float(self.get_parameter("task2_pre_entry_x").value),
            float(self.get_parameter("task2_pre_entry_y").value),
        ]
        self.task2_pre_entry_tolerance_m = float(
            self.get_parameter("task2_pre_entry_tolerance_m").value
        )
        self.task2_bridge_entry_goal = [
            float(self.get_parameter("task2_bridge_entry_x").value),
            float(self.get_parameter("task2_bridge_entry_y").value),
        ]
        self.task2_bridge_entry_tolerance_m = float(
            self.get_parameter("task2_bridge_entry_tolerance_m").value
        )
        self.task2_bridge_entry_yaw_deg = float(
            self.get_parameter("task2_bridge_entry_yaw_deg").value
        )
        self.task2_bridge_entry_yaw_tolerance_deg = float(
            self.get_parameter("task2_bridge_entry_yaw_tolerance_deg").value
        )
        self.task2_bridge_mount_action = self.get_parameter(
            "task2_bridge_mount_action"
        ).value
        self.task2_bridge_mount_seconds = float(
            self.get_parameter("task2_bridge_mount_seconds").value
        )
        self.task2_bridge_exit_action = self.get_parameter(
            "task2_bridge_exit_action"
        ).value
        self.task2_bridge_exit_seconds = float(
            self.get_parameter("task2_bridge_exit_seconds").value
        )
        self.task2_bridge_pickup_mode = str(
            self.get_parameter("task2_bridge_pickup_mode").value
        ).strip().lower()
        if self.task2_bridge_pickup_mode not in {"scripted", "vision"}:
            self.task2_bridge_pickup_mode = "scripted"
        self.task2_scripted_pickup_pause_seconds = float(
            self.get_parameter("task2_scripted_pickup_pause_seconds").value
        )
        self.task2_detect_depth_m = float(
            self.get_parameter("task2_detect_depth_m").value
        )
        self.task2_search_lock_depth_m = float(
            self.get_parameter("task2_search_lock_depth_m").value
        )
        self.task2_near_depth_m = float(
            self.get_parameter("task2_near_depth_m").value
        )
        self.task2_pickup_trigger_distance_m = float(
            self.get_parameter("task2_pickup_trigger_distance_m").value
        )
        self.task2_target_timeout_s = float(
            self.get_parameter("task2_target_timeout_s").value
        )
        self.task2_bridge_scan_left_seconds = float(
            self.get_parameter("task2_bridge_scan_left_seconds").value
        )
        self.task2_bridge_scan_right_seconds = float(
            self.get_parameter("task2_bridge_scan_right_seconds").value
        )
        self.task2_bridge_nudge_forward_seconds = float(
            self.get_parameter("task2_bridge_nudge_forward_seconds").value
        )
        self.task2_align_deadband_px = float(
            self.get_parameter("task2_align_deadband_px").value
        )
        self.task2_align_pause_seconds = float(
            self.get_parameter("task2_align_pause_seconds").value
        )
        self.task2_depth_stable_window_s = float(
            self.get_parameter("task2_depth_stable_window_s").value
        )
        self.task2_depth_stable_delta_m = float(
            self.get_parameter("task2_depth_stable_delta_m").value
        )
        self.task2_fast_wheel_speed = float(
            self.get_parameter("task2_fast_wheel_speed").value
        )
        self.task2_slow_wheel_speed = float(
            self.get_parameter("task2_slow_wheel_speed").value
        )
        self.task2_rotate_wheel_speed = float(
            self.get_parameter("task2_rotate_wheel_speed").value
        )
        self.task2_align_rotate_min_speed = float(
            self.get_parameter("task2_align_rotate_min_speed").value
        )
        self.task2_nav_return_staging_enabled = bool(
            self.get_parameter("task2_nav_return_staging_enabled").value
        )
        self.task2_return_staging_goal = [
            float(self.get_parameter("task2_return_staging_x").value),
            float(self.get_parameter("task2_return_staging_y").value),
        ]
        self.task2_return_staging_tolerance_m = float(
            self.get_parameter("task2_return_staging_tolerance_m").value
        )
        self.task2_return_escape_enabled = bool(
            self.get_parameter("task2_return_escape_enabled").value
        )
        self.task2_return_escape_action = self.get_parameter(
            "task2_return_escape_action"
        ).value
        self.task2_return_escape_seconds = float(
            self.get_parameter("task2_return_escape_seconds").value
        )
        self.task2_nav_return_rejoin_enabled = bool(
            self.get_parameter("task2_nav_return_rejoin_enabled").value
        )
        self.task2_return_rejoin_goal = [
            float(self.get_parameter("task2_return_rejoin_x").value),
            float(self.get_parameter("task2_return_rejoin_y").value),
        ]
        self.task2_return_rejoin_tolerance_m = float(
            self.get_parameter("task2_return_rejoin_tolerance_m").value
        )

        self.task3_use_nav_goal = bool(self.get_parameter("task3_use_nav_goal").value)
        self.task3_door_goal = [
            float(self.get_parameter("task3_door_goal_x").value),
            float(self.get_parameter("task3_door_goal_y").value),
        ]
        self.task3_goal_tolerance_m = float(
            self.get_parameter("task3_goal_tolerance_m").value
        )
        self.task3_search_action = self.get_parameter("task3_search_action").value
        self.task3_clear_action = self.get_parameter("task3_clear_action").value
        self.task3_preset_at_start = bool(
            self.get_parameter("task3_preset_at_start").value
        )
        self.task3_pre_nav_enabled = bool(
            self.get_parameter("task3_pre_nav_enabled").value
        )
        self.task3_pre_nav_action = self.get_parameter("task3_pre_nav_action").value
        self.task3_pre_nav_seconds = float(
            self.get_parameter("task3_pre_nav_seconds").value
        )
        self.task3_unlock_sequence = self._parse_mode_sequence("task3_unlock_sequence")
        if not self.task3_unlock_sequence:
            self.task3_unlock_sequence = [self.unlock_arm_mode]
        self.task3_post_unlock_sequence = self._parse_mode_sequence(
            "task3_post_unlock_sequence"
        )
        self.task3_goal_only_mode = bool(
            self.get_parameter("task3_goal_only_mode").value
        )
        self.task3_use_knob_detection = bool(
            self.get_parameter("task3_use_knob_detection").value
        )
        self.task3_align_to_start_yaw = bool(
            self.get_parameter("task3_align_to_start_yaw").value
        )
        self.task3_goal_yaw_deg = float(self.get_parameter("task3_goal_yaw_deg").value)
        self.task3_goal_yaw_tolerance_deg = float(
            self.get_parameter("task3_goal_yaw_tolerance_deg").value
        )
        self.task3_preset_sequence = self._parse_mode_sequence("task3_preset_sequence")
        self.task3_raise_sequence = self._parse_mode_sequence("task3_raise_sequence")
        self.task3_lower_sequence = self._parse_mode_sequence("task3_lower_sequence")
        self.task3_contact_drive_action = self.get_parameter(
            "task3_contact_drive_action"
        ).value
        self.task3_contact_drive_seconds = float(
            self.get_parameter("task3_contact_drive_seconds").value
        )
        self.task3_pre_lower_yaw_nudge_enabled = bool(
            self.get_parameter("task3_pre_lower_yaw_nudge_enabled").value
        )
        self.task3_pre_lower_yaw_offset_deg = float(
            self.get_parameter("task3_pre_lower_yaw_offset_deg").value
        )
        self.task3_pre_lower_yaw_tolerance_deg = float(
            self.get_parameter("task3_pre_lower_yaw_tolerance_deg").value
        )
        self.task3_clear_until_manual_stop = bool(
            self.get_parameter("task3_clear_until_manual_stop").value
        )

        self.labels = {
            "bear": self.get_parameter("bear_label").value,
            "door": self.get_parameter("door_label").value,
            "knob": self.get_parameter("knob_label").value,
            "bridge": self.get_parameter("bridge_label").value,
        }

        self.state = "boot"
        self.state_started_at = time.monotonic()
        self.start_xy = self._get_start_xy_from_params()
        self.start_yaw_deg = None
        self.arm_goal_future = None
        self.arm_result_future = None
        self.pending_arm_mode = None
        self.arm_sequence_modes = []
        self.arm_sequence_index = 0
        self.recovery_goal_xy = None
        self.recovery_goal_tolerance_m = None
        self.recovery_complete_state = "done"
        self.recovery_avoiding_obstacle = False
        self.recovery_avoid_started_at = None
        self.recovery_avoid_started_center_m = None
        self.recovery_avoid_best_center_m = None
        self.recovery_avoid_turn_sign = 1.0
        self.recovery_escape_until_at = None

        self.task1_home_pose = None
        self.task1_home_pose_samples = deque(maxlen=120)
        self.task1_depth_history = deque(maxlen=80)
        self.task1_latest_target = None
        self.task1_last_processed_target_stamp = 0.0
        self.task1_lock_candidate = None
        self.task1_lock_candidate_started_at = None
        self.task2_depth_history = deque(maxlen=80)
        self.task2_latest_target = None
        self.task2_last_processed_target_stamp = 0.0
        self.task2_lock_candidate = None
        self.task2_lock_candidate_started_at = None
        self.pending_chain_task = None
        self.pending_chain_start_state = None
        self.task3_pre_lower_yaw_target_deg = None

        self._last_status_log_at = 0.0

        self._enter(self._initial_state_for_task())
        self.timer = self.create_timer(0.1, self._tick)
        self.get_logger().info(
            "Final task controller started. task=%s active=%s recovery=%s"
            % (self.requested_task, self.task, self.recovery_enabled)
        )

    def _get_start_xy_from_params(self) -> Optional[list]:
        if bool(self.get_parameter("use_start_pose_param").value):
            return [
                float(self.get_parameter("start_x").value),
                float(self.get_parameter("start_y").value),
            ]
        return None

    def _parse_mode_sequence(self, parameter_name):
        raw_value = str(self.get_parameter(parameter_name).value).strip()
        if not raw_value:
            return []
        return [mode.strip() for mode in raw_value.split(",") if mode.strip()]

    def _parse_task_list_parameter(self, parameter_name):
        raw_value = str(self.get_parameter(parameter_name).value).strip()
        task_names = []
        for item in raw_value.split(","):
            task_name = item.strip().lower()
            if task_name in {"task1", "task2", "task3"}:
                task_names.append(task_name)
            elif task_name:
                self.get_logger().warn(
                    "Ignoring unknown task name '%s' in %s."
                    % (task_name, parameter_name)
                )
        return task_names

    def _initial_state_for_task(self):
        if self.task == "task2":
            if self.task2_pre_grasp_enabled and self.task1_pre_grasp_sequence:
                return "task2_pre_grasp"
            if self.task2_pre_bridge_enabled and self.task2_pre_bridge_seconds > 0.0:
                return "task2_pre_bridge_forward"
            return self._task2_after_pre_bridge_state()
        if self.task == "task3":
            if self.task3_use_nav_goal:
                return self._task3_after_start_state(include_start_preset=True)
            return "task3_door_search"
        return "task1_init"

    def _task2_after_pre_bridge_state(self):
        if self.task2_pre_entry_enabled:
            return "task2_nav_pre_entry"
        return "task2_nav_bridge_entry"

    def _task2_after_return_staging_state(self):
        if self.task2_return_escape_enabled and self.task2_return_escape_seconds > 0.0:
            return "task2_return_escape"
        return self._task2_after_return_escape_state()

    def _task2_after_return_escape_state(self):
        if self.task2_nav_return_rejoin_enabled:
            return "task2_nav_return_rejoin"
        return "task2_return_drop_zone"

    def _task_complete_state(self):
        return "sequence_next" if self.sequence_mode else "done"

    def _chain_setup_required_for_task(self, task_name):
        return (
            self.sequence_mode
            and self.chain_setup_enabled
            and task_name in self.chain_setup_before_tasks
        )

    def _chain_setup_goal_and_tolerance(self):
        if self.chain_setup_use_task2_pre_entry:
            return list(self.task2_pre_entry_goal), self.task2_pre_entry_tolerance_m
        return list(self.chain_setup_goal), self.chain_setup_goal_tolerance_m

    def _task3_after_start_state(self, include_start_preset=False):
        if (
            include_start_preset
            and self.task3_preset_at_start
            and self.task3_preset_sequence
        ):
            return "task3_start_preset"
        if (
            self.sequence_mode
            and self.task == "task3"
            and self.chain_skip_task3_pre_nav_enabled
        ):
            return "task3_nav_to_door"
        if self.task3_pre_nav_enabled and self.task3_pre_nav_seconds > 0.0:
            return "task3_pre_nav_forward"
        return "task3_nav_to_door"

    def _task3_after_goal_yaw_align_state(self):
        if self.task3_preset_at_start and self.task3_preset_sequence:
            return "task3_raise_hook"
        return "task3_arm_preset"

    def _task3_after_contact_drive_state(self):
        if (
            self.task3_pre_lower_yaw_nudge_enabled
            and abs(self.task3_pre_lower_yaw_offset_deg) > 0.0
        ):
            return "task3_pre_lower_yaw_nudge"
        return "task3_lower_hook"

    def _enter(self, state):
        self.state = state
        self.state_started_at = time.monotonic()
        self.arm_goal_future = None
        self.arm_result_future = None
        self.pending_arm_mode = None
        self.arm_sequence_modes = []
        self.arm_sequence_index = 0
        if state == "task3_pre_lower_yaw_nudge":
            self.task3_pre_lower_yaw_target_deg = None
        if state != "recover":
            self.recovery_goal_xy = None
            self.recovery_goal_tolerance_m = None
            self.recovery_complete_state = "done"
            self._reset_recovery_avoidance_state()
        if state in {
            "recover",
            "task2_nav_pre_entry",
            "task2_nav_bridge_entry",
            "task2_nav_return_staging",
            "task2_nav_return_rejoin",
            "task3_nav_to_door",
            "chain_nav_pre_entry",
        }:
            self.nav_processing.reset_nav_process()
        self._publish_state()
        self._set_target_for_state(state)
        self.get_logger().info("State -> %s" % state)

    def _publish_state(self):
        msg = String()
        msg.data = self.state
        self.state_pub.publish(msg)

    def _set_target_for_state(self, state):
        if state.startswith("task2"):
            self.publish_target_label(self.labels["bear"])
        elif "bear" in state or state.startswith("task1"):
            self.publish_target_label(self.labels["bear"])
        elif "door" in state:
            self.publish_target_label(self.labels["door"])
        elif "knob" in state:
            self.publish_target_label(self.labels["knob"])
        elif "bridge" in state:
            self.publish_target_label(self.labels["bridge"])

    def _elapsed(self):
        return time.monotonic() - self.state_started_at

    def _tick(self):
        self._capture_start_pose_once()
        if self.state.startswith("task1"):
            self._task1_pre_tick()
        elif self.state.startswith("task2"):
            self._task2_pre_tick()

        try:
            if self.state.startswith("task1"):
                self._tick_task1()
            elif self.state.startswith("task2"):
                self._tick_task2()
            elif self.state.startswith("task3"):
                self._tick_task3()
            elif self.state.startswith("chain"):
                self._tick_chain_setup()
            elif self.state == "sequence_next":
                self._tick_sequence_next()
            elif self.state == "recover":
                self._tick_recovery()
            elif self.state == "done":
                self._drive("STOP")
        except Exception as exc:
            self.get_logger().error("Final task tick failed: %s" % exc)
            self._drive("STOP")

    def _tick_sequence_next(self):
        self._drive("STOP")
        if not self.sequence_mode:
            self._enter("done")
            return

        self.sequence_index += 1
        if self.sequence_index >= len(self.sequence_tasks):
            self.get_logger().info("Final task sequence completed.")
            self._enter("done")
            return

        next_task = self.sequence_tasks[self.sequence_index]
        self.task = next_task
        next_state = self._initial_state_for_task()
        self.get_logger().info("Final sequence moving to %s." % next_task)

        if self._chain_setup_required_for_task(next_task):
            self.pending_chain_task = next_task
            self.pending_chain_start_state = next_state
            self._enter("chain_nav_pre_entry")
            return

        self.pending_chain_task = None
        self.pending_chain_start_state = None
        self._enter(next_state)

    def _tick_chain_setup(self):
        if self.state == "chain_nav_pre_entry":
            goal_xy, tolerance_m = self._chain_setup_goal_and_tolerance()
            if not self._task2_goal_is_configured(goal_xy):
                self._drive("STOP")
                self._log_throttled(
                    "Chain setup pre-entry goal is unset; starting next task directly.",
                    interval=2.0,
                )
                self._enter("chain_start_next_task")
                return

            action = self.nav_processing.get_action_from_nav2_plan_no_dynamic_p_2_p(
                goal_coordinates=goal_xy
            )
            self._drive(action)

            if self.nav_processing.get_finish_flag():
                self.nav_processing.reset_nav_process()
                self._drive("STOP")
                self._enter("chain_forward_after_pre_entry")
                return

            distance_to_goal = self._distance_to_xy(goal_xy)
            if distance_to_goal is not None and distance_to_goal <= tolerance_m:
                self.nav_processing.reset_nav_process()
                self._drive("STOP")
                self._enter("chain_forward_after_pre_entry")
            return

        if self.state == "chain_forward_after_pre_entry":
            if self.chain_setup_forward_seconds <= 0.0:
                self._drive("STOP")
                self._enter("chain_start_next_task")
                return
            if self._elapsed() < self.chain_setup_forward_seconds:
                self._drive(self.chain_setup_forward_action)
            else:
                self._drive("STOP")
                self._enter("chain_start_next_task")
            return

        if self.state == "chain_start_next_task":
            self._drive("STOP")
            next_state = self.pending_chain_start_state or self._initial_state_for_task()
            self.get_logger().info(
                "Chain setup complete; starting %s at %s."
                % (self.pending_chain_task or self.task, next_state)
            )
            self.pending_chain_task = None
            self.pending_chain_start_state = None
            self._enter(next_state)

    def _capture_start_pose_once(self):
        if self.start_xy is not None and self.start_yaw_deg is not None:
            return
        pose_msg = self.get_latest_amcl_pose()
        if pose_msg is None:
            return
        pos = pose_msg.pose.pose.position
        orientation = pose_msg.pose.pose.orientation
        if math.isfinite(pos.x) and math.isfinite(pos.y):
            if self.start_xy is None:
                self.start_xy = [pos.x, pos.y]
                self.get_logger().info(
                    "Captured recovery start pose: %.3f, %.3f" % (pos.x, pos.y)
                )
            if self.start_yaw_deg is None:
                self.start_yaw_deg = self._normalize_angle_deg(
                    get_yaw_from_quaternion(orientation.z, orientation.w)
                )
                self.get_logger().info(
                    "Captured start yaw: %.1f deg" % self.start_yaw_deg
                )

    def _tick_task1(self):
        target = self._task1_valid_target()

        if self.state == "task1_init":
            self.task1_home_pose = None
            self.task1_home_pose_samples.clear()
            self.task1_depth_history.clear()
            self.task1_latest_target = None
            self.task1_last_processed_target_stamp = 0.0
            self._task1_clear_lock_candidate()
            if self.task1_pre_grasp_sequence:
                self._run_arm_sequence_then(
                    self.task1_pre_grasp_sequence, "task1_save_home"
                )
            else:
                self._task1_stop()
                self._enter("task1_save_home")
            return

        if self.state == "task1_save_home":
            self._task1_stop()
            if self.latest_amcl_pose is None:
                self._log_throttled("Task1 waiting for /amcl_pose before saving home.")
                return
            if self._elapsed() < self.task1_home_save_delay_s:
                self._log_throttled(
                    "Task1 settling home pose: %.1f / %.1fs"
                    % (self._elapsed(), self.task1_home_save_delay_s),
                    interval=0.8,
                )
                return
            averaged_home = self._task1_average_recent_home_pose()
            if averaged_home is None:
                self._log_throttled(
                    "Task1 collecting AMCL samples before saving home.",
                    interval=0.8,
                )
                return
            self.task1_home_pose = averaged_home
            self.start_xy = [averaged_home[0], averaged_home[1]]
            self.get_logger().info(
                "Task1 saved home pose x=%.3f y=%.3f yaw=%.3f rad"
                % averaged_home
            )
            skip_pre_search = (
                self.sequence_mode
                and self.task == "task1"
                and self.chain_skip_task1_pre_search_enabled
            )
            if (
                self.task1_pre_search_enabled
                and self.task1_pre_search_seconds > 0.0
                and not skip_pre_search
            ):
                self._enter("task1_pre_search_forward")
            else:
                self._enter("task1_wander")
            return

        if self.state in {
            "task1_pre_search_forward",
            "task1_scan_left",
            "task1_recenter",
            "task1_scan_right",
            "task1_recenter_after_right",
            "task1_wander",
        }:
            if self._task1_should_lock_target(target):
                self.task1_depth_history.clear()
                self._task1_clear_lock_candidate()
                self._enter("task1_target_locked")
                return
            if (
                target is not None
                and self.state
                in {
                    "task1_scan_left",
                    "task1_recenter",
                    "task1_scan_right",
                    "task1_recenter_after_right",
                }
            ):
                self._enter("task1_wander")
                return
            self._task1_log_search_health(target)

        if self.state == "task1_pre_search_forward":
            if self._elapsed() >= self.task1_pre_search_seconds:
                self._enter("task1_wander")
            elif self._task1_front_obstacle():
                self._task1_turn_toward_open_space(self.task1_return_avoid_turn_speed)
            else:
                self._task1_forward_value(self.task1_pre_search_forward_speed)
            return

        if self.state == "task1_scan_left":
            if self._elapsed() >= self.task1_scan_left_seconds:
                self._enter("task1_recenter")
            else:
                self._task1_rotate_left(self.task1_rotate_wheel_speed)
            return

        if self.state == "task1_recenter":
            if self._elapsed() >= self.task1_scan_left_seconds:
                self._enter("task1_scan_right")
            else:
                self._task1_rotate_right(self.task1_rotate_wheel_speed)
            return

        if self.state == "task1_scan_right":
            if self._elapsed() >= self.task1_scan_right_seconds:
                self._enter("task1_recenter_after_right")
            else:
                self._task1_rotate_right(self.task1_rotate_wheel_speed)
            return

        if self.state == "task1_recenter_after_right":
            if self._elapsed() >= self.task1_scan_right_seconds:
                self._enter("task1_wander")
            else:
                self._task1_rotate_left(self.task1_rotate_wheel_speed)
            return

        if self.state == "task1_wander":
            if self._task1_front_obstacle():
                self._task1_turn_toward_open_space(self.task1_return_avoid_turn_speed)
            else:
                self._task1_forward_value(self.task1_wander_wheel_speed)
            if self._elapsed() >= self.task1_wander_seconds and target is None:
                self._enter("task1_scan_left")
            return

        if self.state == "task1_target_locked":
            self._task1_stop()
            if self.task1_pickup_strategy == "sequence" and self.task1_pre_grasp_sequence:
                self._run_arm_sequence_then(
                    self.task1_pre_grasp_sequence, "task1_align"
                )
            else:
                self._enter("task1_align")
            return

        if self.state == "task1_align":
            if target is None:
                self.task1_depth_history.clear()
                self._enter("task1_scan_left")
                return
            if self._task1_is_target_centered(target):
                self._task1_stop()
                self._enter("task1_align_pause")
            else:
                self._task1_turn_toward_target(target)
            return

        if self.state == "task1_align_pause":
            self._task1_stop()
            if target is None:
                self.task1_depth_history.clear()
                self._enter("task1_scan_left")
                return
            if not self._task1_is_target_centered(target):
                self.task1_depth_history.clear()
                self._log_throttled(
                    "Task1 target drifted during align pause. Re-aligning.",
                    interval=0.5,
                )
                self._enter("task1_align")
                return
            if self._elapsed() >= self.task1_align_pause_seconds:
                self.task1_depth_history.clear()
                if target.distance_m > self.task1_near_depth_m:
                    self._enter("task1_approach_fast")
                else:
                    self._enter("task1_approach_slow")
            return

        if self.state == "task1_approach_fast":
            if target is None:
                self.task1_depth_history.clear()
                self._task1_stop()
                self._enter("task1_scan_left")
                return
            self._task1_approach_target(target, speed="fast")
            if target.distance_m <= self.task1_near_depth_m:
                self.task1_depth_history.clear()
                self._enter("task1_approach_slow")
            return

        if self.state == "task1_approach_slow":
            if target is None:
                self.task1_depth_history.clear()
                self._task1_stop()
                self._enter("task1_scan_left")
                return
            self._task1_approach_target(target, speed="slow")
            if not self._task1_is_target_centered(target):
                self.task1_depth_history.clear()
            elif (
                target.distance_m <= self.task1_pickup_trigger_distance_m
                and self._task1_depth_is_stable()
            ):
                self._task1_stop()
                self._enter("task1_depth_stable")
            elif self._task1_depth_is_stable():
                self._log_throttled(
                    "Task1 depth is stable but still too far for pickup: %.2f m > %.2f m"
                    % (target.distance_m, self.task1_pickup_trigger_distance_m),
                    interval=0.8,
                )
            return

        if self.state == "task1_depth_stable":
            self._task1_stop()
            if self._elapsed() >= 0.2:
                self._enter("task1_pickup")
            return

        if self.state == "task1_pickup":
            next_state = self._task1_post_pickup_state()
            if self.task1_pickup_strategy == "catch2":
                self._run_arm_then(self.pickup_arm_mode, next_state)
            else:
                self._run_arm_sequence_then(
                    self.task1_grip_sequence + self.task1_lift_sequence,
                    next_state,
                )
            return

        if self.state == "task1_return_home":
            if self._task1_drive_home_amcl():
                self._task1_stop()
                self._enter("task1_drop_down")
            return

        if self.state == "task1_drop_down":
            self._run_arm_sequence_then(self.task1_drop_sequence, "task1_release")
            return

        if self.state == "task1_release":
            self._run_arm_sequence_then(
                self.task1_release_sequence, self._task_complete_state()
            )

    def _tick_task2(self):
        target = self._task2_valid_target()

        if self.state == "task2_pre_grasp":
            self.task2_depth_history.clear()
            self.task2_latest_target = None
            self.task2_last_processed_target_stamp = 0.0
            self._task2_clear_lock_candidate()
            next_state = (
                "task2_pre_bridge_forward"
                if self.task2_pre_bridge_enabled and self.task2_pre_bridge_seconds > 0.0
                else self._task2_after_pre_bridge_state()
            )
            self._run_arm_sequence_then(self.task1_pre_grasp_sequence, next_state)
            return

        if self.state == "task2_pre_bridge_forward":
            if self._elapsed() < self.task2_pre_bridge_seconds:
                self._drive(self.task2_pre_bridge_action)
            else:
                self._drive("STOP")
                self._enter(self._task2_after_pre_bridge_state())
            return

        if self.state == "task2_nav_pre_entry":
            self._tick_task2_nav_to_pre_entry()
            return

        if self.state == "task2_nav_bridge_entry":
            self._tick_task2_nav_to_bridge_entry()
            return

        if self.state == "task2_align_bridge_yaw":
            self._rotate_to_yaw_deg(
                self.task2_bridge_entry_yaw_deg,
                self.task2_bridge_entry_yaw_tolerance_deg,
                "task2_bridge_mount",
            )
            return

        if self.state == "task2_bridge_mount":
            if self._elapsed() < self.task2_bridge_mount_seconds:
                self._drive(self.task2_bridge_mount_action)
            else:
                self._drive("STOP")
                self.task2_depth_history.clear()
                self._task2_clear_lock_candidate()
                if self.task2_bridge_pickup_mode == "scripted":
                    self._enter("task2_scripted_pickup_pause")
                else:
                    self._enter("task2_bridge_search")
            return

        if self.state == "task2_scripted_pickup_pause":
            self._task1_stop()
            if self._elapsed() >= self.task2_scripted_pickup_pause_seconds:
                self._enter("task2_pickup")
            return

        if self.state == "task2_bridge_search":
            if self._task2_should_lock_target(target):
                self.task2_depth_history.clear()
                self._task2_clear_lock_candidate()
                self._enter("task2_target_locked")
                return
            self._task2_drive_bridge_search_pattern()
            return

        if self.state == "task2_target_locked":
            self._task1_stop()
            self._enter("task2_align")
            return

        if self.state == "task2_align":
            if target is None:
                self.task2_depth_history.clear()
                self._task2_clear_lock_candidate()
                self._enter("task2_bridge_search")
                return
            if self._task2_is_target_centered(target):
                self._task1_stop()
                self._enter("task2_align_pause")
            else:
                self._task2_turn_toward_target(target)
            return

        if self.state == "task2_align_pause":
            self._task1_stop()
            if target is None:
                self.task2_depth_history.clear()
                self._task2_clear_lock_candidate()
                self._enter("task2_bridge_search")
                return
            if not self._task2_is_target_centered(target):
                self.task2_depth_history.clear()
                self._log_throttled(
                    "Task2 target drifted during align pause. Re-aligning.",
                    interval=0.5,
                )
                self._enter("task2_align")
                return
            if self._elapsed() >= self.task2_align_pause_seconds:
                self.task2_depth_history.clear()
                if target.distance_m > self.task2_near_depth_m:
                    self._enter("task2_approach_fast")
                else:
                    self._enter("task2_approach_slow")
            return

        if self.state == "task2_approach_fast":
            if target is None:
                self.task2_depth_history.clear()
                self._task1_stop()
                self._enter("task2_bridge_search")
                return
            self._task2_approach_target(target, speed="fast")
            if target.distance_m <= self.task2_near_depth_m:
                self.task2_depth_history.clear()
                self._enter("task2_approach_slow")
            return

        if self.state == "task2_approach_slow":
            if target is None:
                self.task2_depth_history.clear()
                self._task1_stop()
                self._enter("task2_bridge_search")
                return
            self._task2_approach_target(target, speed="slow")
            if not self._task2_is_target_centered(target):
                self.task2_depth_history.clear()
            elif (
                target.distance_m <= self.task2_pickup_trigger_distance_m
                and self._task2_depth_is_stable()
            ):
                self._task1_stop()
                self._enter("task2_depth_stable")
            elif self._task2_depth_is_stable():
                self._log_throttled(
                    "Task2 depth is stable but still too far for pickup: %.2f m > %.2f m"
                    % (target.distance_m, self.task2_pickup_trigger_distance_m),
                    interval=0.8,
                )
            return

        if self.state == "task2_depth_stable":
            self._task1_stop()
            if self._elapsed() >= 0.2:
                self._enter("task2_pickup")
            return

        if self.state == "task2_pickup":
            if self.task1_pickup_strategy == "catch2":
                self._run_arm_then(self.pickup_arm_mode, "task2_bridge_exit")
            else:
                self._run_arm_sequence_then(
                    self.task1_grip_sequence + self.task1_lift_sequence,
                    "task2_bridge_exit",
                )
            return

        if self.state == "task2_bridge_exit":
            if self._elapsed() < self.task2_bridge_exit_seconds:
                self._drive(self.task2_bridge_exit_action)
            else:
                self._drive("STOP")
                if self.task2_nav_return_staging_enabled:
                    self._enter("task2_nav_return_staging")
                else:
                    self._enter(self._task2_after_return_staging_state())
            return

        if self.state == "task2_nav_return_staging":
            self._tick_task2_nav_to_return_staging()
            return

        if self.state == "task2_return_escape":
            if self._elapsed() < self.task2_return_escape_seconds:
                self._drive(self.task2_return_escape_action)
            else:
                self._drive("STOP")
                self._enter(self._task2_after_return_escape_state())
            return

        if self.state == "task2_nav_return_rejoin":
            self._tick_task2_nav_to_return_rejoin()
            return

        if self.state == "task2_return_drop_zone":
            if self._task2_start_drop_zone_return():
                self._enter("recover")
            else:
                self._enter("task2_drop_down")
            return

        if self.state == "task2_drop_down":
            self._run_arm_sequence_then(self.task1_drop_sequence, "task2_release")
            return

        if self.state == "task2_release":
            self._run_arm_sequence_then(
                self.task1_release_sequence, self._task_complete_state()
            )
            return

    def _tick_task3(self):
        if self.state == "task3_start_preset":
            self._run_arm_sequence_then(
                self.task3_preset_sequence, self._task3_after_start_state()
            )
        elif self.state == "task3_pre_nav_forward":
            if self._elapsed() < self.task3_pre_nav_seconds:
                self._drive(self.task3_pre_nav_action)
            else:
                self._drive("STOP")
                self._enter("task3_nav_to_door")
        elif self.state == "task3_nav_to_door":
            self._tick_task3_nav_to_door()
        elif self.state == "task3_goal_yaw_align":
            self._rotate_to_task3_goal_yaw(self._task3_after_goal_yaw_align_state())
        elif self.state == "task3_arm_preset":
            self._run_arm_sequence_then(self.task3_preset_sequence, "task3_raise_hook")
        elif self.state == "task3_raise_hook":
            self._run_arm_sequence_then(
                self.task3_raise_sequence, "task3_contact_drive"
            )
        elif self.state == "task3_contact_drive":
            if self._elapsed() < self.task3_contact_drive_seconds:
                self._drive(self.task3_contact_drive_action)
            else:
                self._drive("STOP")
                self._enter(self._task3_after_contact_drive_state())
        elif self.state == "task3_pre_lower_yaw_nudge":
            if self.task3_pre_lower_yaw_target_deg is None:
                current_yaw_deg = self._current_yaw_deg()
                if current_yaw_deg is None:
                    self._drive("STOP")
                    self._log_throttled(
                        "Task3 waiting for AMCL pose before pre-lower yaw nudge."
                    )
                    return
                self.task3_pre_lower_yaw_target_deg = self._normalize_angle_deg(
                    current_yaw_deg + self.task3_pre_lower_yaw_offset_deg
                )
                self.get_logger().info(
                    "Task3 pre-lower yaw nudge target: %.2f deg"
                    % self.task3_pre_lower_yaw_target_deg
                )
            self._rotate_to_yaw_deg(
                self.task3_pre_lower_yaw_target_deg,
                self.task3_pre_lower_yaw_tolerance_deg,
                "task3_lower_hook",
            )
        elif self.state == "task3_lower_hook":
            self._run_arm_sequence_then(self.task3_lower_sequence, "task3_clear")
        elif self.state == "task3_door_search":
            self._search_until_seen(
                "task3_door_approach", search_action=self.task3_search_action
            )
        elif self.state == "task3_door_approach":
            self._servo_to_target(
                self.door_stop_distance_m,
                "task3_observe",
                search_action=self.task3_search_action,
            )
        elif self.state == "task3_observe":
            self._drive("STOP")
            if self._elapsed() >= self.observe_seconds:
                if self.task3_use_knob_detection:
                    self._enter("task3_knob_search")
                else:
                    self._enter("task3_unlock")
        elif self.state == "task3_knob_search":
            self._search_until_seen(
                "task3_knob_approach", search_action=self.task3_search_action
            )
        elif self.state == "task3_knob_approach":
            self._servo_to_target(
                self.knob_stop_distance_m,
                "task3_unlock",
                search_action=self.task3_search_action,
            )
        elif self.state == "task3_unlock":
            self._run_arm_sequence_then(
                self.task3_unlock_sequence, "task3_post_unlock"
            )
        elif self.state == "task3_post_unlock":
            self._run_arm_sequence_then(
                self.task3_post_unlock_sequence, "task3_clear"
            )
        elif self.state == "task3_clear":
            if self.task3_clear_until_manual_stop:
                self._drive(self.task3_clear_action)
                self._log_throttled(
                    "Task3 clear is running. Press Ctrl-C in this terminal to stop.",
                    interval=3.0,
                )
            elif self._elapsed() < self.clear_push_seconds:
                self._drive(self.task3_clear_action)
            else:
                self._enter(self._task_complete_state())

    def _tick_task3_nav_to_door(self):
        if not self.task3_goal_only_mode and self._target_info().found:
            self.nav_processing.reset_nav_process()
            self._enter("task3_door_approach")
            return

        action = self.nav_processing.get_action_from_nav2_plan_no_dynamic_p_2_p(
            goal_coordinates=self.task3_door_goal
        )
        self._drive(action)

        if self.nav_processing.get_finish_flag():
            self.nav_processing.reset_nav_process()
            if self.task3_goal_only_mode:
                self._enter("task3_goal_yaw_align")
            else:
                self._enter("task3_door_search")
            return

        distance_to_goal = self._distance_to_xy(self.task3_door_goal)
        if (
            distance_to_goal is not None
            and distance_to_goal <= self.task3_goal_tolerance_m
        ):
            self.nav_processing.reset_nav_process()
            if self.task3_goal_only_mode:
                self._enter("task3_goal_yaw_align")
            else:
                self._enter("task3_door_search")

    def _get_task3_target_yaw_deg(self):
        if self.task3_align_to_start_yaw and self.start_yaw_deg is not None:
            return self.start_yaw_deg
        return self.task3_goal_yaw_deg

    def _tick_task2_nav_to_bridge_entry(self):
        if not self._task2_goal_is_configured(self.task2_bridge_entry_goal):
            self._drive("STOP")
            self._log_throttled(
                "Task2 bridge entry goal is unset; aligning from current pose.",
                interval=2.0,
            )
            self._enter("task2_align_bridge_yaw")
            return

        action = self.nav_processing.get_action_from_nav2_plan_no_dynamic_p_2_p(
            goal_coordinates=self.task2_bridge_entry_goal
        )
        self._drive(action)

        if self.nav_processing.get_finish_flag():
            self.nav_processing.reset_nav_process()
            self._enter("task2_align_bridge_yaw")
            return

        distance_to_goal = self._distance_to_xy(self.task2_bridge_entry_goal)
        if (
            distance_to_goal is not None
            and distance_to_goal <= self.task2_bridge_entry_tolerance_m
        ):
            self.nav_processing.reset_nav_process()
            self._enter("task2_align_bridge_yaw")

    def _tick_task2_nav_to_pre_entry(self):
        if not self._task2_goal_is_configured(self.task2_pre_entry_goal):
            self._drive("STOP")
            self._log_throttled(
                "Task2 pre-entry goal is unset; continuing to bridge entry directly.",
                interval=2.0,
            )
            self._enter("task2_nav_bridge_entry")
            return

        action = self.nav_processing.get_action_from_nav2_plan_no_dynamic_p_2_p(
            goal_coordinates=self.task2_pre_entry_goal
        )
        self._drive(action)

        if self.nav_processing.get_finish_flag():
            self.nav_processing.reset_nav_process()
            self._enter("task2_nav_bridge_entry")
            return

        distance_to_goal = self._distance_to_xy(self.task2_pre_entry_goal)
        if (
            distance_to_goal is not None
            and distance_to_goal <= self.task2_pre_entry_tolerance_m
        ):
            self.nav_processing.reset_nav_process()
            self._enter("task2_nav_bridge_entry")

    def _tick_task2_nav_to_return_staging(self):
        if not self._task2_goal_is_configured(self.task2_return_staging_goal):
            self._drive("STOP")
            self._log_throttled(
                "Task2 return staging goal is unset; continuing to rejoin/drop-zone return.",
                interval=2.0,
            )
            self._enter(self._task2_after_return_staging_state())
            return

        action = self.nav_processing.get_action_from_nav2_plan_no_dynamic_p_2_p(
            goal_coordinates=self.task2_return_staging_goal
        )
        self._drive(action)

        if self.nav_processing.get_finish_flag():
            self.nav_processing.reset_nav_process()
            self._enter(self._task2_after_return_staging_state())
            return

        distance_to_goal = self._distance_to_xy(self.task2_return_staging_goal)
        if (
            distance_to_goal is not None
            and distance_to_goal <= self.task2_return_staging_tolerance_m
        ):
            self.nav_processing.reset_nav_process()
            self._enter(self._task2_after_return_staging_state())

    def _tick_task2_nav_to_return_rejoin(self):
        if not self._task2_goal_is_configured(self.task2_return_rejoin_goal):
            self._drive("STOP")
            self._log_throttled(
                "Task2 return rejoin goal is unset; returning to drop zone directly.",
                interval=2.0,
            )
            self._enter("task2_return_drop_zone")
            return

        action = self.nav_processing.get_action_from_nav2_plan_no_dynamic_p_2_p(
            goal_coordinates=self.task2_return_rejoin_goal
        )
        self._drive(action)

        if self.nav_processing.get_finish_flag():
            self.nav_processing.reset_nav_process()
            self._enter("task2_return_drop_zone")
            return

        distance_to_goal = self._distance_to_xy(self.task2_return_rejoin_goal)
        if (
            distance_to_goal is not None
            and distance_to_goal <= self.task2_return_rejoin_tolerance_m
        ):
            self.nav_processing.reset_nav_process()
            self._enter("task2_return_drop_zone")

    def _current_yaw_deg(self):
        pose_msg = self.get_latest_amcl_pose()
        if pose_msg is None:
            return None
        orientation = pose_msg.pose.pose.orientation
        return self._normalize_angle_deg(
            get_yaw_from_quaternion(orientation.z, orientation.w)
        )

    def _normalize_angle_deg(self, angle_deg):
        normalized = angle_deg % 360.0
        if normalized > 180.0:
            normalized -= 360.0
        return normalized

    def _normalize_angle_rad(self, angle_rad):
        while angle_rad > math.pi:
            angle_rad -= 2.0 * math.pi
        while angle_rad < -math.pi:
            angle_rad += 2.0 * math.pi
        return angle_rad

    def _rotate_to_yaw_deg(self, target_yaw_deg, tolerance_deg, next_state):
        current_yaw_deg = self._current_yaw_deg()
        if current_yaw_deg is None:
            self._drive("STOP")
            self._log_throttled("Waiting for AMCL pose before yaw alignment...")
            return

        yaw_error = self._normalize_angle_deg(target_yaw_deg - current_yaw_deg)
        if abs(yaw_error) <= tolerance_deg:
            self._drive("STOP")
            self._enter(next_state)
            return

        if yaw_error > 0.0:
            self._drive("COUNTERCLOCKWISE_ROTATION_SLOW")
        else:
            self._drive("CLOCKWISE_ROTATION_SLOW")

    def _rotate_to_task3_goal_yaw(self, next_state):
        self._rotate_to_yaw_deg(
            self._get_task3_target_yaw_deg(),
            self.task3_goal_yaw_tolerance_deg,
            next_state,
        )

    def _tick_recovery(self):
        next_state = self.recovery_complete_state or "done"
        goal_xy = self.recovery_goal_xy or self.start_xy
        goal_tolerance_m = self.recovery_goal_tolerance_m

        if not self.recovery_enabled:
            self._enter(next_state)
            return
        if goal_xy is None:
            self._log_throttled("No recovery goal available; skipping recovery.")
            self._enter(next_state)
            return
        if self.get_latest_amcl_pose() is None:
            self._log_throttled("Waiting for AMCL pose before recovery...")
            self._drive("STOP")
            return

        distance_to_goal = self._distance_to_xy(goal_xy)
        if (
            goal_tolerance_m is not None
            and distance_to_goal is not None
            and distance_to_goal <= goal_tolerance_m
        ):
            self.nav_processing.reset_nav_process()
            self._drive("STOP")
            self._enter(next_state)
            return

        if self._task1_recovery_avoid_obstacle():
            return

        action = self.nav_processing.get_action_from_nav2_plan_no_dynamic_p_2_p(
            goal_coordinates=goal_xy
        )
        self._drive(action)
        if self.nav_processing.get_finish_flag():
            self.nav_processing.reset_nav_process()
            self._enter(next_state)

    def _reset_recovery_avoidance_state(self):
        self.recovery_avoiding_obstacle = False
        self.recovery_avoid_started_at = None
        self.recovery_avoid_started_center_m = None
        self.recovery_avoid_best_center_m = None
        self.recovery_avoid_turn_sign = 1.0
        self.recovery_escape_until_at = None

    def _task1_pre_tick(self):
        self._task1_sample_home_pose()
        self._task1_refresh_target_cache()

    def _task2_pre_tick(self):
        self._task2_refresh_target_cache()

    def _task1_sample_home_pose(self):
        pose_msg = self.latest_amcl_pose
        if pose_msg is None:
            return

        position = pose_msg.pose.pose.position
        orientation = pose_msg.pose.pose.orientation
        if not (math.isfinite(position.x) and math.isfinite(position.y)):
            return

        yaw_rad = math.radians(get_yaw_from_quaternion(orientation.z, orientation.w))
        now = time.monotonic()
        self.task1_home_pose_samples.append((now, position.x, position.y, yaw_rad))

    def _task1_refresh_target_cache(self):
        msg = self.get_latest_yolo_target_info()
        stamp_s = getattr(self, "latest_yolo_target_info_at", None)
        if msg is None or stamp_s is None or len(msg.data) < 3:
            return
        if stamp_s <= self.task1_last_processed_target_stamp:
            return

        self.task1_last_processed_target_stamp = stamp_s
        found = float(msg.data[0]) >= 0.5
        distance_m = float(msg.data[1])
        delta_x_px = float(msg.data[2])

        if not found or distance_m <= 0.0:
            return
        if not (math.isfinite(distance_m) and math.isfinite(delta_x_px)):
            return

        obs = Task1TargetObservation(distance_m, delta_x_px, stamp_s)
        if (
            self.task1_latest_target is not None
            and stamp_s - self.task1_latest_target.stamp_s <= self.task1_target_timeout_s
        ):
            alpha = self.TASK1_TARGET_SMOOTHING_ALPHA
            obs = Task1TargetObservation(
                distance_m=alpha * distance_m
                + (1.0 - alpha) * self.task1_latest_target.distance_m,
                delta_x_px=alpha * delta_x_px
                + (1.0 - alpha) * self.task1_latest_target.delta_x_px,
                stamp_s=stamp_s,
            )

        self.task1_latest_target = obs
        self.task1_depth_history.append((stamp_s, obs.distance_m))

    def _task2_refresh_target_cache(self):
        msg = self.get_latest_yolo_target_info()
        stamp_s = getattr(self, "latest_yolo_target_info_at", None)
        if msg is None or stamp_s is None or len(msg.data) < 3:
            return
        if stamp_s <= self.task2_last_processed_target_stamp:
            return

        self.task2_last_processed_target_stamp = stamp_s
        found = float(msg.data[0]) >= 0.5
        distance_m = float(msg.data[1])
        delta_x_px = float(msg.data[2])

        if not found or distance_m <= 0.0:
            return
        if distance_m > self.task2_detect_depth_m:
            return
        if not (math.isfinite(distance_m) and math.isfinite(delta_x_px)):
            return

        obs = Task1TargetObservation(distance_m, delta_x_px, stamp_s)
        if (
            self.task2_latest_target is not None
            and stamp_s - self.task2_latest_target.stamp_s <= self.task2_target_timeout_s
        ):
            alpha = self.TASK1_TARGET_SMOOTHING_ALPHA
            obs = Task1TargetObservation(
                distance_m=alpha * distance_m
                + (1.0 - alpha) * self.task2_latest_target.distance_m,
                delta_x_px=alpha * delta_x_px
                + (1.0 - alpha) * self.task2_latest_target.delta_x_px,
                stamp_s=stamp_s,
            )

        self.task2_latest_target = obs
        self.task2_depth_history.append((stamp_s, obs.distance_m))

    def _task1_valid_target(self):
        if self.task1_latest_target is None:
            return None
        if time.monotonic() - self.task1_latest_target.stamp_s > self.task1_target_timeout_s:
            return None
        return self.task1_latest_target

    def _task2_valid_target(self):
        if self.task2_latest_target is None:
            return None
        if time.monotonic() - self.task2_latest_target.stamp_s > self.task2_target_timeout_s:
            return None
        return self.task2_latest_target

    def _task1_clear_lock_candidate(self):
        self.task1_lock_candidate = None
        self.task1_lock_candidate_started_at = None

    def _task2_clear_lock_candidate(self):
        self.task2_lock_candidate = None
        self.task2_lock_candidate_started_at = None

    def _task1_should_lock_target(self, target):
        if target is None or target.distance_m > self.task1_search_lock_depth_m:
            self._task1_clear_lock_candidate()
            return False

        now = time.monotonic()
        if self.task1_lock_candidate is None or self.task1_lock_candidate_started_at is None:
            self.task1_lock_candidate = target
            self.task1_lock_candidate_started_at = now
            return False

        delta_jump_px = abs(target.delta_x_px - self.task1_lock_candidate.delta_x_px)
        distance_jump_m = abs(target.distance_m - self.task1_lock_candidate.distance_m)
        if (
            delta_jump_px > max(self.task1_align_deadband_px * 3.0, 90.0)
            or distance_jump_m > 0.60
        ):
            if (
                target.distance_m
                < self.task1_lock_candidate.distance_m
                - self.task1_lock_switch_closer_margin_m
            ):
                self.task1_lock_candidate = target
                self.task1_lock_candidate_started_at = now
            return False

        self.task1_lock_candidate = target
        return now - self.task1_lock_candidate_started_at >= self.task1_lock_confirm_seconds

    def _task2_should_lock_target(self, target):
        if target is None or target.distance_m > self.task2_search_lock_depth_m:
            self._task2_clear_lock_candidate()
            return False

        now = time.monotonic()
        if self.task2_lock_candidate is None or self.task2_lock_candidate_started_at is None:
            self.task2_lock_candidate = target
            self.task2_lock_candidate_started_at = now
            return False

        delta_jump_px = abs(target.delta_x_px - self.task2_lock_candidate.delta_x_px)
        distance_jump_m = abs(target.distance_m - self.task2_lock_candidate.distance_m)
        if (
            delta_jump_px > max(self.task2_align_deadband_px * 3.0, 90.0)
            or distance_jump_m > 0.60
        ):
            self.task2_lock_candidate = target
            self.task2_lock_candidate_started_at = now
            return False

        self.task2_lock_candidate = target
        return now - self.task2_lock_candidate_started_at >= self.task1_lock_confirm_seconds

    def _task1_log_search_health(self, target):
        if target is not None:
            self._log_throttled(
                "Task1 target seen but not locked: depth=%.2f m, dx=%.1f px%s"
                % (
                    target.distance_m,
                    target.delta_x_px,
                    " (too far for lock)"
                    if target.distance_m > self.task1_search_lock_depth_m
                    else "",
                ),
                interval=2.0,
            )
            return

        target_info_age = None
        if getattr(self, "latest_yolo_target_info_at", None) is not None:
            target_info_age = time.monotonic() - self.latest_yolo_target_info_at

        if target_info_age is None:
            self._log_throttled(
                "Task1 waiting for /yolo/target_info from yolo_example_pkg.",
                interval=2.0,
            )
            return

        if target_info_age > self.task1_target_timeout_s:
            self._log_throttled(
                "Task1 /yolo/target_info is stale for %.1f s." % target_info_age,
                interval=2.0,
            )
            return

        self._log_throttled(
            "Task1 YOLO is active but bear is not currently locked.",
            interval=2.0,
        )

    def _task1_average_recent_home_pose(self):
        now = time.monotonic()
        samples = [
            (x, y, yaw)
            for stamp_s, x, y, yaw in self.task1_home_pose_samples
            if now - stamp_s <= self.task1_home_pose_sample_window_s
        ]
        if len(samples) < 3:
            return None

        avg_x = sum(sample[0] for sample in samples) / len(samples)
        avg_y = sum(sample[1] for sample in samples) / len(samples)
        sin_sum = sum(math.sin(sample[2]) for sample in samples)
        cos_sum = sum(math.cos(sample[2]) for sample in samples)
        avg_yaw = math.atan2(sin_sum, cos_sum)
        return (avg_x, avg_y, avg_yaw)

    def _task1_current_pose(self):
        pose_msg = self.latest_amcl_pose
        if pose_msg is None:
            return None

        position = pose_msg.pose.pose.position
        orientation = pose_msg.pose.pose.orientation
        if not (math.isfinite(position.x) and math.isfinite(position.y)):
            return None

        yaw_rad = math.radians(get_yaw_from_quaternion(orientation.z, orientation.w))
        return (position.x, position.y, yaw_rad)

    def _task1_front_obstacle(self):
        scan_msg = self.latest_lidar
        if scan_msg is None:
            return False

        ranges = list(scan_msg.ranges)
        if not ranges:
            return False

        count = len(ranges)
        front_indices = list(range(0, min(16, count))) + list(
            range(max(0, count - 15), count)
        )
        valid = [
            ranges[i]
            for i in front_indices
            if math.isfinite(ranges[i]) and ranges[i] > 0.0
        ]
        return bool(valid and min(valid) < self.TASK1_OBSTACLE_STOP_DISTANCE_M)

    def _task1_is_target_centered(self, target):
        return abs(target.delta_x_px) <= self.task1_align_deadband_px

    def _task1_target_align_rotate_speed(self, target):
        error_px = abs(target.delta_x_px)
        if error_px <= self.task1_align_deadband_px:
            return 0.0

        full_error_px = max(self.task1_align_deadband_px * 4.0, 1.0)
        if full_error_px <= self.task1_align_deadband_px:
            return abs(self.task1_rotate_wheel_speed)

        ratio = (error_px - self.task1_align_deadband_px) / (
            full_error_px - self.task1_align_deadband_px
        )
        ratio = max(0.0, min(1.0, ratio))
        min_speed = min(
            abs(self.task1_align_rotate_min_speed), abs(self.task1_rotate_wheel_speed)
        )
        max_speed = abs(self.task1_rotate_wheel_speed)
        return min_speed + ratio * (max_speed - min_speed)

    def _task1_turn_toward_target(self, target):
        rotate_speed = self._task1_target_align_rotate_speed(target)
        if rotate_speed <= 0.0:
            self._task1_stop()
            return

        if target.delta_x_px < 0.0:
            self._task1_rotate_left(rotate_speed)
        else:
            self._task1_rotate_right(rotate_speed)

    def _task1_approach_target(self, target, speed="slow"):
        if self._task1_front_obstacle():
            self._task1_turn_toward_target(target)
            self._log_throttled(
                "Task1 front obstacle detected during approach; rotating only.",
                interval=0.8,
            )
            return

        if not self._task1_is_target_centered(target):
            self._task1_turn_toward_target(target)
            return

        if speed == "fast":
            self._task1_forward_value(self.task1_fast_wheel_speed)
        else:
            self._task1_forward_value(self.task1_slow_wheel_speed)

    def _task1_depth_is_stable(self):
        now = time.monotonic()
        samples = [
            depth_m
            for stamp_s, depth_m in self.task1_depth_history
            if now - stamp_s <= self.task1_depth_stable_window_s
        ]
        if len(samples) < 4:
            return False
        return max(samples) - min(samples) <= self.task1_depth_stable_delta_m

    def _task2_is_target_centered(self, target):
        return abs(target.delta_x_px) <= self.task2_align_deadband_px

    def _task2_target_align_rotate_speed(self, target):
        error_px = abs(target.delta_x_px)
        if error_px <= self.task2_align_deadband_px:
            return 0.0

        full_error_px = max(self.task2_align_deadband_px * 4.0, 1.0)
        if full_error_px <= self.task2_align_deadband_px:
            return abs(self.task2_rotate_wheel_speed)

        ratio = (error_px - self.task2_align_deadband_px) / (
            full_error_px - self.task2_align_deadband_px
        )
        ratio = max(0.0, min(1.0, ratio))
        min_speed = min(
            abs(self.task2_align_rotate_min_speed), abs(self.task2_rotate_wheel_speed)
        )
        max_speed = abs(self.task2_rotate_wheel_speed)
        return min_speed + ratio * (max_speed - min_speed)

    def _task2_turn_toward_target(self, target):
        rotate_speed = self._task2_target_align_rotate_speed(target)
        if rotate_speed <= 0.0:
            self._task1_stop()
            return

        if target.delta_x_px < 0.0:
            self._task1_rotate_left(rotate_speed)
        else:
            self._task1_rotate_right(rotate_speed)

    def _task2_approach_target(self, target, speed="slow"):
        if self._task1_front_obstacle():
            self._task2_turn_toward_target(target)
            self._log_throttled(
                "Task2 front obstacle detected during bridge approach; rotating only.",
                interval=0.8,
            )
            return

        if not self._task2_is_target_centered(target):
            self._task2_turn_toward_target(target)
            return

        if speed == "fast":
            self._task1_forward_value(self.task2_fast_wheel_speed)
        else:
            self._task1_forward_value(self.task2_slow_wheel_speed)

    def _task2_depth_is_stable(self):
        now = time.monotonic()
        samples = [
            depth_m
            for stamp_s, depth_m in self.task2_depth_history
            if now - stamp_s <= self.task2_depth_stable_window_s
        ]
        if len(samples) < 4:
            return False
        return max(samples) - min(samples) <= self.task2_depth_stable_delta_m

    def _task2_bridge_search_cycle_s(self):
        return max(
            0.0,
            self.task2_bridge_scan_left_seconds
            + self.task2_bridge_scan_right_seconds
            + self.task2_bridge_nudge_forward_seconds,
        )

    def _task2_drive_bridge_search_pattern(self):
        cycle_s = self._task2_bridge_search_cycle_s()
        if cycle_s <= 0.0:
            self._task1_rotate_left(self.task2_rotate_wheel_speed)
            return

        phase_s = self._elapsed() % cycle_s
        left_end_s = self.task2_bridge_scan_left_seconds
        right_end_s = left_end_s + self.task2_bridge_scan_right_seconds

        if phase_s < left_end_s:
            self._task1_rotate_left(self.task2_rotate_wheel_speed)
            return
        if phase_s < right_end_s:
            self._task1_rotate_right(self.task2_rotate_wheel_speed)
            return

        if self._task1_front_obstacle():
            self._task1_turn_toward_open_space(self.task2_rotate_wheel_speed)
            self._log_throttled(
                "Task2 bridge search saw a front obstacle; turning toward clearance.",
                interval=0.8,
            )
            return

        self._task1_forward_value(self.task2_slow_wheel_speed)

    def _task2_goal_is_configured(self, goal_xy):
        if goal_xy is None or len(goal_xy) < 2:
            return False
        return abs(float(goal_xy[0])) > 1e-6 or abs(float(goal_xy[1])) > 1e-6

    def _task2_start_drop_zone_return(self):
        goal_xy = None
        goal_tolerance_m = self.task1_home_tolerance_m
        if self.task1_use_drop_goal:
            goal_xy = list(self.task1_drop_goal)
            goal_tolerance_m = self.task1_drop_goal_tolerance_m
        elif self.start_xy is not None:
            goal_xy = list(self.start_xy)
            if self.task1_home_pose is not None:
                goal_xy = [self.task1_home_pose[0], self.task1_home_pose[1]]

        if goal_xy is None:
            self._log_throttled(
                "Task2 has no drop-zone or home XY; releasing at current pose.",
                interval=2.0,
            )
            return False

        self.recovery_goal_xy = list(goal_xy)
        self.recovery_goal_tolerance_m = goal_tolerance_m
        self.recovery_complete_state = "task2_drop_down"
        return True

    def _task1_post_pickup_state(self):
        if self.task1_return_mode == "amcl_home":
            return "task1_return_home"

        goal_xy = None
        goal_tolerance_m = self.task1_home_tolerance_m
        if self.task1_use_drop_goal:
            goal_xy = list(self.task1_drop_goal)
            goal_tolerance_m = self.task1_drop_goal_tolerance_m
        else:
            goal_xy = self.start_xy
            if self.task1_home_pose is not None:
                goal_xy = [self.task1_home_pose[0], self.task1_home_pose[1]]

        if goal_xy is None:
            self._log_throttled(
                "Task1 has no home XY for Nav2 return; dropping at current pose.",
                interval=2.0,
            )
            return "task1_drop_down"

        self.recovery_goal_xy = list(goal_xy)
        self.recovery_goal_tolerance_m = goal_tolerance_m
        self.recovery_complete_state = "task1_drop_down"
        return "recover"

    def _task1_drive_home_amcl(self):
        pose = self._task1_current_pose()
        if pose is None or self.task1_home_pose is None:
            self._task1_stop()
            self._log_throttled(
                "Task1 waiting for AMCL/home pose before AMCL return.",
                interval=1.0,
            )
            return False

        x, y, yaw = pose
        home_x, home_y, _ = self.task1_home_pose
        dx = home_x - x
        dy = home_y - y
        distance = math.hypot(dx, dy)

        if distance <= self.task1_home_tolerance_m:
            return True

        target_yaw = math.atan2(dy, dx)
        yaw_error = self._normalize_angle_rad(target_yaw - yaw)

        if abs(yaw_error) > self.task1_yaw_tolerance_rad:
            if yaw_error > 0.0:
                self._task1_rotate_left(self.task1_rotate_wheel_speed)
            else:
                self._task1_rotate_right(self.task1_rotate_wheel_speed)
            return False

        if self._task1_front_obstacle():
            self._task1_rotate_left(self.task1_rotate_wheel_speed)
            self._log_throttled(
                "Task1 obstacle detected on AMCL-home return; rotating only.",
                interval=0.8,
            )
            return False

        self._task1_forward_value(self.task1_return_home_wheel_speed)
        return False

    def _task1_publish_wheels(self, left_value, right_value):
        self.publish_raw_car_control(
            [left_value, right_value, left_value, right_value],
            publish_rear=True,
            publish_front=True,
        )

    def _task1_front_clearances(self):
        scan_msg = self.latest_lidar
        if scan_msg is None:
            return None

        ranges = list(scan_msg.ranges)
        if not ranges:
            return None

        count = len(ranges)
        center_width = min(8, max(1, count // 32))
        side_inner = min(count, center_width)
        side_outer = min(count, center_width + max(8, count // 24))

        front_center_indices = list(range(0, center_width)) + list(
            range(max(0, count - center_width), count)
        )
        front_left_indices = list(range(side_inner, side_outer))
        front_right_indices = list(range(max(0, count - side_outer), max(0, count - side_inner)))

        def sector_min(indices):
            values = [
                float(ranges[i])
                for i in indices
                if math.isfinite(ranges[i]) and float(ranges[i]) > 0.0
            ]
            if not values:
                return None
            return min(values)

        center_min = sector_min(front_center_indices)
        left_min = sector_min(front_left_indices)
        right_min = sector_min(front_right_indices)
        available = [
            value for value in [center_min, left_min, right_min] if value is not None
        ]
        if not available:
            return None

        return {
            "front_center_min": center_min,
            "left_min": left_min,
            "right_min": right_min,
            "front_min": min(available),
        }

    def _task1_turn_toward_open_space(self, speed_value=None):
        clearances = self._task1_front_clearances()
        speed = self.task1_rotate_wheel_speed if speed_value is None else speed_value
        if clearances is None:
            self._task1_rotate_left(speed)
            return

        left_min = clearances["left_min"]
        right_min = clearances["right_min"]
        if left_min is None and right_min is not None:
            self._task1_rotate_right(speed)
        elif right_min is None and left_min is not None:
            self._task1_rotate_left(speed)
        elif left_min is not None and right_min is not None and right_min > left_min:
            self._task1_rotate_right(speed)
        else:
            self._task1_rotate_left(speed)

    def _task1_recovery_avoid_obstacle(self):
        clearances = self._task1_front_clearances()
        if clearances is None:
            self._reset_recovery_avoidance_state()
            return False

        center_min = clearances["front_center_min"]
        front_block_distance = (
            center_min if center_min is not None else clearances["front_min"]
        )
        if front_block_distance is None:
            self._reset_recovery_avoidance_state()
            return False
        if front_block_distance >= self.task1_return_obstacle_stop_distance_m:
            self._reset_recovery_avoidance_state()
            return False

        now = time.monotonic()

        left_min = clearances["left_min"]
        right_min = clearances["right_min"]
        turn_left = True
        if left_min is None and right_min is not None:
            turn_left = False
        elif left_min is not None and right_min is not None:
            turn_left = left_min >= right_min
        turn_sign = 1.0 if turn_left else -1.0

        if not self.recovery_avoiding_obstacle:
            self.nav_processing.reset_nav_process()
            self.recovery_avoiding_obstacle = True
            self.recovery_avoid_started_at = now
            self.recovery_avoid_started_center_m = front_block_distance
            self.recovery_avoid_best_center_m = front_block_distance
            self.recovery_avoid_turn_sign = turn_sign
            self.recovery_escape_until_at = None
        else:
            self.recovery_avoid_best_center_m = max(
                self.recovery_avoid_best_center_m or front_block_distance,
                front_block_distance,
            )

        if self.recovery_escape_until_at is not None and now < self.recovery_escape_until_at:
            turn_value = abs(self.task1_return_avoid_turn_speed) * self.recovery_avoid_turn_sign
            self._task1_drive_arc(
                -abs(self.task1_return_escape_reverse_speed), turn_value
            )
            self._log_throttled(
                "Recovery escape reverse: center=%.2f m, left=%s, right=%s"
                % (
                    front_block_distance,
                    "None" if left_min is None else "%.2f" % left_min,
                    "None" if right_min is None else "%.2f" % right_min,
                ),
                interval=0.8,
            )
            return True

        if self.recovery_escape_until_at is not None and now >= self.recovery_escape_until_at:
            self.recovery_escape_until_at = None
            self.recovery_avoid_started_at = now
            self.recovery_avoid_started_center_m = front_block_distance
            self.recovery_avoid_best_center_m = front_block_distance

        if (
            self.recovery_avoid_started_at is not None
            and now - self.recovery_avoid_started_at >= self.task1_return_avoid_stuck_seconds
            and self.recovery_avoid_best_center_m is not None
            and self.recovery_avoid_started_center_m is not None
            and self.recovery_avoid_best_center_m
            < self.recovery_avoid_started_center_m
            + self.task1_return_avoid_clearance_gain_m
        ):
            self.nav_processing.reset_nav_process()
            self.recovery_escape_until_at = (
                now + self.task1_return_escape_reverse_seconds
            )
            turn_value = abs(self.task1_return_avoid_turn_speed) * self.recovery_avoid_turn_sign
            self._task1_drive_arc(
                -abs(self.task1_return_escape_reverse_speed), turn_value
            )
            self._log_throttled(
                "Recovery stuck; backing out. center=%.2f m, left=%s, right=%s"
                % (
                    front_block_distance,
                    "None" if left_min is None else "%.2f" % left_min,
                    "None" if right_min is None else "%.2f" % right_min,
                ),
                interval=0.8,
            )
            return True

        turn_value = abs(self.task1_return_avoid_turn_speed) * self.recovery_avoid_turn_sign
        self._task1_drive_arc(self.task1_return_avoid_forward_speed, turn_value)
        self._log_throttled(
            "Recovery obstacle avoidance: center=%.2f m, left=%s, right=%s"
            % (
                front_block_distance,
                "None" if left_min is None else "%.2f" % left_min,
                "None" if right_min is None else "%.2f" % right_min,
            ),
            interval=0.8,
        )
        return True

    def _task1_stop(self):
        self._task1_publish_wheels(0.0, 0.0)

    def _task1_forward_value(self, value):
        self._task1_publish_wheels(float(value), float(value))

    def _task1_drive_arc(self, forward_value, turn_value):
        left = float(forward_value) - float(turn_value)
        right = float(forward_value) + float(turn_value)
        max_allowed = max(
            abs(self.task1_fast_wheel_speed),
            abs(self.task1_rotate_wheel_speed),
            1.0,
        )
        max_seen = max(abs(left), abs(right), 1.0)
        if max_seen > max_allowed:
            scale = max_allowed / max_seen
            left *= scale
            right *= scale
        self._task1_publish_wheels(left, right)

    def _task1_rotate_left(self, speed_value=None):
        value = abs(speed_value) if speed_value is not None else abs(
            self.task1_rotate_wheel_speed
        )
        self._task1_publish_wheels(-value, value)

    def _task1_rotate_right(self, speed_value=None):
        value = abs(speed_value) if speed_value is not None else abs(
            self.task1_rotate_wheel_speed
        )
        self._task1_publish_wheels(value, -value)

    def _search_until_seen(self, next_state, search_action="CLOCKWISE_ROTATION_SLOW"):
        if self._target_info().found:
            self._enter(next_state)
        else:
            self._drive(search_action)

    def _servo_to_target(
        self, stop_distance_m, next_state, search_action="CLOCKWISE_ROTATION_SLOW"
    ):
        info = self._target_info()
        if not info.found:
            self._drive(search_action)
            return

        if abs(info.delta_x_px) > self.align_deadband_px:
            if info.delta_x_px > 0:
                self._drive("CLOCKWISE_ROTATION_SLOW")
            else:
                self._drive("COUNTERCLOCKWISE_ROTATION_SLOW")
            return

        if 0.0 < info.distance_m <= stop_distance_m:
            self._drive("STOP")
            self._enter(next_state)
            return

        self._drive("FORWARD_SLOW")

    def _depth_lane_follow(self, search_when_blocked):
        depths = self._camera_depths()
        if not depths:
            self._drive(
                "FORWARD_SLOW" if not search_when_blocked else "CLOCKWISE_ROTATION_SLOW"
            )
            return

        left = self._valid_depths(depths[:7])
        center = self._valid_depths(depths[7:13])
        right = self._valid_depths(depths[13:])
        center_min = min(center) if center else 0.0
        left_min = min(left) if left else 0.0
        right_min = min(right) if right else 0.0

        if center_min > 0.8:
            self._drive("FORWARD_SLOW")
        elif left_min > right_min:
            self._drive("COUNTERCLOCKWISE_ROTATION_SLOW")
        elif right_min > left_min:
            self._drive("CLOCKWISE_ROTATION_SLOW")
        else:
            self._drive("CLOCKWISE_ROTATION_SLOW" if search_when_blocked else "STOP")

    def _run_arm_then(self, mode, next_state):
        self._run_arm_sequence_then([mode], next_state)

    def _run_arm_sequence_then(self, modes, next_state):
        sequence = [mode for mode in modes if mode]
        if not sequence:
            self._enter(next_state)
            return

        self._drive("STOP")
        if not self.arm_sequence_modes:
            self.arm_sequence_modes = list(sequence)
            self.arm_sequence_index = 0

        current_mode = self.arm_sequence_modes[self.arm_sequence_index]
        if self.arm_result_future is None:
            if self.arm_goal_future is None:
                self._start_arm_action(current_mode)
            return
        if not self.arm_result_future.done():
            return

        try:
            result = self.arm_result_future.result().result
        except Exception as exc:
            self.get_logger().error(
                "Arm action %s failed with exception: %s" % (current_mode, exc)
            )
            self._enter(next_state)
            return

        if result.success:
            self.get_logger().info(
                "Arm action %s completed: %s" % (current_mode, result.message)
            )
        else:
            self.get_logger().warn(
                "Arm action %s failed: %s" % (current_mode, result.message)
            )

        self.arm_goal_future = None
        self.arm_result_future = None
        self.pending_arm_mode = None
        self.arm_sequence_index += 1
        if self.arm_sequence_index >= len(self.arm_sequence_modes):
            self._enter(next_state)

    def _distance_to_xy(self, goal_xy):
        pose_msg = self.get_latest_amcl_pose()
        if pose_msg is None or goal_xy is None:
            return None

        position = pose_msg.pose.pose.position
        if not (math.isfinite(position.x) and math.isfinite(position.y)):
            return None

        return math.hypot(goal_xy[0] - position.x, goal_xy[1] - position.y)

    def _start_arm_action(self, mode):
        if not self.arm_client.wait_for_server(timeout_sec=0.2):
            self._log_throttled("Waiting for arm_action_server...")
            return
        goal = ArmGoal.Goal()
        goal.mode = mode
        self.pending_arm_mode = mode
        self.arm_goal_future = self.arm_client.send_goal_async(goal)
        self.arm_goal_future.add_done_callback(self._arm_goal_response)

    def _arm_goal_response(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().warn("Arm goal was rejected.")
            self.arm_goal_future = None
            self.arm_result_future = None
            return
        self.arm_result_future = goal_handle.get_result_async()

    def _target_info(self):
        msg = self.get_latest_yolo_target_info()
        if msg is None or len(msg.data) < 3:
            return TargetInfo(False, 0.0, 0.0)
        found = bool(int(msg.data[0]))
        distance = float(msg.data[1])
        delta_x = float(msg.data[2])
        return TargetInfo(found, distance, delta_x)

    def _camera_depths(self):
        msg = self.get_latest_camera_x_multi_depth()
        if msg is None:
            return []
        return list(msg.data)

    def _valid_depths(self, values):
        return [float(v) for v in values if float(v) > 0.0 and math.isfinite(float(v))]

    def _drive(self, action):
        self.publish_car_control(action, publish_rear=True, publish_front=True)

    def _log_throttled(self, message, interval=2.0):
        now = time.monotonic()
        if now - self._last_status_log_at >= interval:
            self.get_logger().info(message)
            self._last_status_log_at = now


def main(args=None):
    rclpy.init(args=args)
    node = FinalTaskController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish_car_control("STOP", publish_rear=True, publish_front=True)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
