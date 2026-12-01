from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    package_share = get_package_share_directory("pros_car_py")
    default_params_file = os.path.join(package_share, "config", "final_tasks.yaml")

    task_arg = DeclareLaunchArgument(
        "task",
        default_value="task3",
        description="Which final-project task to run: task1, task2, task3, or all.",
    )
    params_arg = DeclareLaunchArgument(
        "params_file",
        default_value=default_params_file,
        description="ROS2 params file for final task controller tuning.",
    )

    final_task_node = Node(
        package="pros_car_py",
        executable="final_task_controller",
        name="RosCommunicator",
        output="screen",
        parameters=[
            LaunchConfiguration("params_file"),
            {"task": LaunchConfiguration("task")},
        ],
    )

    return LaunchDescription([task_arg, params_arg, final_task_node])
