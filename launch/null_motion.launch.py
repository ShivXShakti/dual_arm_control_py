from launch import LaunchDescription
from launch_ros.actions import Node
import os
from ament_index_python.packages import get_package_share_directory    

def generate_launch_description():
    config_file = os.path.join(
        get_package_share_directory('dual_arm_control_py'),
        'config',
        'planner_config.yaml'
    )
    return LaunchDescription([
        Node(
            package='dual_arm_control_py',
            executable='screw_bottle_insert_null_motion_fpc',
            name='position_commander',
            output='screen',
            parameters=[config_file]  # relative to install space
        )
    ])
