from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('pause', default_value='true'),

        Node(
            package='dual_arm_control_py',
            executable='e_pause_play',
            name='pause_play',
            output='screen',
            parameters=[{
                'pause': LaunchConfiguration('pause')
            }]
        )
    ])
