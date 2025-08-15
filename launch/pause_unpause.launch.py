from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('pause_unpause', default_value='true'),

        Node(
            package='dual_arm_control_py',
            executable='e_pause_unpause',
            name='pause_unpause',
            output='screen',
            parameters=[{
                'pause_unpause': LaunchConfiguration('pause_unpause')
            }]
        )
    ])
