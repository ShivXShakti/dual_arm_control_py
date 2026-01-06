from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'dual_arm_control_py'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='cstar',
    maintainer_email='kuldeeplakhansons@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    #tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'e_pick_place = dual_arm_control_py.e_pick_place:main', 
            'e_assembly = dual_arm_control_py.e_assembly:main', 
            'e_assembly_null_motion = dual_arm_control_py.e_assembly_null_motion:main', 
            'e_egg = dual_arm_control_py.e_egg:main', 
            'e_ellipse_motion = dual_arm_control_py.e_ellipse_motion:main', 
            'e_pause_unpause = dual_arm_control_py.e_pause_unpause:main',
            'e_torque_test = dual_arm_control_py.e_torque_test:main',
            'e_box = dual_arm_control_py.e_box:main',
            'e_pushpa = dual_arm_control_py.e_pushpa:main',
            'e_vision_test = dual_arm_control_py.e_vision_test:main',
            'e_llm_ros = dual_arm_control_py.llm_ros:main',
            'moveit_control = dual_arm_control_py.moveit_control:main',
            'moveit_control_hw = dual_arm_control_py.moveit_control_hw:main',
            'e_effort_test = dual_arm_control_py.e_effort_test:main',
            'e_admittance = dual_arm_control_py.e_admittance:main',
            'e_admittance_dynamic = dual_arm_control_py.e_admittance_dynamic:main',
            'e_pose_config_test = dual_arm_control_py.e_pose_config_test:main',
            
            

            'e_fts = dual_arm_control_py.fts:main', 

            'dh_fpc = dual_arm_control_py.dh_fpc:main',
            'screw_fpc = dual_arm_control_py.screw_fpc:main',
            'home_screw_hwc = dual_arm_control_py.home_screw_hwc:main',
            'home_screw_fpc = dual_arm_control_py.home_screw_fpc:main',
            'screw_pick_place_fpc = dual_arm_control_py.screw_pick_place_fpc:main',
            'dynamic_task_pick_place_fpc = dual_arm_control_py.dynamic_task_pick_place_fpc:main',
            'tasks_from_csv_fpc = dual_arm_control_py.tasks_from_csv_fpc:main',
            'angles_from_csv_fpc = dual_arm_control_py.angles_from_csv_fpc:main',
            'screw_cylinder_hole_fpc = dual_arm_control_py.screw_cylinder_hole_fpc:main',
            'dh_cylinder_hole_fpc = dual_arm_control_py.dh_cylinder_hole_fpc:main',
            'screw_cylinder_pickplace_fpc = dual_arm_control_py.screw_cylinder_pickplace_fpc:main',
            'screw_box_pickplace_fpc = dual_arm_control_py.screw_box_pickplace_fpc:main',
            'screw_bottle_insert_fpc = dual_arm_control_py.screw_bottle_insert_fpc:main',
            'screw_offset_fpc = dual_arm_control_py.screw_offset_fpc:main', 
            'screw_bottle_insert_offset_fpc = dual_arm_control_py.screw_bottle_insert_offset_fpc:main',
            'screw_bottle_insert_null_motion_fpc = dual_arm_control_py.screw_bottle_insert_null_motion_fpc:main', 
            'screw_bottle_insert_offset_hwc = dual_arm_control_py.screw_bottle_insert_offset_hwc:main', 
            

            'fpc = dual_arm_control_py.fpc:main',
            'fpc_main = dual_arm_control_py.fpc_main:main',
            'fpc_home = dual_arm_control_py.fpc_home:main',
            
            'home_fpc = dual_arm_control_py.home_fpc:main',
            'hwc = dual_arm_control_py.hwc:main',
            'hwc_main = dual_arm_control_py.hwc_main:main',
            'hwc_test = dual_arm_control_py.hwc_test:main',
            'js_sub = dual_arm_control_py.js_sub:main',
            'gripper_control_effort = dual_arm_control_py.gripper_control_effort:main',
            'gripper_control_position = dual_arm_control_py.gripper_control_position:main',
            'gripper_control_position_home = dual_arm_control_py.gripper_control_position_home:main',
            'gripper_hwc = dual_arm_control_py.gripper_hwc:main',
            'gripper_test = dual_arm_control_py.gripper_test:main',
            'timer_test = dual_arm_control_py.timer_test:main',
            'pick_and_place_fpc = dual_arm_control_py.pick_and_place_fpc:main',
            'pick_and_place_hwc = dual_arm_control_py.pick_and_place_hwc:main',
            
            'ee_pose_data = dual_arm_control_py.ee_pose_data:main',
        ],
    },
)
