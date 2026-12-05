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
            'e_assembly_null_motion = dual_arm_control_py.e_elbow_null_motion:main', 
            'e_egg = dual_arm_control_py.e_egg:main', 
            'e_ellipse_motion = dual_arm_control_py.e_ellipse_motion:main', 
            'e_pause_unpause = dual_arm_control_py.e_pause_unpause:main',
            'e_torque_test = dual_arm_control_py.e_torque_test:main',
            'e_box = dual_arm_control_py.e_box:main',
            'e_pushpa = dual_arm_control_py.e_pushpa:main',
            'e_vision_test = dual_arm_control_py.e_vision_test:main',
            'e_llm_ros = dual_arm_control_py.llm_ros:main',
            'e_effort_test = dual_arm_control_py.e_effort_test:main',
            'e_admittance = dual_arm_control_py.e_admittance:main',
            'e_admittance_dynamic = dual_arm_control_py.e_admittance_dynamic:main',
            'e_fts = dual_arm_control_py.fts:main', 
        ],
    },
)
