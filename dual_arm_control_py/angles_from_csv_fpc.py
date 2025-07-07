import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
import math
from dual_arm_control_py.online_trajectory_generator_screw import TrajectoryGenerator

import pandas as pd
import numpy as np
from dualarm_custom_msgs.msg import TrajStatus

class PositionCommander(Node):
    def __init__(self):
        super().__init__('position_commander')
        self.publisher_ = self.create_publisher(Float64MultiArray, '/position_controller/commands', 10)
        self.publisher_ee = self.create_publisher(TrajStatus, '/fk/left_right/ee_pose', 10)
        self.timer = self.create_timer(0.01, self.timer_callback)  # 100 Hz
        self.num_joints = 16  # Adjust according to your robot
        self.obj_r = TrajectoryGenerator(controller=True, null_space=True, sampling_frequency=self.sampling_frequency)
        self.obj_l = TrajectoryGenerator(controller=True, null_space=True, sampling_frequency=self.sampling_frequency)
        self.traj_status = False
        self.fk_ee_pose_plot = True
        self.joint_traj = np.array(pd.read_csv("/home/cstar/Documents/dual_arm_ws/src/dual_arm_control_py/data/joint_traj.csv"))[:,:]

        self.counter = 0

    def timer_callback(self):
        if self.counter < len(self.joint_traj):
            self.traj_status = True
            joints = self.joint_traj[self.counter]
            msg = Float64MultiArray()
            
            msg.data = [joints[0], joints[1], joints[2], joints[3], joints[4], joints[5], joints[6], 
                        joints[7], joints[8], joints[9], joints[10], joints[11], joints[12], joints[13], 
                        0.0, 0.0]
            self.publisher_.publish(msg)
            if self.fk_ee_pose_plot:
                msg_pose = TrajStatus()
                pose_l = self.obj_l.get_fk_ee_pose(self.obj_l.M_el, self.obj_l.screwlist_l, [joints[0], joints[1], joints[2], joints[3], joints[4], joints[5], joints[6]])
                pose_r = self.obj_r.get_fk_ee_pose(self.obj_r.M_er, self.obj_r.screwlist_r, [joints[7], joints[8], joints[9], joints[10], joints[11], joints[12], joints[13]])
                pose_ee = np.concatenate((pose_l, pose_r))
                self.prev_pose_ee = pose_ee
                msg_pose.status = self.traj_status
                msg_pose.data.data = [pose_ee[0], pose_ee[1], pose_ee[2], pose_ee[3], pose_ee[4], pose_ee[5],pose_ee[6], pose_ee[7], pose_ee[8], pose_ee[9], pose_ee[10], pose_ee[11]]
                self.publisher_ee.publish(msg_pose)
            self.prev_joints = joints
        else:
            if self.traj_status:
                self.traj_status = False
                if self.fk_ee_pose_plot:
                        msg_pose = TrajStatus()
                        msg_pose.status = self.traj_status
                        msg_pose.data.data = [self.prev_pose_ee[0], self.prev_pose_ee[1], self.prev_pose_ee[2], self.prev_pose_ee[3], self.prev_pose_ee[4], self.prev_pose_ee[5], self.prev_pose_ee[6],
                                            self.prev_pose_ee[7], self.prev_pose_ee[8], self.prev_pose_ee[9], self.prev_pose_ee[10], self.prev_pose_ee[11]]
                        self.publisher_ee.publish(msg_pose)
            
            msg = Float64MultiArray()
            joints = self.prev_joints
            msg.data = [joints[0], joints[1], joints[2], joints[3], joints[4], joints[5], joints[6], joints[7], joints[8], joints[9], joints[10], joints[11], joints[12], joints[13], 0.0, 0.0]
            self.publisher_.publish(msg)
        
        self.counter+=1

def main(args=None):
    rclpy.init(args=args)
    node = PositionCommander()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
