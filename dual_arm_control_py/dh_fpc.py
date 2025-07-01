import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
import math
from dual_arm_control_py.online_trajectory_generator_dh import TrajectoryGenerator
#from dual_arm_control_py.traj_generator_ik import TrajectoryGenerator
from sensor_msgs.msg import JointState
import numpy as np
import pandas as pd
from dualarm_custom_msgs.msg import TrajStatus 

class PositionCommander(Node):
    def __init__(self, fk_ee_pose_plot=True, desired_ee_pose_plot=True, traj_type="straight"):
        super().__init__('position_commander')
        self.publisher_ = self.create_publisher(Float64MultiArray, '/position_controller/commands', 10)
        self.publisher_ee = self.create_publisher(TrajStatus, '/fk/left_right/ee_pose', 10)
        self.publisher_ee_d = self.create_publisher(TrajStatus, '/desired/left_right/ee_pose', 10)
        self.sampling_frequency = 100
        self.obj_r = TrajectoryGenerator(controller=True, null_space=True, sampling_frequency=self.sampling_frequency)
        self.obj_l = TrajectoryGenerator(controller=True, null_space=True, sampling_frequency=self.sampling_frequency)
        self.timer = self.create_timer(1/self.sampling_frequency, self.timer_callback)  # 100 Hz
        self.dh_l = self.obj_r.dh_l
        l1,l2,l3,l4,l5 = self.dh_l
        self.subscription = self.create_subscription(JointState,'/joint_states',self.listener_callback,10)
        self.num_joints = 16  # Adjust according to your robot
        self.js = None
        self.joint_names = [
            'J1_left', 'J2_left', 'J3_left', 'J4_left', 'J5_left', 'J6_left', 'L_link7_to_flange',
            'J1_right', 'J2_right', 'J3_right', 'J4_right', 'J5_right', 'J6_right', 'R_link7_to_flange',
            'neck_joint', 'head_joint']
        self.ordered_positions = None #[0.0 for _ in range(len(self.joint_names))]
        self.t_counter = 0.0
        self.prev_joints = None
        self.traj_status = False
        self.prev_pose_ee = None
        self.prev_posed_ee = None

        #----- modify accordingly------
        self.obj_reach_l = 20
        self.obj_reach_r = 20
        self.total_time= max(self.obj_reach_l, self.obj_reach_r)
        self.leftarm = True
        self.rightarm= True
        self.fk_ee_pose_plot = fk_ee_pose_plot
        self.desired_ee_pose_plot = desired_ee_pose_plot
        self.traj_type = traj_type
        
        self.T_init_l = np.array([[0, -1, 0, 0], 
                                 [0, 0, -1, l1+l2+l3+l4+l5], #0.10555,0.176,0.3,0.32,0.2251
                                 [1, 0, 0, 0], 
                                 [0, 0, 0, 1]])
        ### straight down
        """self.T_final_l = np.array([[0, -1, 0, 0], 
                                 [1, 0, 0, l1+l2], #0.10555,0.176,0.3,0.32,0.2251
                                 [0, 0, 1, -l3-l4-l5], 
                                 [0, 0, 0, 1]])"""
        ###object in front
        self.T_final_l = np.array([[0, 0.866, -0.5, l4+l5], 
                                 [0, 0.5, 0.866, 0.45], 
                                 [1, 0, 0, -l3], 
                                 [0, 0, 0, 1]])
        
        self.T_init_r = np.array([[0, -1, 0, 0], 
                                 [0, 0, -1, -l1-l2-l3-l4-l5], 
                                 [1, 0, 0, 0], 
                                 [0, 0, 0, 1]])
        ### straight down
        """self.T_final_r = np.array([[0, -1, 0, 0], 
                                 [-1, 0, 0, -l1-l2], 
                                 [0, 0, -1, -l3-l4-l5], 
                                 [0, 0, 0, 1]])"""
        #object in front
        self.T_final_r = np.array([[0, 0.866, 0.5, l4+l5], 
                                 [0, -0.5, 0.866, -0.45], 
                                 [1, 0, 0, -l3], 
                                 [0, 0, 0, 1]])
       

    def listener_callback(self, msg):
        name_to_position = dict(zip(msg.name, msg.position))
        self.ordered_positions = [name_to_position.get(self.joint_names[i], float('nan')) for i in range(len(self.joint_names))]
    
    def timer_callback(self):
        if self.ordered_positions is None:
            return
        if self.t_counter<=self.total_time:
            self.traj_status = True
            msg = Float64MultiArray()
            if self.leftarm and self.rightarm:
                joints = np.concatenate((self.obj_l.get_joints(t=self.t_counter, traj_time=self.obj_reach_l, 
                                                        theta=[self.ordered_positions[0], self.ordered_positions[1], self.ordered_positions[2], 
                                                               self.ordered_positions[3], self.ordered_positions[4], self.ordered_positions[5], 
                                                               self.ordered_positions[6], self.ordered_positions[7], self.ordered_positions[8], 
                                                               self.ordered_positions[9], self.ordered_positions[10], self.ordered_positions[11], 
                                                               self.ordered_positions[12], self.ordered_positions[13]], 
                                                        dh_l=self.obj_l.dh_l, T_init=self.T_init_l, T_final=self.T_final_l,
                                                        leftarm_f= self.leftarm, rightarm_f= not self.rightarm, traj_type=self.traj_type), 
                                        self.obj_r.get_joints(t=self.t_counter, traj_time=self.obj_reach_r, 
                                                        theta=[self.ordered_positions[0], self.ordered_positions[1], self.ordered_positions[2], 
                                                                self.ordered_positions[3], self.ordered_positions[4], self.ordered_positions[5], 
                                                                self.ordered_positions[6], self.ordered_positions[7], self.ordered_positions[8], 
                                                                self.ordered_positions[9], self.ordered_positions[10], self.ordered_positions[11], 
                                                                self.ordered_positions[12], self.ordered_positions[13]], 
                                                        dh_l=self.obj_r.dh_l, T_init=self.T_init_r, T_final=self.T_final_r,
                                                        leftarm_f= not self.leftarm, rightarm_f=self.rightarm, traj_type=self.traj_type)))
            elif self.leftarm:
                joints = np.concatenate((self.obj_l.get_joints(t=self.t_counter, traj_time=self.obj_reach_l, 
                                                        theta=[self.ordered_positions[0], self.ordered_positions[1], self.ordered_positions[2], 
                                                                self.ordered_positions[3], self.ordered_positions[4], self.ordered_positions[5], 
                                                                self.ordered_positions[6], self.ordered_positions[7], self.ordered_positions[8], 
                                                                self.ordered_positions[9], self.ordered_positions[10], self.ordered_positions[11], 
                                                                self.ordered_positions[12], self.ordered_positions[13]], 
                                                        dh_l=self.obj_l.dh_l, T_init=self.T_init_l, T_final=self.T_final_l,
                                                        leftarm_f=self.leftarm, rightarm_f=self.rightarm, traj_type=self.traj_type), 
                                        np.array([0.0 for _ in range(7)])))
            elif self.rightarm:
                joints = np.concatenate((np.array([0.0 for _ in range(7)]), 
                                         self.obj_r.get_joints(t=self.t_counter, traj_time=self.obj_reach_r, 
                                                        theta=[self.ordered_positions[0], self.ordered_positions[1], self.ordered_positions[2], 
                                                                self.ordered_positions[3], self.ordered_positions[4], self.ordered_positions[5], 
                                                                self.ordered_positions[6], self.ordered_positions[7], self.ordered_positions[8], 
                                                                self.ordered_positions[9], self.ordered_positions[10], self.ordered_positions[11], 
                                                                self.ordered_positions[12], self.ordered_positions[13]], 
                                                        dh_l=self.obj_r.dh_l, T_init=self.T_init_r, T_final=self.T_final_r,
                                                        leftarm_f=self.leftarm, rightarm_f=self.rightarm, traj_type=self.traj_type)))
            else:
                joints = np.concatenate((np.array([0.0 for _ in range(7)]), np.array([0.0 for _ in range(7)])))
            
            self.prev_joints = joints
            msg.data = [joints[0], joints[1], joints[2], joints[3], joints[4], joints[5], joints[6], joints[7], joints[8], joints[9], joints[10], joints[11], joints[12], joints[13], 0.0, 0.0]
            self.publisher_.publish(msg)
            if self.fk_ee_pose_plot:
                msg_pose = TrajStatus()
                pose_l = self.obj_l.get_fk_ee_pose(leftarm_f=self.leftarm, rightarm_f= not self.rightarm , 
                                                   theta=[joints[0], joints[1], joints[2], joints[3], joints[4], joints[5], joints[6], joints[7], joints[8], joints[9], 
                                                          joints[10], joints[11], joints[12], joints[13]])
                pose_r = self.obj_r.get_fk_ee_pose(leftarm_f= not self.leftarm, rightarm_f=self.leftarm, 
                                                   theta=[joints[0], joints[1], joints[2], joints[3], joints[4], joints[5], joints[6], joints[7], joints[8], joints[9], 
                                                          joints[10], joints[11], joints[12], joints[13]])
                pose_ee = np.concatenate((pose_l, pose_r))
                self.prev_pose_ee = pose_ee
                msg_pose.status = self.traj_status
                msg_pose.data.data = [pose_ee[0], pose_ee[1], pose_ee[2], pose_ee[3], pose_ee[4], pose_ee[5],pose_ee[6], pose_ee[7], pose_ee[8], pose_ee[9], pose_ee[10], pose_ee[11]]
                self.publisher_ee.publish(msg_pose)
            if self.desired_ee_pose_plot:
                msg_posed = TrajStatus()
                msg_posed.status = self.traj_status
                posed_l=self.obj_l.get_desired_ee_pose(t=self.t_counter, traj_time=self.obj_reach_l, T_init=self.T_init_l, T_final=self.T_final_l)
                posed_r=self.obj_r.get_desired_ee_pose(t=self.t_counter, traj_time=self.obj_reach_r, T_init=self.T_init_r, T_final=self.T_final_r)
                posed_ee = np.concatenate((posed_l, posed_r))
                self.prev_posed_ee = posed_ee
                msg_posed.data.data = [posed_ee[0], posed_ee[1], posed_ee[2], posed_ee[3], posed_ee[4], posed_ee[5], posed_ee[6], posed_ee[7], posed_ee[8], posed_ee[9], posed_ee[10], posed_ee[11]]
                self.publisher_ee_d.publish(msg_posed)
            self.t_counter += 1/self.sampling_frequency
        else:
            if self.traj_status:
                self.traj_status = False
                if self.fk_ee_pose_plot:
                    msg_pose = TrajStatus()
                    msg_pose.status = self.traj_status
                    msg_pose.data.data = [self.prev_pose_ee[0], self.prev_pose_ee[1], self.prev_pose_ee[2], self.prev_pose_ee[3], self.prev_pose_ee[4], self.prev_pose_ee[5], self.prev_pose_ee[6], 
                                          self.prev_pose_ee[7], self.prev_pose_ee[8], self.prev_pose_ee[9], self.prev_pose_ee[10], self.prev_pose_ee[11]]
                    self.publisher_ee.publish(msg_pose)
                if self.desired_ee_pose_plot:
                    msg_posed = TrajStatus()
                    msg_posed.status = self.traj_status
                    msg_posed.data.data = [self.prev_posed_ee[0], self.prev_posed_ee[1], self.prev_posed_ee[2], self.prev_posed_ee[3], self.prev_posed_ee[4], self.prev_posed_ee[5], self.prev_posed_ee[6],
                                           self.prev_posed_ee[7], self.prev_posed_ee[8], self.prev_posed_ee[9], self.prev_posed_ee[10], self.prev_posed_ee[11]]
                    self.publisher_ee_d.publish(msg_posed)
                print(f"---------Traj status: {self.traj_status} => Execution completed.----------")
            msg = Float64MultiArray()
            joints = self.prev_joints
            msg.data = [joints[0], joints[1], joints[2], joints[3], joints[4], joints[5], joints[6], joints[7], joints[8], joints[9], joints[10], joints[11], joints[12], joints[13], 0.0, 0.0]
            self.publisher_.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = PositionCommander()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
