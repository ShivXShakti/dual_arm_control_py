import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
import math
from dual_arm_control_py.online_trajectory_generator_screw import TrajectoryGenerator
#from dual_arm_control_py.traj_generator_ik import TrajectoryGenerator
from sensor_msgs.msg import JointState
import numpy as np
import pandas as pd

class PositionCommander(Node):
    def __init__(self):
        super().__init__('position_commander')
        self.sampling_frequency = 100
        self.publisher_ = self.create_publisher(Float64MultiArray, '/position_controller/commands', 10)

        self.sampling_frequency = 100
        self.obj_r = TrajectoryGenerator(controller=True, null_space=True, sampling_frequency=self.sampling_frequency)
        self.obj_l = TrajectoryGenerator(controller=True, null_space=True, sampling_frequency=self.sampling_frequency)
        
        self.timer = self.create_timer(1/self.sampling_frequency, self.timer_callback)  # 100 Hz
        self.subscription = self.create_subscription(
            JointState,
            '/joint_states',
            self.listener_callback,
            10)

        self.num_joints = 16  # Adjust according to your robot
        self.js = None
        self.joint_names = [
            'J1_left', 'J2_left', 'J3_left', 'J4_left', 'J5_left', 'J6_left', 'L_link7_to_flange',
            'J1_right', 'J2_right', 'J3_right', 'J4_right', 'J5_right', 'J6_right', 'R_link7_to_flange',
            'neck_joint', 'head_joint'
        ]
        self.ordered_positions = None #[0.0 for _ in range(len(self.joint_names))]
        self.t_counter = 0.0
        self.ct = 0
        self.js_callback = False

        self.dh_l = self.obj_l.dh_l
        l1,l2,l3,l4,l5 = self.dh_l
        self.obj_reach_l = 20
        self.obj_reach_r = 20
      

        self.T_final_l = np.array([[0, -1, 0, 0], 
                                 [0, 0, -1, 0.10555+0.176+0.3+0.32+0.225], #0.10555,0.176,0.3,0.32,0.2251
                                 [1, 0, 0, 0], 
                                 [0, 0, 0, 1]])
        
        
        
        self.T_final_r = np.array([[0, -1, 0, 0], 
                                 [0, 0, -1, -l1-l2-l3-l4-l5], 
                                 [1, 0, 0, 0], 
                                 [0, 0, 0, 1]])


    def listener_callback(self, msg):
        name_to_position = dict(zip(msg.name, msg.position))
        self.ordered_positions = [name_to_position.get(self.joint_names[i], float('nan')) for i in range(len(self.joint_names))]
        if not self.js_callback:
            self.T_init_l = self.obj_l.FKinSpace(self.obj_l.M_el, self.obj_l.screwlist_l, self.ordered_positions[0:7])
            self.T_init_r = self.obj_r.FKinSpace(self.obj_r.M_er, self.obj_r.screwlist_r, self.ordered_positions[7:14])
        self.js_callback = True
    def timer_callback(self):
        ordered_positions = self.ordered_positions
        if ordered_positions is None:
            return
        msg = Float64MultiArray()
        
        joints = np.concatenate((self.obj_l.get_joints(t=self.t_counter, traj_time=self.obj_reach_l,
                                                    theta=[ordered_positions[0], ordered_positions[1], ordered_positions[2], ordered_positions[3],
                                                              ordered_positions[4], ordered_positions[5], ordered_positions[6], ordered_positions[7],
                                                              ordered_positions[8], ordered_positions[9], ordered_positions[10], ordered_positions[11],
                                                              ordered_positions[12], ordered_positions[13]], 
                                                    T_init=self.T_init_l, T_final=self.T_final_l,leftarm_f=True, rightarm_f=False), 
                                 self.obj_r.get_joints(t=self.t_counter, traj_time=self.obj_reach_r,
                                                    theta=[ordered_positions[0], ordered_positions[1], ordered_positions[2], ordered_positions[3],
                                                           ordered_positions[4], ordered_positions[5], ordered_positions[6], ordered_positions[7],
                                                           ordered_positions[8], ordered_positions[9], ordered_positions[10], ordered_positions[11],
                                                           ordered_positions[12], ordered_positions[13]], 
                                                    T_init=self.T_init_r, T_final=self.T_final_r,leftarm_f=False, rightarm_f=True)))
        #joints = self.obj.get_joints(self.t_counter, [self.ordered_positions[7], self.ordered_positions[8], self.ordered_positions[9], self.ordered_positions[10], self.ordered_positions[11], self.ordered_positions[12], self.ordered_positions[13]], self.obj.dh_l, self.T_init, self.T_final)
        msg.data = [joints[0], joints[1], joints[2], joints[3], joints[4], joints[5], joints[6], joints[7], joints[8], joints[9], joints[10], joints[11],
                    joints[12], joints[13], 0.0, 0.0]
        self.t_counter += 1/self.sampling_frequency
        self.publisher_.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = PositionCommander()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
