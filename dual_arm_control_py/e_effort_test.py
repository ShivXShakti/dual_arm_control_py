import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, Bool
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from sensor_msgs.msg import JointState

from dual_arm_control_py.online_trajectory_generator import TrajectoryGenerator
from dual_arm_control_py.utilities import create_csv

import gripper_msgs.msg
import darm_msgs.msg

import numpy as np
import time
import csv

class PositionCommander(Node): 
    def __init__(self):
        super().__init__('position_commander')
        self.do_not_modify()
        self.hardware_init()
        self.modify_accordingly()

    def modify_accordingly(self):
        l1,l2,l3,l4,l5 = self.dh_l
       
        self.total_time= 100.0
        
    def do_not_modify(self):
        self.declare_parameter('sampling_frequency', 100.0)
        self.declare_parameter('traj_type', 'screw')
        self.declare_parameter('ref_frame', 'body')
        self.declare_parameter('nullspace_motion', 'fullbody')
        self.declare_parameter('controller_switch', '3')
        self.declare_parameter('use_fake_hardware', True)
        self.declare_parameter('data_save_path', "/home/cstar/Documents/dual_arm_ws/src/dual_arm_control_py/data")
        self.declare_parameter('pose_pub_f', False)
        self.declare_parameter('pose_error_pub_f', False)
        self.declare_parameter('desired_js_pub_f', False)
        self.declare_parameter('blending_params_pub_f', False)
        
        
        self.sampling_frequency = self.get_parameter('sampling_frequency').get_parameter_value().double_value
        self.traj_type = self.get_parameter('traj_type').get_parameter_value().string_value
        self.ref_frame = self.get_parameter('ref_frame').get_parameter_value().string_value
        self.nullspace_motion = self.get_parameter('nullspace_motion').get_parameter_value().string_value
        self.controller_switch = self.get_parameter('controller_switch').get_parameter_value().string_value
        self.use_fake_hardware = self.get_parameter('use_fake_hardware').get_parameter_value().bool_value
        self.data_save_path = self.get_parameter('data_save_path').get_parameter_value().string_value
        self.pose_pub_f = self.get_parameter('pose_pub_f').get_parameter_value().bool_value
        self.pose_error_pub_f = self.get_parameter('pose_error_pub_f').get_parameter_value().bool_value
        self.desired_js_pub_f = self.get_parameter('desired_js_pub_f').get_parameter_value().bool_value
        self.blending_params_pub_f = self.get_parameter('blending_params_pub_f').get_parameter_value().bool_value
        
        self.timer = self.create_timer(1/self.sampling_frequency, self.timer_callback)  # 100 Hz
        self.planner_obj = TrajectoryGenerator(sampling_frequency=self.sampling_frequency, ref_frame=self.ref_frame, controller_switch=self.controller_switch)

        if self.desired_js_pub_f:
                self.desired_js_pub = self.create_publisher(Float64MultiArray,"desired/joint_states",10)
        if self.pose_pub_f:
                self.traj_pose_pub = self.create_publisher(Float64MultiArray,"traj/pose",10)
        if self.pose_error_pub_f:
                self.traj_pose_error_pub = self.create_publisher(Float64MultiArray,"traj/pose_error",10)
        if self.blending_params_pub_f:
                self.blending_params_pub = self.create_publisher(Float64MultiArray,"blending/params/beta_omega_alpha",10)
    
        self.dh_l = self.planner_obj.dh_l
        l1,l2,l3,l4,l5 = self.dh_l

        self.joint_state_actual = np.zeros((14,))
        self.traj_status = False
        self.prev_joints = None
        self.t_counter = 0.0

        self.grasp_fcl = False
        self.grasp_fol = False
        self.grasp_fcr = False
        self.grasp_for = False
        self.pause_play_f = False
        self.get_logger().info(f"Parameters initialized with: \n sampling_frequency:{self.sampling_frequency}, use_fake_hardware:{self.use_fake_hardware}, default controller_switch:{self.controller_switch}, ref_frame:{self.ref_frame},  traj_type:{self.traj_type}, nullspace_motion:{self.nullspace_motion}" )
        
    def hardware_init(self):
        self.joint_names = [
                'J1_left', 'J2_left', 'J3_left', 'J4_left', 'J5_left', 'J6_left', 'L_link7_to_flange',
                'J1_right', 'J2_right', 'J3_right', 'J4_right', 'J5_right', 'J6_right', 'R_link7_to_flange',
                'neck_joint', 'head_joint']
        self.gripper_joints = ["L_F1M1", "L_F1M2", "L_F1M3", "L_F1M4", "L_F2M1", "L_F2M2", "L_F2M3", "L_F2M4", "L_F3M1", "L_F3M2", "L_F3M3", "L_F3M4", 
                                "R_F1M1", "R_F1M2", "R_F1M3", "R_F1M4", "R_F2M1", "R_F2M2", "R_F2M3", "R_F2M4", "R_F3M1", "R_F3M2", "R_F3M3", "R_F3M4"]
        self.joint_callback_status = False
        self.gripper_callback_status = False
        self.traj_status_pub = self.create_publisher(Bool,"traj/status",10)
        self.create_subscription(Bool,'/pause_play',self.pause_play,10)
        
        if self.use_fake_hardware:
            ##### software  
            self.publisher_ = self.create_publisher(Float64MultiArray, '/effort_controller/commands', 10)
            self.gripper_publisher_ = self.create_publisher(JointTrajectory, '/gripper_position_controller/joint_trajectory', 10)
            self.subscription = self.create_subscription(JointState,'/joint_states',self.js_callback,10)
            self.gripper_status_sub_ = self.create_subscription(JointTrajectory,'/gripper_position_controller/joint_trajectory',self.gripper_status_callback,10)
            self.get_logger().info(f"Initialized fake hardware.")
        else:
            #### hwc
            self.pub = self.create_publisher(darm_msgs.msg.UiCommand,"svaya/ui/command",10)
            self.sub = self.create_subscription(darm_msgs.msg.UiStatus, "svaya/ui/status",self.js_callback,10)
            self.gripper_cmd_pub_ = self.create_publisher(gripper_msgs.msg.TesolloCommand,"/svaya/ui/gripper/command",10)
            self.gripper_status_sub_ = self.create_subscription(gripper_msgs.msg.TesolloStatus, "/svaya/ui/gripper/status",self.gripper_status_callback,10)
            self.get_logger().info(f"Initialized URS hardware.")
          
    def pause_play(self, msg):
        self.pause_play_f = msg.data
          
    def js_callback(self, msg):
        if self.use_fake_hardware:
            name_to_position = dict(zip(msg.name, msg.position))
            name_to_velocity = dict(zip(msg.name, msg.velocity))
            self.joint_state_actual = [name_to_position.get(self.joint_names[i], float('nan')) for i in range(len(self.joint_names))]
            self.joint_velocity_actual = [name_to_velocity.get(self.joint_names[i], float('nan')) for i in range(len(self.joint_names))]
            self.joint_callback_status  = True
        else:
            status = darm_msgs.msg.UiStatus()
            status = msg
            self.joint_state_actual = np.concatenate((status.left_arm.position, status.right_arm.position))
            self.joint_callback_status  = True

    def gripper_status_callback(self,msg):
        self.gripper_callback_status = True

    def both_arm_cmd(self, theta, thetadot):
        tau = self.planner_obj.get_tau(theta=theta, thetadot=thetadot)
        msg = Float64MultiArray()
        msg.data = [tau[0], tau[1], tau[2], tau[3], tau[4], tau[5], tau[6], tau[7], tau[8], tau[9], tau[10], tau[11], tau[12], tau[13], 0.0, 0.0]
        self.publisher_.publish(msg)
        return tau

    
    def timer_callback(self):
        if not self.joint_callback_status:
            self.get_logger().info(f"Did not receive joint states... trying again!")
            return
        
        #----------- TASKS PLANNING ----------
        if self.t_counter<=self.total_time:
            self.traj_status = True
            traj_status = Bool()
            traj_status.data = self.traj_status
            self.traj_status_pub.publish(traj_status)

            angle = self.joint_state_actual
            angled = self.joint_velocity_actual
            tau = self.both_arm_cmd(theta=angle, thetadot=angled)
            print(f"Publishing tau:{tau}")
            self.t_counter += 1/self.sampling_frequency
        else:
            if self.traj_status:
                self.traj_status = False
                traj_status = Bool()
                traj_status.data = self.traj_status
                self.traj_status_pub.publish(traj_status)
                print(f"---------Traj status: {self.traj_status} => Execution completed.----------")

def main(args=None):
    rclpy.init(args=args)
    node = PositionCommander()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
