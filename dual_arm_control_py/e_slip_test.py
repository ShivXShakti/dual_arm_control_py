import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, Bool
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from sensor_msgs.msg import JointState

from dual_arm_control_py.online_trajectory_generator import TrajectoryGenerator
from dual_arm_control_py.utilities import create_csv

import gripper_msgs.msg
import darm_msgs.msg
from fts_msgs.msg import FtsData, FtsBias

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
        self.t1=10    
        self.tc1 = self.t1
        self.total_time= self.tc1

        self.hold_f = False
        self.hold_t = self.tc1

        self.df_dt_lim = 1.0
        self.df_dt = 0.0
        self.df = 0.2
        self.grasp_t = 1
        self.fts_status_prev = None
        self.fts_status = None
        self.once_f = False

        self.gripper_cl = [-3.1, 2.7, 103, 40.3,
                           -4.2, 14.8, 105.1, 40.3,
                           -1.4, -7.0, 104.3, 42.5]
        self.gripper_cr = [-3.1, 2.7, 103, 40.3,
                           -4.2, 14.8, 105.1, 40.3,
                           -1.4, -7.0, 104.3, 42.5]
        
    def do_not_modify(self):
        self.declare_parameter('sampling_frequency', 100.0)
        self.declare_parameter('use_fake_hardware', True)
        self.use_fake_hardware = self.get_parameter('use_fake_hardware').get_parameter_value().bool_value
        self.sampling_frequency = self.get_parameter('sampling_frequency').get_parameter_value().double_value

        self.timer = self.create_timer(100/self.sampling_frequency, self.timer_callback)  # 100 Hz

        self.joint_state_actual = np.zeros((14,))
        self.t_counter = 0.0

        self.grasp_fcl = False
        self.grasp_fol = False
        self.grasp_fsl = False
        self.grasp_fsr = False
        self.grasp_fcr = False
        self.grasp_for = False
        
        self.get_logger().info(f"Parameters initialized with: \n sampling_frequency:{self.sampling_frequency}, use_fake_hardware:{self.use_fake_hardware}" )
        
    def hardware_init(self):
        self.joint_names = [
                'J1_left', 'J2_left', 'J3_left', 'J4_left', 'J5_left', 'J6_left', 'L_link7_to_flange',
                'J1_right', 'J2_right', 'J3_right', 'J4_right', 'J5_right', 'J6_right', 'R_link7_to_flange',
                'neck_joint', 'head_joint']
        self.gripper_joints = ["L_F1M1", "L_F1M2", "L_F1M3", "L_F1M4", "L_F2M1", "L_F2M2", "L_F2M3", "L_F2M4", "L_F3M1", "L_F3M2", "L_F3M3", "L_F3M4", 
                                "R_F1M1", "R_F1M2", "R_F1M3", "R_F1M4", "R_F2M1", "R_F2M2", "R_F2M3", "R_F2M4", "R_F3M1", "R_F3M2", "R_F3M3", "R_F3M4"]
        self.joint_callback_status = False
        self.gripper_callback_status = False
        
        if self.use_fake_hardware:
            ##### software  
            self.publisher_ = self.create_publisher(Float64MultiArray, '/position_controller/commands', 10)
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
            self.fts_bias_pub = self.create_publisher(FtsBias,"/svaya/fts/bias",10)
            self.create_subscription(FtsData, "/svaya/fts/status",self.fts_callback,10)
            self.get_logger().info(f"Initialized URS hardware.")
          
    def js_callback(self, msg):
        if self.use_fake_hardware:
            name_to_position = dict(zip(msg.name, msg.position))
            self.joint_state_actual = [name_to_position.get(self.joint_names[i], float('nan')) for i in range(len(self.joint_names))]
            self.joint_callback_status  = True
        else:
            status = darm_msgs.msg.UiStatus()
            status = msg
            self.joint_state_actual = np.concatenate((status.left_arm.position, status.right_arm.position))
            self.joint_callback_status  = True

    def fts_callback(self, msg): 
        ft_l = np.array([msg.data[0]])[0]
        ft_r = np.array([msg.data[1]])[0]
        self.fts_status = np.array([ft_l.fx, ft_l.fy, ft_l.fz, ft_l.tx, ft_l.ty, ft_l.tz, ft_r.fx, ft_r.fy, ft_r.fz, ft_r.tx, ft_r.ty, ft_r.tz])
        
      
    def fts_bias(self):
        if not self.once_f:
            fb = FtsBias()
            fb.fts_bias_command = [False, False]
            fb.fts_sampling_commad = [2, 2]
            fb.fts_low_pass_filter_command = [8, 8]
            self.fts_bias_pub.publish(fb)
            time.sleep(1)
            fb = FtsBias()
            fb.fts_bias_command = [False, False]
            fb.fts_sampling_commad = [2, 2]
            fb.fts_low_pass_filter_command = [8, 8]
            self.fts_bias_pub.publish(fb)
            self.once_f = True
            self.get_logger().info(f"FTS Biasing done.")

    def gripper_status_callback(self,msg):
        self.gripper_callback_status = True

    
    def left_gripper_go(self,gripper_motor_angle,force = np.zeros((12,)),speed = np.zeros((12,)), grasp_t=2.0):
        if len(gripper_motor_angle) != 12:
                print("wrong gripper joint entry: the current size is: ", len(gripper_motor_angle))
                return
        if self.use_fake_hardware:
            traj = JointTrajectory()
            traj.joint_names = self.gripper_joints
            point = JointTrajectoryPoint()
            langle = gripper_motor_angle
            rangle = [0.0]*12
            angles = np.concatenate((langle,rangle))
            point.positions = [angles[i] for i in range(len(angles))]
            point.time_from_start.sec = 2
            traj.points.append(point)
            self.gripper_publisher_.publish(traj)
            time.sleep(grasp_t)
        else:
            grip_msg_list = []
            gripper_cmd_msg = gripper_msgs.msg.TesolloCommand()
            gripper_cmd_msg.part.id = gripper_msgs.msg.GripperPart.LEFT_GRIPPER
            for gripper in range(0,2):
                grip_msg = gripper_msgs.msg.TesolloCommandData()
                for finger in range(3):
                    fing_msg = gripper_msgs.msg.TesolloFingerCommand()
                    pos = []; vel=[]; grip_force = []
                    for motor in range(4):
                        pos.append(float(gripper_motor_angle[finger*4 + motor]))
                        vel.append(float(speed[finger*4 + motor]))
                        grip_force.append(float(force[finger*4 + motor]))
                    fing_msg.position = pos 
                    fing_msg.force = grip_force 
                    fing_msg.speed = vel
                    grip_msg.finger_command.append(fing_msg)
                grip_msg.grasp_mode.mode = gripper_msgs.msg.TesolloGraspingMode.BASIC_MODE
                grip_msg.individual_control = 1
                grip_msg_list.append(grip_msg)
            gripper_cmd_msg.command = grip_msg_list
            self.gripper_cmd_pub_.publish(gripper_cmd_msg)
            time.sleep(grasp_t)

    def right_gripper_go(self,gripper_motor_angle,force = np.zeros((12,)),speed = np.zeros((12,)), grasp_t=2.0):
        if self.use_fake_hardware:
            traj = JointTrajectory()
            traj.joint_names = self.gripper_joints
            point = JointTrajectoryPoint()
            rangle = gripper_motor_angle
            langle = [0.0]*12
            angles = np.concatenate((langle,rangle))
            point.positions = [angles[i] for i in range(len(angles))]
            point.time_from_start.sec = 2
            traj.points.append(point)
            self.gripper_publisher_.publish(traj)
            time.sleep(grasp_t)
        else:
            grip_msg_list = []
            gripper_cmd_msg = gripper_msgs.msg.TesolloCommand()
            gripper_cmd_msg.part.id = gripper_msgs.msg.GripperPart.RIGHT_GRIPPER
            for gripper in range(0,2):
                grip_msg = gripper_msgs.msg.TesolloCommandData()
                for finger in range(3):
                    fing_msg = gripper_msgs.msg.TesolloFingerCommand()
                    pos = []; vel=[]; grip_force = []
                    for motor in range(4):
                        pos.append(float(gripper_motor_angle[finger*4 + motor]))
                        vel.append(float(speed[finger*4 + motor]))
                        grip_force.append(float(force[finger*4 + motor]))
                    fing_msg.position = pos 
                    fing_msg.force = grip_force 
                    fing_msg.speed = vel
                    grip_msg.finger_command.append(fing_msg)
                grip_msg.grasp_mode.mode = gripper_msgs.msg.TesolloGraspingMode.BASIC_MODE
                grip_msg.individual_control = 1
                grip_msg_list.append(grip_msg)
            gripper_cmd_msg.command = grip_msg_list
            self.gripper_cmd_pub_.publish(gripper_cmd_msg)
            time.sleep(grasp_t)

    def both_gripper_go(self,gripper_motor_angle_l, gripper_motor_angle_r, force = np.zeros((12,)),speed = np.zeros((12,)), grasp_t=2.0):
        if len(gripper_motor_angle_l) != 12:
                print("wrong left gripper joint entry: the current size is: ", len(gripper_motor_angle_l))
                return
        if len(gripper_motor_angle_r) != 12:
                print("wrong right gripper joint entry: the current size is: ", len(gripper_motor_angle_r))
                return
        if self.use_fake_hardware:
            traj = JointTrajectory()
            traj.joint_names = self.gripper_joints
            point = JointTrajectoryPoint()
            langle = gripper_motor_angle_l
            rangle = gripper_motor_angle_r
            angles = np.concatenate((langle,rangle))
            point.positions = [angles[i] for i in range(len(angles))]
            point.time_from_start.sec = 2
            traj.points.append(point)
            self.gripper_publisher_.publish(traj)
            time.sleep(grasp_t)
        else:
            grip_msg_list = []
            gripper_cmd_msg = gripper_msgs.msg.TesolloCommand()
            gripper_cmd_msg.part.id = gripper_msgs.msg.GripperPart.LEFT_GRIPPER
            for _ in range(0,2):
                grip_msg = gripper_msgs.msg.TesolloCommandData()
                for finger in range(3):
                    fing_msg = gripper_msgs.msg.TesolloFingerCommand()
                    pos = []; vel=[]; grip_force = []
                    for motor in range(4):
                        pos.append(float(gripper_motor_angle_l[finger*4 + motor]))
                        vel.append(float(speed[finger*4 + motor]))
                        grip_force.append(float(force[finger*4 + motor]))
                    fing_msg.position = pos 
                    fing_msg.force = grip_force 
                    fing_msg.speed = vel
                    grip_msg.finger_command.append(fing_msg)
                grip_msg.grasp_mode.mode = gripper_msgs.msg.TesolloGraspingMode.BASIC_MODE
                grip_msg.individual_control = 1
                grip_msg_list.append(grip_msg)
            gripper_cmd_msg.command = grip_msg_list
            self.gripper_cmd_pub_.publish(gripper_cmd_msg)

            grip_msg_list = []
            gripper_cmd_msg = gripper_msgs.msg.TesolloCommand()
            gripper_cmd_msg.part.id = gripper_msgs.msg.GripperPart.RIGHT_GRIPPER
            for _ in range(0,2):
                grip_msg = gripper_msgs.msg.TesolloCommandData()
                for finger in range(3):
                    fing_msg = gripper_msgs.msg.TesolloFingerCommand()
                    pos = []; vel=[]; grip_force = []
                    for motor in range(4):
                        pos.append(float(gripper_motor_angle_r[finger*4 + motor]))
                        vel.append(float(speed[finger*4 + motor]))
                        grip_force.append(float(force[finger*4 + motor]))
                    fing_msg.position = pos 
                    fing_msg.force = grip_force 
                    fing_msg.speed = vel
                    grip_msg.finger_command.append(fing_msg)
                grip_msg.grasp_mode.mode = gripper_msgs.msg.TesolloGraspingMode.BASIC_MODE
                grip_msg.individual_control = 1
                grip_msg_list.append(grip_msg)
            gripper_cmd_msg.command = grip_msg_list
            self.gripper_cmd_pub_.publish(gripper_cmd_msg)
            time.sleep(grasp_t)

    def timer_callback(self):
        if not self.gripper_callback_status:
            self.get_logger().info(f"Did not receive joint states... trying again!")
            return
        #----------- TASKS PLANNING ----------
        
        if self.fts_status_prev is None:
            self.fts_status_prev = self.fts_status
        self.df_dt = abs(self.fts_status[7]-self.fts_status_prev[7])
        self.fts_status_prev = self.fts_status
        #self.get_logger().info(f"fts values: {self.df_dt}")
        if self.df_dt <= self.df_dt_lim:
            if not self.grasp_fcl and not self.grasp_fcr:
                self.fts_bias()
                langle = [0]*12
                rangle = np.deg2rad(self.gripper_cr)
                force = [0]*12
                velocity = [np.pi]*12
                self.both_gripper_go(langle, rangle, force=force, speed=velocity, grasp_t=self.grasp_t)
                self.grasp_fcl = True
                self.grasp_fcr = True
                self.get_logger().info(f"Gripper-> force applied: {force}")
    
        else:
            if not self.grasp_fsl and not self.grasp_fsr:
                langle = [0]*12
                rangle = np.deg2rad(self.gripper_cr)
                
                force = [100]*12
                force = force + [100]*12
                velocity = [np.pi]*12
                self.both_gripper_go(langle, rangle, force=force, speed=velocity, grasp_t=self.grasp_t)
                self.grasp_fsl = True
                self.grasp_fsr = True
                self.get_logger().info(f"Gripper-> force applied (increased): {force}")
def main(args=None):
    rclpy.init(args=args)
    node = PositionCommander()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
