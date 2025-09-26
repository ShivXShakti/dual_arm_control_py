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
from dualarm_custom_msgs.msg import PoseEuler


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
        self.t1=10
        self.null_t = 14
        self.t2=10
        self.t3=20
        self.t_offset = 5
        self.return_t=10   
        self.grasp_t = 2     

        self.tc1 = self.t1
        self.tc2 = self.tc1+self.t_offset
        self.tc3 = self.tc2+self.t_offset
        self.tn = self.tc3+self.null_t
        self.tc4 = self.tn+self.t2
        self.tc5 = self.tc4+self.t_offset
        self.tc6 = self.tc5+self.t_offset
        self.tc7 = self.tc6+self.return_t
        self.total_time= self.tc7

        self.hold_f = False
        self.hold_t = self.tc7

        
        self.T_pre_grasp_l = np.array([[0, 0.7071, -0.7071, 0.4], 
                                 [0, 0.7071, 0.7071, l1+l2], 
                                 [1, 0, 0, -l3], 
                                 [0, 0, 0, 1]])
        self.T_pre_grasp_r = np.array([[0, 0.7071, 0.7071, 0.4], 
                                 [0, -0.7071, 0.7071, -l1-l2], 
                                 [1, 0, 0, -l3], 
                                 [0, 0, 0, 1]])
        
        if self.pose_from_vision:
            self.T_1l = np.array([[0, 0.7071, -0.7071, 0.5], 
                                    [0, 0.7071, 0.7071, l1+l2], 
                                    [1, 0, 0, -l3-0.18], 
                                    [0, 0, 0, 1]])
            self.T_1r = np.array([[0, 0.7071, 0.7071, 0.5], 
                                    [0, -0.7071, 0.7071, -l1-l2], 
                                    [1, 0, 0, -l3-0.19], 
                                    [0, 0, 0, 1]])
        else:
            self.T_1l = np.array([[0, 0.7071, -0.7071, 0.5], 
                                    [0, 0.7071, 0.7071, l1+l2], 
                                    [1, 0, 0, -l3-0.18], 
                                    [0, 0, 0, 1]])
            self.T_1r = np.array([[0, 0.7071, 0.7071, 0.5], 
                                    [0, -0.7071, 0.7071, -l1-l2], 
                                    [1, 0, 0, -l3-0.19], 
                                    [0, 0, 0, 1]])
        
        self.T_post_grasp_l = np.array([[0, 0, -1, l4+l5], 
                                 [0, 1, 0, l1+l2], 
                                 [1, 0, 0, -l3], 
                                 [0, 0, 0, 1]])
        self.T_post_grasp_r = np.array([[0, 0, 1, l4+l5], 
                                 [0, -1, 0, -l1-l2], 
                                 [1, 0, 0, -l3], 
                                 [0, 0, 0, 1]])
        
        self.T_pre_place_l = np.array([[0, 0.7071, -0.7071, 0.5], 
                                 [0, 0.7071, 0.7071, l1+l2], 
                                 [1, 0, 0, -l3-0.15], 
                                 [0, 0, 0, 1]])
        self.T_pre_place_r = np.array([[0, 0.7071, 0.7071, 0.5], 
                                 [0, -0.7071, 0.7071, -l1-l2], 
                                 [1, 0, 0, -l3-0.15], 
                                 [0, 0, 0, 1]])
        
        self.T_2l = self.T_1l
        self.T_2r = self.T_1r

        self.T_post_place_l = np.array([[0, 0.7071, -0.7071, 0.4], 
                                 [0, 0.7071, 0.7071, l1+l2], 
                                 [1, 0, 0, -l3-0.15], 
                                 [0, 0, 0, 1]])
        self.T_post_place_r = np.array([[0, 0.7071, 0.7071, 0.4], 
                                 [0, -0.7071, 0.7071, -l1-l2], 
                                 [1, 0, 0, -l3-0.15], 
                                 [0, 0, 0, 1]])
        
        self.gripper_cl = [-3.1, 2.7, 103, 40.3,
                           -4.2, 14.8, 105.1, 40.3,
                           -1.4, -7.0, 104.3, 42.5]
        self.gripper_cr = [-3.1, 2.7, 103, 40.3,
                           -4.2, 14.8, 105.1, 40.3,
                           -1.4, -7.0, 104.3, 42.5]
        self.get_logger().info(f"Inintialized params: total time:{self.total_time}")
        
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
        self.declare_parameter('torque_d_pub_f', False)
        self.declare_parameter('torque_a_pub_f', False)
        self.declare_parameter('pose_from_vision', False)
        
        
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
        self.torque_d_pub_f = self.get_parameter('torque_d_pub_f').get_parameter_value().bool_value
        self.torque_a_pub_f = self.get_parameter('torque_a_pub_f').get_parameter_value().bool_value
        self.pose_from_vision = self.get_parameter('pose_from_vision').get_parameter_value().bool_value
        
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
        if self.torque_d_pub_f:
            self.torque_d_pub = self.create_publisher(Float64MultiArray,"torque/desired",10)
            
        if self.torque_a_pub_f:
            self.torque_a_pub = self.create_publisher(Float64MultiArray,"torque/actual",10)
        if self.pose_from_vision:
            self.create_subscription(PoseEuler, '/pose_euler', self.pose_euler_callback, 10)
    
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
        self.once_f = False
        
        self.T_init_l = np.array([[0, -1, 0, 0], 
                                 [0, 0, -1, l1+l2+l3+l4+l5], 
                                 [1, 0, 0, 0], 
                                 [0, 0, 0, 1]])
        self.T_init_r = np.array([[0, -1, 0, 0], 
                                 [0, 0, -1, -l1-l2-l3-l4-l5], 
                                 [1, 0, 0, 0], 
                                 [0, 0, 0, 1]])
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
          
    def pause_play(self, msg):
        self.pause_play_f = msg.data
          
    def fts_callback(self, msg): 
        ft_l = np.array([msg.data[0]])[0]
        ft_r = np.array([msg.data[1]])[0]
        self.fts_status = np.array([ft_l.fx, ft_l.fy, ft_l.fz, ft_l.tx, ft_l.ty, ft_l.tz, ft_r.fx, ft_r.fy, ft_r.fz, ft_r.tx, ft_r.ty, ft_r.tz])
        #print(f"fts data: {self.fts_status}")
        #self.get_logger().info(f"data: {self.fts_status}")
    
    def pose_euler_callback(self, msg):
        for i, pose in enumerate(msg.poses):
            self.get_logger().info(
                f"Object {i+1} ({pose.name}): "
                f"Position -> (x={pose.x:.2f}, y={pose.y:.2f}, z={pose.z:.2f}), "
                f"Euler -> (α={pose.alpha:.2f}, β={pose.beta:.2f}, γ={pose.gamma:.2f})"
            )
            self.x, self.y, self.z = pose.x, pose.y, pose.z
            if pose.
            self.T_1l = np.array([[0, 0.7071, -0.7071, 0.5], 
                                        [0, 0.7071, 0.7071, l1+l2], 
                                        [1, 0, 0, -l3-0.18], 
                                        [0, 0, 0, 1]])
            self.T_1r = np.array([[0, 0.7071, 0.7071, 0.5], 
                                    [0, -0.7071, 0.7071, -l1-l2], 
                                    [1, 0, 0, -l3-0.19], 
                                    [0, 0, 0, 1]])

    def js_callback(self, msg):
        if self.use_fake_hardware:
            name_to_position = dict(zip(msg.name, msg.position))
            self.joint_state_actual = [name_to_position.get(self.joint_names[i], float('nan')) for i in range(len(self.joint_names))]
            self.joint_callback_status  = True
        else:
            status = darm_msgs.msg.UiStatus()
            status = msg
            self.ui_status = msg
            self.joint_state_actual = np.concatenate((status.left_arm.position, status.right_arm.position))
            self.joint_callback_status  = True

    def gripper_status_callback(self,msg):
        self.gripper_callback_status = True

    def get_planner_params(self, t_counter, traj_time, current_js, T_init_l, T_final_l, T_init_r, T_final_r, traj_type="screw", controller_switch='3', nullspace_motion='fullbody'):
        if self.pose_pub_f:
            pose_a, pose_d = self.planner_obj.get_pose(t=t_counter, theta=current_js, traj_time=traj_time, T_init_l=T_init_l, T_final_l=T_final_l,
                                            T_init_r=T_init_r, T_final_r=T_final_r, traj_type=traj_type)
            dpose = np.concatenate(([self.t_counter],pose_a, pose_d))
            pose = Float64MultiArray()
            pose.data = [dpose[i] for i in range(len(dpose))]
            self.traj_pose_pub.publish(pose)
        if self.pose_error_pub_f:
            pose_el, pose_er = self.planner_obj.get_pose_error(t=t_counter, theta=current_js, traj_time=traj_time, T_init_l=T_init_l, T_final_l=T_final_l,
                                            T_init_r=T_init_r, T_final_r=T_final_r, traj_type=traj_type)
            dposee = np.concatenate(([self.t_counter],pose_el, pose_er))
            posee = Float64MultiArray()
            posee.data = [dposee[i] for i in range(len(dposee))]
            self.traj_pose_error_pub.publish(posee)
        if self.blending_params_pub_f:
            beta_omega_lambda, jl, jr = self.planner_obj.get_mi_params(t=t_counter, traj_time=traj_time, theta=current_js,nullspace_motion=nullspace_motion)
            bol = Float64MultiArray()
            bol.data = [beta_omega_lambda.reshape(6,1).squeeze()[i] for i in range(len(beta_omega_lambda))]
            self.blending_params_pub.publish(bol)
            if self.torque_d_pub_f:
                #print(f"ADJJ:{np.hstack((jl, jr))}, self.fts_status:{self.fts_status}")
                tdmsg = Float64MultiArray()
                tdl = jl@self.fts_status[0:6]
                tdr = jr@self.fts_status[6:12]
                td = np.hstack((tdl, tdr))
                #print(f"td:{td}, self.fts_status:{self.fts_status}")
                #self.get_logger().info(f"td: {td}")
                tdmsg.data = [td[i] for i in range(len(td))]
                self.torque_d_pub.publish(tdmsg)
        if self.torque_a_pub_f and not self.use_fake_hardware:
            tamsg = Float64MultiArray()
            dtorque = np.concatenate((self.ui_status.left_arm.torque, self.ui_status.right_arm.torque))
            tamsg.data = [dtorque[i] for i in range(len(dtorque))]
            self.torque_a_pub.publish(tamsg)
    def fts_bias(self):
        if not self.once_f:
            fb = FtsBias()
            fb.fts_bias_command = [True, True]
            fb.fts_sampling_commad = [3, 3]
            fb.fts_low_pass_filter_command = [8, 8]
            self.fts_bias_pub.publish(fb)
            time.sleep(1)
            fb = FtsBias()
            fb.fts_bias_command = [False, False]
            fb.fts_sampling_commad = [3, 3]
            fb.fts_low_pass_filter_command = [8, 8]
            self.fts_bias_pub.publish(fb)
            self.once_f = True
            self.get_logger().info(f"FTS Biasing done.")
    
    def both_arm_cmd(self, t_counter, traj_time, current_js, T_init_l, T_final_l, T_init_r, T_final_r, traj_type="screw", controller_switch='3', nullspace_motion='fullbody', fts_bias_f = False):
        if fts_bias_f:
            self.fts_bias()
        joints = self.planner_obj.get_joints(t=t_counter, traj_time=traj_time,
                                                    theta=[current_js[0], current_js[1], current_js[2], current_js[3],
                                                        current_js[4], current_js[5], current_js[6], current_js[7],
                                                        current_js[8], current_js[9], current_js[10], current_js[11],
                                                        current_js[12], current_js[13]], 
                                                    T_init_l=T_init_l, T_final_l=T_final_l, T_init_r=T_init_r, T_final_r=T_final_r, 
                                                    controller_switch=controller_switch, traj_type=traj_type, nullspace_motion=nullspace_motion)
        if self.use_fake_hardware:
            msg = Float64MultiArray()
            msg.data = [joints[0], joints[1], joints[2], joints[3], joints[4], joints[5], joints[6], joints[7], joints[8], joints[9], joints[10], joints[11], joints[12], joints[13], 0.0, 0.0]
            self.publisher_.publish(msg)
        else:
            uicmd_msg  = darm_msgs.msg.UiCommand()
            uicmd_msg.developer_command.enable = True
            for i in range(16):
                dmsg=  darm_msgs.msg.JointCommand()
                if i<14:
                    dmsg.position = joints[i]
                else:
                    dmsg.position = 0.0
                dmsg.velocity = 0.0
                uicmd_msg.developer_command.command.append(dmsg)
            self.pub.publish(uicmd_msg)
        return joints
    
    def hold_arms(self, js_prev):
        if self.use_fake_hardware:
            msg = Float64MultiArray()
            joints = js_prev
            msg.data = [joints[0], joints[1], joints[2], joints[3], joints[4], joints[5], joints[6], joints[7], joints[8], joints[9], joints[10], joints[11], joints[12], joints[13], 0.0, 0.0]
            self.publisher_.publish(msg)
        else:
            uicmd_msg  = darm_msgs.msg.UiCommand()
            uicmd_msg.developer_command.enable = True
            for i in range(16):
                dmsg=  darm_msgs.msg.JointCommand()
                if i<14:
                    dmsg.position = js_prev[i]
                else:
                    dmsg.position = 0.0
                dmsg.velocity = 0.0
                uicmd_msg.developer_command.command.append(dmsg)
            self.pub.publish(uicmd_msg)
    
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
        if not self.joint_callback_status:
            self.get_logger().info(f"Did not receive joint states... trying again!")
            return
        if self.t_counter>=self.hold_t and self.hold_f:
            self.hold_arms(js_prev=self.prev_joints)
            return
        if self.pause_play_f:
            self.hold_arms(js_prev=self.prev_joints)
            self.get_logger().info(f"pause_play_f:{self.pause_play_f}")
            return
        
        #----------- TASKS PLANNING ----------
        if self.t_counter<=self.total_time:
            self.traj_status = True
            traj_status = Bool()
            traj_status.data = self.traj_status
            self.traj_status_pub.publish(traj_status)

            angle = self.joint_state_actual
            if self.desired_js_pub_f:
                djs = Float64MultiArray()
                djs.data = [angle[i] for i in range(len(angle))]
                self.desired_js_pub.publish(djs)
            
            #############  TASK 1 ###################
            #------ Pre pose--------
            if self.t_counter <= self.tc1: 
                if self.t_counter<=1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching pregrasp pose...")
                elif self.t_counter >= self.tc1-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached pregrasp pose...")
                joints = self.both_arm_cmd(t_counter=self.t_counter, current_js=angle, traj_time=self.t1,  T_init_l=self.T_init_l, T_final_l=self.T_pre_grasp_l,
                                    T_init_r=self.T_init_r, T_final_r=self.T_pre_grasp_r)
                self.prev_joints = joints
                self.get_planner_params(t_counter=self.t_counter, current_js=angle, traj_time=self.t1,  T_init_l=self.T_init_l, T_final_l=self.T_pre_grasp_l,
                                    T_init_r=self.T_init_r, T_final_r=self.T_pre_grasp_r)
            
            
            #------ Pose-------
            elif self.t_counter <= self.tc2:
                if self.t_counter<=self.tc1+1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching grasp pose ...")
                elif self.t_counter >= self.tc2-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached grasp pose ...")
                joints = self.both_arm_cmd(t_counter=self.t_counter-self.tc1, current_js=angle, traj_time=self.t_offset,  T_init_l=self.T_pre_grasp_l, T_final_l=self.T_1l,
                                    T_init_r=self.T_pre_grasp_r, T_final_r=self.T_1r, fts_bias_f=True)
                self.prev_joints = joints
                self.get_planner_params(t_counter=self.t_counter-self.tc1, current_js=angle, traj_time=self.t_offset,  T_init_l=self.T_pre_grasp_l, T_final_l=self.T_1l,
                                    T_init_r=self.T_pre_grasp_r, T_final_r=self.T_1r)

            #-------Gripper------------
            elif not self.grasp_fcl and not self.grasp_fcr:
                if self.gripper_callback_status or self.use_fake_hardware:
                    langle = np.deg2rad(self.gripper_cl)
                    rangle = np.deg2rad(self.gripper_cr)
                    force = [1]*12
                    velocity = [np.pi]*12
                    self.both_gripper_go(langle, rangle, force=force, speed=velocity)
                    self.grasp_fcl = True
                    self.grasp_fcr = True
                    self.get_logger().info(f"---------Gripper closed.-------")
                else:
                    self.get_logger().info(f"Did not receive joint states of gripper... trying again!")
                    return

            #------- Post pose --------
            elif self.t_counter <= self.tc3:
                if self.t_counter<=self.tc2+1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching post grasp pose ...")
                elif self.t_counter >= self.tc3-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached post grasp pose ...")
                joints = self.both_arm_cmd(t_counter=self.t_counter-self.tc2, current_js=angle, traj_time=self.t_offset,  T_init_l=self.T_1l, T_final_l=self.T_post_grasp_l,
                                    T_init_r=self.T_1r, T_final_r=self.T_post_grasp_r)
                self.prev_joints = joints
                self.get_planner_params(t_counter=self.t_counter-self.tc2, current_js=angle, traj_time=self.t_offset,  T_init_l=self.T_1l, T_final_l=self.T_post_grasp_l,
                                    T_init_r=self.T_1r, T_final_r=self.T_post_grasp_r)

            #---------Null motion ---------
            elif self.t_counter <= self.tn:
                if self.t_counter<=self.tc3+1/self.sampling_frequency:
                    self.get_logger().info(f"Performing Null motion ...")
                elif self.t_counter >= self.tn-1/self.sampling_frequency:
                    self.get_logger().info(f"Null motion ended ...")
                joints = self.both_arm_cmd(t_counter=self.t_counter-self.tc3, current_js=angle, traj_time=self.null_t,  T_init_l=self.T_post_grasp_l, T_final_l=self.T_post_grasp_l,
                                    T_init_r=self.T_post_grasp_r, T_final_r=self.T_post_grasp_r, nullspace_motion='nullbody')
                self.get_planner_params(t_counter=self.t_counter-self.tc3, current_js=angle, traj_time=self.null_t,  T_init_l=self.T_post_grasp_l, T_final_l=self.T_post_grasp_l,
                                    T_init_r=self.T_post_grasp_r, T_final_r=self.T_post_grasp_r, nullspace_motion='nullbody')
                self.prev_joints = joints

            ############## TASK 2 ######################
            #------ Pre pose ----
            elif self.t_counter <= self.tc4:
                if self.t_counter<=self.tn+1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching pre pose => task2 ...")
                elif self.t_counter >= self.tc4-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached ...")
                joints = self.both_arm_cmd(t_counter=self.t_counter-self.tn, current_js=angle, traj_time=self.t2,  T_init_l=self.T_post_grasp_l, T_final_l=self.T_pre_place_l,
                                    T_init_r=self.T_post_grasp_r, T_final_r=self.T_pre_place_r)
                self.get_planner_params(t_counter=self.t_counter-self.tn, current_js=angle, traj_time=self.t2,  T_init_l=self.T_post_grasp_l, T_final_l=self.T_pre_place_l,
                                    T_init_r=self.T_post_grasp_r, T_final_r=self.T_pre_place_r)
                self.prev_joints = joints
            
            #------ Pose ----
            elif self.t_counter <= self.tc5:
                if self.t_counter<=self.tc4+1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching pose => task2 ...")
                elif self.t_counter >= self.tc5-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached ...")
                joints = self.both_arm_cmd(t_counter=self.t_counter-self.tc4, current_js=angle, traj_time=self.t_offset,  T_init_l=self.T_pre_place_l, T_final_l=self.T_2l,
                                    T_init_r=self.T_pre_place_r, T_final_r=self.T_2r)
                self.get_planner_params(t_counter=self.t_counter-self.tc4, current_js=angle, traj_time=self.t_offset,  T_init_l=self.T_pre_place_l, T_final_l=self.T_2l,
                                    T_init_r=self.T_pre_place_r, T_final_r=self.T_2r)
                self.prev_joints = joints

            # ------ Gripper --------
            elif not self.grasp_for and not self.grasp_fol:
                if self.gripper_callback_status or self.use_fake_hardware:
                    langle = [0]*12
                    rangle = [0]*12
                    force = [1]*12
                    velocity = [np.pi]*12
                    self.both_gripper_go(langle, rangle, force=force, speed=velocity)
                    self.grasp_fol = True
                    self.grasp_for = True
                    self.get_logger().info(f"---------Gripper opened.-------")
                else:
                    self.get_logger().info(f"Did not receive joint states of gripper... trying again!")
                    return
            
            #------ Post pose ----
            elif self.t_counter <= self.tc6:
                if self.t_counter<=self.tc5+1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching post pose => task2 ...")
                elif self.t_counter >= self.tc6-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached ...")
                joints = self.both_arm_cmd(t_counter=self.t_counter-self.tc5, current_js=angle, traj_time=self.t_offset,  T_init_l=self.T_2l, T_final_l=self.T_post_place_l,
                                    T_init_r=self.T_2r, T_final_r=self.T_post_place_r)
                self.get_planner_params(t_counter=self.t_counter-self.tc5, current_js=angle, traj_time=self.t_offset,  T_init_l=self.T_2l, T_final_l=self.T_post_place_l,
                                    T_init_r=self.T_2r, T_final_r=self.T_post_place_r)
                self.prev_joints = joints
            
            ############# Task 3 : return #############
            elif self.t_counter <= self.tc7:
                if self.t_counter<=self.tc6+1/self.sampling_frequency:
                    self.get_logger().info(f"Returning to home pose...")
                elif self.t_counter >= self.tc7-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached Initial pose...")
                joints = self.both_arm_cmd(t_counter=self.t_counter-self.tc6, current_js=angle, traj_time=self.return_t, T_init_l=self.T_post_place_l, T_final_l=self.T_init_l,
                                    T_init_r=self.T_post_place_r, T_final_r=self.T_init_r)
                self.get_planner_params(t_counter=self.t_counter-self.tc6, current_js=angle, traj_time=self.return_t, T_init_l=self.T_post_place_l, T_final_l=self.T_init_l,
                                    T_init_r=self.T_post_place_r, T_final_r=self.T_init_r)
                self.prev_joints = joints
            else:
                self.get_logger().info(f"Before end of task time => holding same position. Please check planning conditions.")
                self.hold_arms(js_prev=self.prev_joints)
            self.t_counter += 1/self.sampling_frequency
        else:
            if self.traj_status:
                self.traj_status = False
                traj_status = Bool()
                traj_status.data = self.traj_status
                self.traj_status_pub.publish(traj_status)
                print(f"---------Traj status: {self.traj_status} => Execution completed.----------")
                self.hold_arms(js_prev=self.prev_joints)

def main(args=None):
    rclpy.init(args=args)
    node = PositionCommander()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
