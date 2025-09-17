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
from dual_arm_control_py import core

class PositionCommander(Node): 
    def __init__(self):
        super().__init__('position_commander')
        self.do_not_modify()
        self.hardware_init()
        self.modify_accordingly()

    def modify_accordingly(self):
        l1,l2,l3,l4,l5 = self.dh_l
        self.total_time= 5.0

        self.hold_f = False
        self.hold_t = 2.0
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
    
        self.dh_l = self.planner_obj.dh_l
        l1,l2,l3,l4,l5 = self.dh_l

        self.joint_state_actual = None #np.zeros((14,))
        self.traj_status = False
        self.prev_joints = None
        self.t_counter = 0.0

        self.grasp_fcl = False
        self.grasp_fol = False
        self.grasp_fcr = False
        self.grasp_for = False
        self.pause_play_f = False
        self.once_f = False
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


    
    def both_arm_cmd(self, js, torque_d):
        joints = js
        torque = np.zeros(16)
        torque[12] = torque_d[12]
        uicmd_msg  = darm_msgs.msg.UiCommand()
        uicmd_msg.developer_command.enable = True
        for i in range(16):
            dmsg=  darm_msgs.msg.JointCommand()
            if i<14:
                dmsg.position = joints[i]
            else:
                dmsg.position = 0.0
            dmsg.velocity = 0.0
            dmsg.torque = torque[i]
            uicmd_msg.developer_command.command.append(dmsg)
        self.pub.publish(uicmd_msg)
        return joints
    
    def desired_torque(self, js):
            l1,l2,l3,l4,l5=0.10555,0.176,0.3,0.32,0.2251+0.106
            omega_r = np.array([
                    [0,-1,0],
                    [1,0,0],
                    [0,-1,0],
                    [1,0,0],
                    [0,-1,0],
                    [1,0,0],
                    [0,-1,0]
                ])
            joints_r = np.array([
                [0, -l1, 0],
                [0, -l1-l2, 0],
                [0, -l1-l2-l3, 0],
                [0, -l1-l2-l3, 0],
                [0, -l1-l2-l3-l4, 0],
                [0, -l1-l2-l3-l4, 0],
                [0, -l1-l2-l3-l4-l5, 0]
            ])
            joints_vel_r = np.cross(joints_r, omega_r) 
            Slist = np.vstack((omega_r.T,(np.cross(joints_r, omega_r)).T))
            
            #     left arm
            omega_l = np.array([
                [0,-1,0],
                [-1,0,0],
                [0,-1,0],
                [-1,0,0],
                [0,-1,0],
                [-1,0,0],
                [0,-1,0]
            ])
            joints_l = np.array([
                [0, l1, 0],
                [0, l1+l2, 0],
                [0, l1+l2+l3, 0],
                [0, l1+l2+l3, 0],
                [0, l1+l2+l3+l4, 0],
                [0, l1+l2+l3+l4, 0],
                [0, l1+l2+l3+l4+l5, 0]
            ])
            joints_vel_l = np.cross(joints_l, omega_l) 
            screwlist_l = np.vstack((omega_l.T,(np.cross(joints_l, omega_l)).T))
            
            g = np.array([0, 0, -9.80555])
            M01r = np.array([[0, 1, 0, 0.0048],
                            [0, 0, -1, -0.1104],
                            [-1, 0, 0, 0],
                            [0, 0, 0,        1]])
            M12r = np.array([[1, 0, 0, -0.0001],
                            [0, 0, 1, -0.0052],
                            [0, -1, 0, 0.2685],
                            [ 0, 0, 0,       1]])
            M23r = np.array([[1, 0, 0, 0.0004],
                            [0, 0, -1, -0.1763],
                            [0, 1, 0, -0.0013],
                            [0, 0, 0,       1]])
            M34r = np.array([[1, 0, 0, -0.0019],
                            [0, 0, 1, 0.0006],
                            [0, -1, 0, 0.1720],
                            [0, 0, 0,       1]])
            M45r = np.array([[1, 0, 0, 0.0023], [0, 0, -1, -0.1573], [0, 1, 0, 0.0007], [0, 0, 0, 1]])
            M56r = np.array([[0, -1, 0, -0.0006], [0, 0, 1, 0.0017], [-1, 0, 0, 0.1272], [0, 0 ,0 ,1]])
            M67r = np.array([[0, 0, -1, -0.1150],[0, -1, 0, 0.0001],[-1, 0, 0, -0.0012],[0, 0, 0, 1]])
            M78r = np.array([[-1, 0, 0, -0.0005],[0, -1, 0 ,0],[0, 0, 1, 0.0538],[0, 0, 0, 1]])
            G1_r = np.diag([0.021179449,0.018149857,0.010600743,4.61,4.61,4.61])
            G2_r = np.diag([0.009550997,0.004248296,0.009981766,2.77,2.77,2.77])
            G3_r = np.diag([0.015766135,0.014539597,0.006351294,3.48,3.48,3.48])
            G4_r = np.diag([0.014614661,0.004016223,0.013890893,2.62,2.62,2.62])
            G5_r = np.diag([0.003987471,0.003569875,0.002516753,2.004,2.004,2.004])
            G6_r = np.diag([0.008687129,0.002655054,0.008247074,2.15,2.15,2.15])
            G7_r = np.diag([0.00027743306, 0.0002738245, 0.00030314302,1.37,1.37,1.37])
            Glist = np.array([G1_r, G2_r, G3_r, G4_r, G5_r, G6_r, G7_r])
            Mlist = np.array([M01r, M12r, M23r, M34r, M45r, M56r, M67r, M78r])
            return core.GravityForces(js[7:14], g, Mlist, Glist, Slist)
    
    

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
            
            if self.joint_state_actual is None:
                angle = self.joint_state_actual
            else:
                angle = self.prev_joints
            tau_d = self.desired_torque(js=angle)
            joints = self.both_arm_cmd(js=angle, torque_d = tau_d)
            self.prev_joints = joints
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
