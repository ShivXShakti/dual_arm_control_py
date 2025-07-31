import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
import gripper_msgs.msg
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from dual_arm_control_py.online_trajectory_generator_screw import TrajectoryGenerator
from sensor_msgs.msg import JointState
import darm_msgs.msg
import numpy as np
import time
import threading
from std_msgs.msg import Bool

class PositionCommander(Node): 
    def __init__(self):
        super().__init__('position_commander')
        #### hwc
        self.status = darm_msgs.msg.UiStatus()
        self.joint_callback_status = False
        self.pub = self.create_publisher(darm_msgs.msg.UiCommand,"svaya/ui/command",10)
        self.sub = self.create_subscription(darm_msgs.msg.UiStatus, "svaya/ui/status",self.js_callback,10)
        self.gripper_cmd_pub_ = self.create_publisher(gripper_msgs.msg.TesolloCommand,"/svaya/ui/gripper/command",10)
        self.gripper_status_sub_ = self.create_subscription(gripper_msgs.msg.TesolloStatus, "/svaya/ui/gripper/status",self.GripperStatusCallback,10)
        self.traj_status_pub = self.create_publisher(Bool,"traj/status",10)
        self.gripper_callback_status = False


        #----------- DO NOT MODIFY------------
        self.sampling_frequency = 100    
        self.timer = self.create_timer(1/self.sampling_frequency, self.timer_callback)  # 100 Hz
        self.t_counter = 0.0
        self.obj_r = TrajectoryGenerator(controller=True, null_space=True, sampling_frequency=self.sampling_frequency)
        self.obj_l = TrajectoryGenerator(controller=True, null_space=True, sampling_frequency=self.sampling_frequency)
        self.timer = self.create_timer(1/self.sampling_frequency, self.timer_callback)  # 100 Hz
        self.dh_l = self.obj_r.dh_l
        l1,l2,l3,l4,l5 = self.dh_l

        self.joint_state_actual = np.zeros((14,))
        self.traj_status = False
        self.prev_joints = None


        self.T_init_l = np.array([[0, -1, 0, 0], 
                                 [0, 0, -1, l1+l2+l3+l4+l5], 
                                 [1, 0, 0, 0], 
                                 [0, 0, 0, 1]])
        self.T_init_r = np.array([[0, -1, 0, 0], 
                                 [0, 0, -1, -l1-l2-l3-l4-l5], 
                                 [1, 0, 0, 0], 
                                 [0, 0, 0, 1]])
        
        self.T_pre_grasp_l = np.array([[0, 0.7071, -0.7071, 0.4], 
                                 [0, 0.7071, 0.7071, l1+l2], 
                                 [1, 0, 0, -l3], 
                                 [0, 0, 0, 1]])
        self.T_pre_grasp_r = np.array([[0, 0.7071, 0.7071, 0.4], 
                                 [0, -0.7071, 0.7071, -l1-l2], 
                                 [1, 0, 0, -l3], 
                                 [0, 0, 0, 1]])
        self.T_post_grasp_l = np.array([[0, 0.7071, -0.7071, 0.5], 
                                 [0, 0.7071, 0.7071, l1+l2], 
                                 [1, 0, 0, -l3], 
                                 [0, 0, 0, 1]])
        self.T_post_grasp_r = np.array([[0, 0.7071, 0.7071, 0.5], 
                                 [0, -0.7071, 0.7071, -l1-l2], 
                                 [1, 0, 0, -l3], 
                                 [0, 0, 0, 1]])
        
        self.T_pre_place_l = np.array([[0, 0, -1, l4+l5], 
                                 [1, 0, 0, l1+l2+l3], 
                                 [0, -1, 0, -l3], 
                                 [0, 0, 0, 1]])
        self.T_pre_place_r = np.array([[0, 0, 1, l4+l5], 
                                 [1, 0, 0, -l1-l2-l3], 
                                 [0, 1, 0, -l3+0.08], 
                                 [0, 0, 0, 1]])
        self.T_post_place_l = self.T_pre_place_l
        self.T_post_place_r = self.T_pre_place_r
        
        self.gripper_cl = [-3.1, 2.7, 103, 40.3,
                           -4.2, 14.8, 105.1, 40.3,
                           -1.4, -7.0, 104.3, 42.5]
        self.gripper_cr = [-3.1, 2.7, 103, 40.3,
                           -4.2, 14.8, 105.1, 40.3,
                           -1.4, -7.0, 104.3, 42.5]
        
        #--------------------------------------------------------------------
        #--------------------------------------------------------------------

        #--------- MODIFY ACCORDINGLY-----------------

        self.t1l=20
        self.t1r=20
        self.t_offset = 20
        self.grasp_offset_t = 2
        self.return_t=20
        self.t2l=20
        self.t2r=20
        self.t3l=20
        self.t3r=20

        self.tc1 = max(self.t1l, self.t1r)
        self.tc2 = self.tc1+self.t_offset
        self.tc3 = self.tc2+self.t_offset
        self.tc4 = self.tc3+max(self.t2l, self.t2r)
        self.tc5 = self.tc4+self.t_offset
        self.tc6 = self.tc5+self.t_offset
        self.tc7 = self.tc6+self.return_t
        self.grasp_t = 2
        self.total_time= self.tc7
        self.leftarm = True
        self.rightarm= True
        self.grasp_fcl = False
        self.grasp_fol = False
        self.grasp_fcr = False
        self.grasp_for = False
        self.hold_f = False
        self.hold_t = self.tc2
        
        self.T_1l = np.array([[0, 0.7071, -0.7071, 0.5], 
                                 [0, 0.7071, 0.7071, l1+l2], 
                                 [1, 0, 0, -l3-0.15], 
                                 [0, 0, 0, 1]])
        self.T_1r = np.array([[0, 0.7071, 0.7071, 0.5], 
                                 [0, -0.7071, 0.7071, -l1-l2], 
                                 [1, 0, 0, -l3-0.15], 
                                 [0, 0, 0, 1]])
        
        self.T_2l = np.array([[0, 0, -1, l4+l5], 
                                 [1, 0, 0, 0.1], 
                                 [0, -1, 0, -l3-0.02], 
                                 [0, 0, 0, 1]])
        self.T_2r = np.array([[0, 0, 1, l4+l5+0.01], 
                                 [1, 0, 0, -0.1], 
                                 [0, 1, 0, -l3+0.08], 
                                 [0, 0, 0, 1]])
                           
        
    def js_callback(self, msg):
        self.status = msg
        self.joint_state_actual = np.concatenate((self.status.left_arm.position, self.status.right_arm.position))
        self.joint_callback_status  = True
    
    def GripperStatusCallback(self,msg):
        self.gripper_status_ = msg
        self.gripper_callback_status = True

    
    def both_arm_cmd(self, t_counter, current_js, goal_time_l,  T_init_l, T_final_l, goal_time_r, T_init_r, T_final_r, leftarm=True, rightarm=True):
        target_angle = np.concatenate((self.obj_l.get_joints(t=t_counter, traj_time=goal_time_l,theta=current_js, 
                                                    T_init=T_init_l, T_final=T_final_l,leftarm_f= leftarm, rightarm_f= not rightarm), 
                                self.obj_r.get_joints(t=t_counter, traj_time=goal_time_r, theta=current_js, 
                                                    T_init=T_init_r, T_final=T_final_r,leftarm_f= not leftarm, rightarm_f=rightarm)))
        uicmd_msg  = darm_msgs.msg.UiCommand()
        uicmd_msg.developer_command.enable = True
        for i in range(16):
            dmsg=  darm_msgs.msg.JointCommand()
            if i<14:
                dmsg.position = target_angle[i]
            else:
                dmsg.position = 0.0
            dmsg.velocity = 0.0
            uicmd_msg.developer_command.command.append(dmsg)
        self.pub.publish(uicmd_msg)
        return target_angle

    def left_arm_cmd(self, t_counter, current_js, goal_time_l,  T_init_l, T_final_l,leftarm=True, rightarm=False):
        target_angle = np.concatenate((self.obj_l.get_joints(t=t_counter, traj_time=goal_time_l,theta=current_js, 
                                                    T_init=T_init_l, T_final=T_final_l,leftarm_f= leftarm, rightarm_f= not rightarm),
                                        np.array([0.0 for _ in range(7)])))
        uicmd_msg  = darm_msgs.msg.UiCommand()
        uicmd_msg.developer_command.enable = True
        for i in range(16):
            dmsg=  darm_msgs.msg.JointCommand()
            if i<14:
                dmsg.position = target_angle[i]
            else:
                dmsg.position = 0.0
            dmsg.velocity = 0.0
            uicmd_msg.developer_command.command.append(dmsg)
        self.pub.publish(uicmd_msg)
        return target_angle

    def right_arm_cmd(self, t_counter, current_js, goal_time_r, T_init_r, T_final_r, leftarm=False, rightarm=True):
        target_angle = np.concatenate((np.array([0.0 for _ in range(7)]), 
                                self.obj_r.get_joints(t=t_counter, traj_time=goal_time_r, theta=current_js, 
                                                    T_init=T_init_r, T_final=T_final_r,leftarm_f= not leftarm, rightarm_f=rightarm)))
        uicmd_msg  = darm_msgs.msg.UiCommand()
        uicmd_msg.developer_command.enable = True
        for i in range(16):
            dmsg=  darm_msgs.msg.JointCommand()
            if i<14:
                dmsg.position = target_angle[i]
            else:
                dmsg.position = 0.0
            dmsg.velocity = 0.0
            uicmd_msg.developer_command.command.append(dmsg)
        self.pub.publish(uicmd_msg)
        return target_angle
    
    def hold_arms(self, js_prev):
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

    def left_gripper_go(self,gripper_motor_angle,force = np.zeros((12,)),speed = np.zeros((12,))):
        if len(gripper_motor_angle) != 12:
            print("wrong gripper joint entry: the current size is: ", len(gripper_motor_angle))
            return
        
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
        
    def right_gripper_go(self,gripper_motor_angle,force = np.zeros((12,)),speed = np.zeros((12,))):
        if len(gripper_motor_angle) != 12:
            print("wrong gripper joint entry: the current size is: ", len(gripper_motor_angle))
            return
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

    def both_gripper_go(self,gripper_motor_angle_l, gripper_motor_angle_r, force = np.zeros((12,)),speed = np.zeros((12,))):
        if len(gripper_motor_angle_l) != 12:
            print("wrong left gripper joint entry: the current size is: ", len(gripper_motor_angle_l))
            return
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

        if len(gripper_motor_angle_r) != 12:
            print("wrong right gripper joint entry: the current size is: ", len(gripper_motor_angle_r))
            return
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

    def timer_callback(self):
        if not self.joint_callback_status:
            self.get_logger().info(f"Did not receive joint states... trying again!")
            return
        if self.t_counter>=self.hold_t and self.hold_f:
            self.hold_arms(js_prev=self.prev_joints)
            return
        
        if self.t_counter<=self.total_time:
            self.traj_status = True
            traj_status = Bool()
            traj_status.data = self.traj_status
            self.traj_status_pub.publish(traj_status)
            angle = self.joint_state_actual
            
            #############  TASK 1 ###################
            #------ Pre pose--------
            if self.t_counter <= self.tc1: 
                if self.t_counter<=1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching pregrasp pose...")
                elif self.t_counter >= self.tc1-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached pregrasp pose...")
                if self.leftarm and self.rightarm:
                    joints = self.both_arm_cmd(t_counter=self.t_counter, current_js=angle, goal_time_l=self.t1l,  T_init_l=self.T_init_l, T_final_l=self.T_pre_grasp_l,
                                      goal_time_r=self.t1r, T_init_r=self.T_init_r, T_final_r=self.T_pre_grasp_r)

                elif self.leftarm:
                    joints = self.left_arm_cmd(t_counter=self.t_counter, current_js=angle, goal_time_l=self.t1l,  T_init_l=self.T_init_l, T_final_l=self.T_pre_grasp_l)
                elif self.rightarm:
                    joints = self.right_arm_cmd(t_counter=self.t_counter, current_js=angle, goal_time_r=self.t1r, T_init_r=self.T_init_r, T_final_r=self.T_pre_grasp_r)
                else:
                    joints = np.concatenate((np.array([0.0 for _ in range(7)]), np.array([0.0 for _ in range(7)])))
                self.prev_joints = joints
            
            #------ Pose-------
            elif self.t_counter <= self.tc2:
                if self.t_counter<=self.tc1+1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching grasp pose ...")
                elif self.t_counter >= self.tc2-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached grasp pose ...")
                if self.leftarm and self.rightarm:
                    joints = self.both_arm_cmd(t_counter=self.t_counter-self.tc1, current_js=angle, goal_time_l=self.t_offset,  T_init_l=self.T_pre_grasp_l, T_final_l=self.T_1l,
                                      goal_time_r=self.t_offset, T_init_r=self.T_pre_grasp_r, T_final_r=self.T_1r)

                elif self.leftarm:
                    joints = self.left_arm_cmd(t_counter=self.t_counter-self.tc1, current_js=angle, goal_time_l=self.t_offset,  T_init_l=self.T_pre_grasp_l, T_final_l=self.T_1l)
                elif self.rightarm:
                    joints = self.right_arm_cmd(t_counter=self.t_counter-self.tc1, current_js=angle, goal_time_r=self.t_offset, T_init_r=self.T_pre_grasp_r, T_final_r=self.T_1r)
                else:
                    joints = np.concatenate((np.array([0.0 for _ in range(7)]), np.array([0.0 for _ in range(7)])))
                self.prev_joints = joints
            
            #-------Gripper------------
            elif not self.grasp_fcl and not self.grasp_fcr:
                if not self.gripper_callback_status:
                    self.get_logger().info(f"Did not receive joint states of gripper... trying again!")
                    return
                else:
                    langle = np.deg2rad(self.gripper_cl)
                    rangle = np.deg2rad(self.gripper_cr)
                    
                    force = [1]*12
                    velocity = [np.pi]*12
                    self.both_gripper_go(langle, rangle, force=force, speed=velocity)
                    self.grasp_fcl = True
                    self.grasp_fcr = True
                    self.get_logger().info(f"---------Gripper closed.-------")
            
            #------- Post pose --------
            elif self.t_counter <= self.tc3:
                if self.t_counter<=self.tc2+1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching post grasp pose ...")
                elif self.t_counter >= self.tc3-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached post grasp pose ...")
                if self.leftarm and self.rightarm:
                    joints = self.both_arm_cmd(t_counter=self.t_counter-self.tc2, current_js=angle, goal_time_l=self.t_offset,  T_init_l=self.T_1l, T_final_l=self.T_post_grasp_l,
                                      goal_time_r=self.t_offset, T_init_r=self.T_1r, T_final_r=self.T_post_grasp_r)

                elif self.leftarm:
                    joints = self.left_arm_cmd(t_counter=self.t_counter-self.tc2, current_js=angle, goal_time_l=self.t_offset,  T_init_l=self.T_1l, T_final_l=self.T_post_grasp_l)
                elif self.rightarm:
                    joints = self.right_arm_cmd(t_counter=self.t_counter-self.tc2, current_js=angle, goal_time_r=self.t_offset, T_init_r=self.T_1r, T_final_r=self.T_post_grasp_r)
                else:
                    joints = np.concatenate((np.array([0.0 for _ in range(7)]), np.array([0.0 for _ in range(7)])))
                self.prev_joints = joints
            
            ############## TASK 2 ######################
            #------ Pre pose ----
            elif self.t_counter <= self.tc4:
                if self.t_counter<=self.tc3+1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching pre pose => task2 ...")
                elif self.t_counter >= self.tc4-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached ...")
                if self.leftarm and self.rightarm:
                    joints = self.both_arm_cmd(t_counter=self.t_counter-self.tc3, current_js=angle, goal_time_l=self.t2l,  T_init_l=self.T_post_grasp_l, T_final_l=self.T_pre_place_l,
                                      goal_time_r=self.t2r, T_init_r=self.T_post_grasp_r, T_final_r=self.T_pre_place_r)

                elif self.leftarm:
                    joints = self.left_arm_cmd(t_counter=self.t_counter-self.tc3, current_js=angle, goal_time_l=self.t2l,  T_init_l=self.T_post_grasp_l, T_final_l=self.T_pre_place_l)
                elif self.rightarm:
                    joints = self.right_arm_cmd(t_counter=self.t_counter-self.tc3, current_js=angle, goal_time_r=self.t2r, T_init_r=self.T_post_grasp_r, T_final_r=self.T_pre_place_r)
                else:
                    joints = np.concatenate((np.array([0.0 for _ in range(7)]), np.array([0.0 for _ in range(7)])))
                self.prev_joints = joints
            
            #------ Pose ----
            elif self.t_counter <= self.tc5:
                if self.t_counter<=self.tc4+1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching pose => task2 ...")
                elif self.t_counter >= self.tc5-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached ...")
                if self.leftarm and self.rightarm:
                    joints = self.both_arm_cmd(t_counter=self.t_counter-self.tc4, current_js=angle, goal_time_l=self.t_offset,  T_init_l=self.T_pre_place_l, T_final_l=self.T_2l,
                                      goal_time_r=self.t2r, T_init_r=self.T_pre_place_r, T_final_r=self.T_2r)

                elif self.leftarm:
                    joints = self.left_arm_cmd(t_counter=self.t_counter-self.tc4, current_js=angle, goal_time_l=self.t_offset,  T_init_l=self.T_pre_place_l, T_final_l=self.T_2l)
                elif self.rightarm:
                    joints = self.right_arm_cmd(t_counter=self.t_counter-self.tc4, current_js=angle, goal_time_r=self.t_offset, T_init_r=self.T_pre_place_r, T_final_r=self.T_2r)
                else:
                    joints = np.concatenate((np.array([0.0 for _ in range(7)]), np.array([0.0 for _ in range(7)])))
                self.prev_joints = joints

            # ------ Gripper --------
            elif not self.grasp_for and not self.grasp_fol:
                if not self.gripper_callback_status:
                    self.get_logger().info(f"Did not receive joint states of gripper... trying again!")
                    return
                else:
                    langle = np.deg2rad(self.gripper_cl)
                    rangle = np.deg2rad(self.gripper_cr)
                    
                    force = [1]*12
                    velocity = [np.pi]*12
                    self.both_gripper_go(langle, rangle, force=force, speed=velocity)
                    self.grasp_fol = True
                    self.grasp_for = True
                    self.get_logger().info(f"---------Gripper opened.-------")
            
            #------ Post pose ----
            elif self.t_counter <= self.tc6:
                if self.t_counter<=self.tc5+1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching post pose => task2 ...")
                elif self.t_counter >= self.tc6-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached ...")
                if self.leftarm and self.rightarm:
                    joints = self.both_arm_cmd(t_counter=self.t_counter-self.tc5, current_js=angle, goal_time_l=self.t_offset,  T_init_l=self.T_2l, T_final_l=self.T_post_place_l,
                                      goal_time_r=self.t2r, T_init_r=self.T_2r, T_final_r=self.T_post_place_r)

                elif self.leftarm:
                    joints = self.left_arm_cmd(t_counter=self.t_counter-self.tc5, current_js=angle, goal_time_l=self.t_offset,  T_init_l=self.T_2l, T_final_l=self.T_post_place_l)
                elif self.rightarm:
                    joints = self.right_arm_cmd(t_counter=self.t_counter-self.tc5, current_js=angle, goal_time_r=self.t_offset, T_init_r=self.T_2r, T_final_r=self.T_post_place_r)
                else:
                    joints = np.concatenate((np.array([0.0 for _ in range(7)]), np.array([0.0 for _ in range(7)])))
                self.prev_joints = joints
            
            ############# Task 3 : return #############
            elif self.t_counter <= self.tc7:
                if self.t_counter<=self.tc6+1/self.sampling_frequency:
                    self.get_logger().info(f"Returning to home pose...")
                elif self.t_counter >= self.tc7-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached Initial pose...")
                if self.leftarm and self.rightarm:
                    joints = self.both_arm_cmd(t_counter=self.t_counter-self.tc6, current_js=angle, goal_time_l=self.return_t, T_init_l=self.T_post_place_l, T_final_l=self.T_init_l,
                                               goal_time_r=self.t3r, T_init_r=self.T_post_place_r, T_final_r=self.T_init_r)

                elif self.leftarm:
                    joints = self.left_arm_cmd(t_counter=self.t_counter-self.tc6, current_js=angle, goal_time_l=self.return_t, T_init_l=self.T_post_place_l, T_final_l=self.T_init_l)
                elif self.rightarm:
                    joints = self.right_arm_cmd(t_counter=self.t_counter-self.tc6, current_js=angle, goal_time_r=self.return_t, T_init_r=self.T_post_place_r, T_final_r=self.T_init_r)
                else:
                    joints = np.concatenate((np.array([0.0 for _ in range(7)]), np.array([0.0 for _ in range(7)])))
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
