import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
import math
from dual_arm_control_py.online_trajectory_generator_screw_nullspace_motion import TrajectoryGenerator
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
#from dual_arm_control_py.traj_generator_ik import TrajectoryGenerator
from sensor_msgs.msg import JointState
import numpy as np
import pandas as pd
import time
import csv
from dual_arm_control_py.utilities import csv_create_save

class PositionCommander(Node):
    def __init__(self):
        super().__init__('position_commander')
        ##### get parameters
        ##### software  
        self.publisher_ = self.create_publisher(Float64MultiArray, '/position_controller/commands', 10)
        self.gripper_publisher_ = self.create_publisher(JointTrajectory, '/gripper_position_controller/joint_trajectory', 10)
        self.subscription = self.create_subscription(JointState,'/joint_states',self.js_callback,10)
        self.num_joints = 16  # Adjust according to your robot
        self.js = None
        self.joint_names = [
            'J1_left', 'J2_left', 'J3_left', 'J4_left', 'J5_left', 'J6_left', 'L_link7_to_flange',
            'J1_right', 'J2_right', 'J3_right', 'J4_right', 'J5_right', 'J6_right', 'R_link7_to_flange',
            'neck_joint', 'head_joint']
        self.gripper_joints = ["L_F1M1", "L_F1M2", "L_F1M3", "L_F1M4", "L_F2M1", "L_F2M2", "L_F2M3", "L_F2M4", "L_F3M1", "L_F3M2", "L_F3M3", "L_F3M4", 
                            "R_F1M1", "R_F1M2", "R_F1M3", "R_F1M4", "R_F2M1", "R_F2M2", "R_F2M3", "R_F2M4", "R_F3M1", "R_F3M2", "R_F3M3", "R_F3M4"]
        #----------- DO NOT MODIFY------------

        self.sampling_frequency = 100    
        self.timer = self.create_timer(1/self.sampling_frequency, self.timer_callback)  # 100 Hz
        self.t_counter = 0.0
        self.js_prev = None
        self.joint_state_actual = np.zeros((14,))
        self.planner_obj = TrajectoryGenerator(sampling_frequency=self.sampling_frequency)
        self.controller_switch = self.planner_obj.controller_switch
        self.timer = self.create_timer(1/self.sampling_frequency, self.timer_callback)  # 100 Hz
        self.dh_l = self.planner_obj.dh_l
        l1,l2,l3,l4,l5 = self.dh_l

        self.joint_state_actual = None #[0.0 for _ in range(len(self.joint_names))]
        self.prev_joints = None
        self.traj_status = False
        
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
        self.T_post_grasp_l = np.array([[0, 0, -1, l4+l5], 
                                 [0, 1, 0, l1+l2], 
                                 [1, 0, 0, -l3], 
                                 [0, 0, 0, 1]])
        self.T_post_grasp_r = np.array([[0, 0, 1, l4+l5], 
                                 [0, -1, 0, -l1-l2], 
                                 [1, 0, 0, -l3-0.02], 
                                 [0, 0, 0, 1]])
        
        self.T_pre_place_l = np.array([[0, 0.7071, -0.7071, 0.5], 
                                 [0, 0.7071, 0.7071, l1+l2], 
                                 [1, 0, 0, -l3-0.15], 
                                 [0, 0, 0, 1]])
        self.T_pre_place_r = np.array([[0, 0.7071, 0.7071, 0.5], 
                                 [0, -0.7071, 0.7071, -l1-l2], 
                                 [1, 0, 0, -l3-0.15], 
                                 [0, 0, 0, 1]])
        self.T_post_place_l = np.array([[0, 0.7071, -0.7071, 0.4], 
                                 [0, 0.7071, 0.7071, l1+l2], 
                                 [1, 0, 0, -l3-0.15], 
                                 [0, 0, 0, 1]])
        self.T_post_place_r = np.array([[0, 0.7071, 0.7071, 0.4], 
                                 [0, -0.7071, 0.7071, -l1-l2], 
                                 [1, 0, 0, -l3-0.15], 
                                 [0, 0, 0, 1]])

        
        #--------------------------------------------------------------------
        #--------------------------------------------------------------------

        #--------- MODIFY ACCORDINGLY-----------------

        self.t1l=10
        self.t1r=10
        self.t_offset = 10
        self.grasp_offset_t = 2
        self.return_t=10
        self.null_t = 14
        self.t2l=10
        self.t2r=10
        self.t3l=10
        self.t3r=10

        self.tc1 = max(self.t1l, self.t1r)
        self.tc2 = self.tc1+self.t_offset
        self.tc3 = self.tc2+self.t_offset
        self.tn = self.tc3+self.null_t
        self.tc4 = self.tn+max(self.t2l, self.t2r)
        self.tc5 = self.tc4+self.t_offset
        self.tc6 = self.tc5+self.t_offset
        self.tc7 = self.tc6+self.return_t
        self.hold_f = False
        self.hold_t = self.tn
        self.grasp_t = 2
        self.total_time= self.tc7
        self.leftarm = True
        self.rightarm= True
        self.grasp_fcl = False
        self.grasp_fol = False
        self.grasp_fcr = False
        self.grasp_for = False
        self.save_js = False
        self.file_path_js = "/home/cstar/Documents/dual_arm_ws/src/dual_arm_control_py/data/bottle_insert1.csv"
        
        self.T_1l = np.array([[0, 0.7071, -0.7071, 0.5], 
                                 [0, 0.7071, 0.7071, l1+l2], 
                                 [1, 0, 0, -l3-0.15], 
                                 [0, 0, 0, 1]])
        self.T_1r = np.array([[0, 0.7071, 0.7071, 0.5], 
                                 [0, -0.7071, 0.7071, -l1-l2], 
                                 [1, 0, 0, -l3-0.15], 
                                 [0, 0, 0, 1]])
        
        self.T_2l = self.T_1l
        self.T_2r = self.T_1r
        

    def js_callback(self, msg):
        name_to_position = dict(zip(msg.name, msg.position))
        self.joint_state_actual = [name_to_position.get(self.joint_names[i], float('nan')) for i in range(len(self.joint_names))]
    
    def both_arm_cmd(self, t_counter, traj_time, current_js, T_init_l, T_final_l, T_init_r, T_final_r, nullspace_motion='fullbody',controller_switch='3'):
        joints = self.planner_obj.get_joints(t=t_counter, traj_time=traj_time,
                                                    theta=[current_js[0], current_js[1], current_js[2], current_js[3],
                                                        current_js[4], current_js[5], current_js[6], current_js[7],
                                                        current_js[8], current_js[9], current_js[10], current_js[11],
                                                        current_js[12], current_js[13]], 
                                                    T_init_l=T_init_l, T_final_l=T_final_l, T_init_r=T_init_r, T_final_r=T_final_r, controller_switch=controller_switch, nullspace_motion=nullspace_motion)
        msg = Float64MultiArray()
        msg.data = [joints[0], joints[1], joints[2], joints[3], joints[4], joints[5], joints[6], joints[7], joints[8], joints[9], joints[10], joints[11], joints[12], joints[13], 0.0, 0.0]
        self.publisher_.publish(msg)
        return joints

    
    def hold_arms(self, js_prev):
        msg = Float64MultiArray()
        joints = js_prev
        msg.data = [joints[0], joints[1], joints[2], joints[3], joints[4], joints[5], joints[6], joints[7], joints[8], joints[9], joints[10], joints[11], joints[12], joints[13], 0.0, 0.0]
        self.publisher_.publish(msg)
    
    def left_gripper_go(self, langles, grasp_t=2.0):
        traj = JointTrajectory()
        traj.joint_names = self.gripper_joints
        point = JointTrajectoryPoint()
        langle = langles
        rangle = [0.0]*12
        angles = np.concatenate((langle,rangle))
        point.positions = [angles[i] for i in range(len(angles))]
        point.time_from_start.sec = 2
        traj.points.append(point)
        self.gripper_publisher_.publish(traj)
        time.sleep(grasp_t)

    def right_gripper_go(self, rangles, grasp_t=2.0):
        traj = JointTrajectory()
        traj.joint_names = self.gripper_joints
        point = JointTrajectoryPoint()
        rangle = rangles
        langle = [0.0]*12
        angles = np.concatenate((langle,rangle))
        point.positions = [angles[i] for i in range(len(angles))]
        point.time_from_start.sec = 2
        traj.points.append(point)
        self.gripper_publisher_.publish(traj)
        time.sleep(grasp_t)

    def both_gripper_go(self, langles, rangles, grasp_t=2.0):
        traj = JointTrajectory()
        traj.joint_names = self.gripper_joints
        point = JointTrajectoryPoint()
        langle = langles
        rangle = rangles
        angles = np.concatenate((langle,rangle))
        point.positions = [angles[i] for i in range(len(angles))]
        point.time_from_start.sec = 2
        traj.points.append(point)
        self.gripper_publisher_.publish(traj)
        time.sleep(grasp_t)

    def timer_callback(self):
        if self.joint_state_actual is None:
            return
        if self.t_counter>=self.hold_t and self.hold_f:
            self.hold_arms(js_prev=self.prev_joints)
            return
        if self.t_counter<=self.total_time:
            self.traj_status = True
            angle = self.joint_state_actual
            if self.save_js:
                csv_create_save(self.file_path_js, angle)
            
            #############  TASK 1 ###################
            #------ Pre pose--------
            if self.t_counter <= self.tc1: 
                if self.t_counter<=1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching pregrasp pose...")
                elif self.t_counter >= self.tc1-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached pregrasp pose...")
              
                joints = self.both_arm_cmd(t_counter=self.t_counter, current_js=angle, traj_time=self.t1l,  T_init_l=self.T_init_l, T_final_l=self.T_pre_grasp_l,
                                    T_init_r=self.T_init_r, T_final_r=self.T_pre_grasp_r)

                self.prev_joints = joints
            
            #------ Pose-------
            elif self.t_counter <= self.tc2:
                if self.t_counter<=self.tc1+1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching grasp pose ...")
                elif self.t_counter >= self.tc2-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached grasp pose ...")
                joints = self.both_arm_cmd(t_counter=self.t_counter-self.tc1, current_js=angle, traj_time=self.t_offset,  T_init_l=self.T_pre_grasp_l, T_final_l=self.T_1l,
                                    T_init_r=self.T_pre_grasp_r, T_final_r=self.T_1r)
                self.prev_joints = joints

            #-------Gripper------------
            elif not self.grasp_fcl and not self.grasp_fcr:
                langle = np.deg2rad([-2.9,3.1,86,35.5,
                            -2.8,11.6,87.7,37.7,
                            -1.5,-6.4,90,40.2])
                rangle = np.deg2rad([-2.9,3.1,86,35.5,
                            -2.8,11.6,87.7,37.7,
                            -1.5,-6.4,90,40.2])
                self.both_gripper_go(langles=langle, rangles=rangle)
                self.grasp_fcl = True
                self.grasp_fcr = True
                self.get_logger().info(f"---------Gripper closed.-------")

            #------- Post pose --------
            elif self.t_counter <= self.tc3:
                if self.t_counter<=self.tc2+1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching post grasp pose ...")
                elif self.t_counter >= self.tc3-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached post grasp pose ...")
                joints = self.both_arm_cmd(t_counter=self.t_counter-self.tc2, current_js=angle, traj_time=self.t_offset,  T_init_l=self.T_1l, T_final_l=self.T_post_grasp_l,
                                    T_init_r=self.T_1r, T_final_r=self.T_post_grasp_r)
                self.prev_joints = joints

            #---------Null motion ---------
            elif self.t_counter <= self.tn:
                if self.t_counter<=self.tc3+1/self.sampling_frequency:
                    self.get_logger().info(f"Performing Null motion ...")
                elif self.t_counter >= self.tn-1/self.sampling_frequency:
                    self.get_logger().info(f"Null motion ended ...")
                
                joints = self.both_arm_cmd(t_counter=self.t_counter-self.tc3, current_js=angle, traj_time=self.null_t,  T_init_l=self.T_post_grasp_l, T_final_l=self.T_post_grasp_l,
                                    T_init_r=self.T_post_grasp_r, T_final_r=self.T_post_grasp_r, nullspace_motion='nullbody')
                self.prev_joints = joints

            ############## TASK 2 ######################
            #------ Pre pose ----
            elif self.t_counter <= self.tc4:
                if self.t_counter<=self.tn+1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching pre pose => task2 ...")
                elif self.t_counter >= self.tc4-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached ...")
                joints = self.both_arm_cmd(t_counter=self.t_counter-self.tn, current_js=angle, traj_time=self.t2l,  T_init_l=self.T_post_grasp_l, T_final_l=self.T_pre_place_l,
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
                self.prev_joints = joints

            # ------ Gripper --------
            elif not self.grasp_for and not self.grasp_fol:
                langle = [0.0]*12
                rangle = [0.0]*12
                
                self.both_gripper_go(langles=langle, rangles=rangle)
                self.grasp_for = True
                self.grasp_fol = True
                self.get_logger().info(f"---------Gripper opened.-------")
            
            #------ Post pose ----
            elif self.t_counter <= self.tc6:
                if self.t_counter<=self.tc5+1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching post pose => task2 ...")
                elif self.t_counter >= self.tc6-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached ...")
                joints = self.both_arm_cmd(t_counter=self.t_counter-self.tc5, current_js=angle, traj_time=self.t_offset,  T_init_l=self.T_2l, T_final_l=self.T_post_place_l,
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
                self.prev_joints = joints

            else:
                self.get_logger().info(f"Before end of task time => holding same position. Please check planning conditions.")
                self.hold_arms(js_prev=self.prev_joints)
            self.t_counter += 1/self.sampling_frequency
        else:
            if self.traj_status:
                self.traj_status = False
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
