import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
import math
from dual_arm_control_py.online_trajectory_generator_dh import TrajectoryGenerator
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
#from dual_arm_control_py.traj_generator_ik import TrajectoryGenerator
from sensor_msgs.msg import JointState
import numpy as np
import pandas as pd
from dualarm_custom_msgs.msg import TrajStatus 
import time

class PositionCommander(Node):
    def __init__(self):
        super().__init__('position_commander')
        #----------- DO NOT MODIFY------------
        self.publisher_ = self.create_publisher(Float64MultiArray, '/position_controller/commands', 10)
        self.publisher_ee = self.create_publisher(TrajStatus, '/fk/left_right/ee_pose', 10)
        self.publisher_ee_d = self.create_publisher(TrajStatus, '/desired/left_right/ee_pose', 10)
        self.gripper_publisher_ = self.create_publisher(JointTrajectory, '/gripper_position_controller/joint_trajectory', 10)
        self.subscription = self.create_subscription(JointState,'/joint_states',self.listener_callback,10)
        self.num_joints = 16  # Adjust according to your robot
        self.js = None
        self.joint_names = [
            'J1_left', 'J2_left', 'J3_left', 'J4_left', 'J5_left', 'J6_left', 'L_link7_to_flange',
            'J1_right', 'J2_right', 'J3_right', 'J4_right', 'J5_right', 'J6_right', 'R_link7_to_flange',
            'neck_joint', 'head_joint']
        self.gripper_joints = ["L_F1M1", "L_F1M2", "L_F1M3", "L_F1M4", "L_F2M1", "L_F2M2", "L_F2M3", "L_F2M4", "L_F3M1", "L_F3M2", "L_F3M3", "L_F3M4", 
                            "R_F1M1", "R_F1M2", "R_F1M3", "R_F1M4", "R_F2M1", "R_F2M2", "R_F2M3", "R_F2M4", "R_F3M1", "R_F3M2", "R_F3M3", "R_F3M4"]
        self.ordered_positions = None #[0.0 for _ in range(len(self.joint_names))]
        self.prev_joints = None
        self.traj_status = False
        self.prev_pose_ee = None
        self.prev_posed_ee = None
        self.sampling_frequency = 100
        self.obj_r = TrajectoryGenerator(controller=False, null_space=True, sampling_frequency=self.sampling_frequency)
        self.obj_l = TrajectoryGenerator(controller=False, null_space=True, sampling_frequency=self.sampling_frequency)
        self.timer = self.create_timer(1/self.sampling_frequency, self.timer_callback)  # 100 Hz
        self.dh_l = self.obj_r.dh_l
        l1,l2,l3,l4,l5 = self.dh_l
        self.t_counter = 0.0
        self.T_init_l = np.array([[0, -1, 0, 0], 
                                 [0, 0, -1, l1+l2+l3+l4+l5], 
                                 [1, 0, 0, 0], 
                                 [0, 0, 0, 1]])
        self.T_init_r = np.array([[0, -1, 0, 0], 
                                 [0, 0, -1, -l1-l2-l3-l4-l5], 
                                 [1, 0, 0, 0], 
                                 [0, 0, 0, 1]])
        
        self.T_pre_grasp_l = np.array([[0, 0.866, -0.5, l4+l5], 
                                 [0, 0.5, 0.866, 0.3], 
                                 [1, 0, 0, -l3], 
                                 [0, 0, 0, 1]])
        self.T_pre_grasp_r = np.array([[0, 0.866, 0.5, l4+l5], 
                                 [0, -0.5, 0.866, -0.3], 
                                 [1, 0, 0, -l3], 
                                 [0, 0, 0, 1]])
        self.T_post_grasp_l = np.array([[0, 0.866, -0.5, l4+l5], 
                                 [0, 0.5, 0.866, 0.3], 
                                 [1, 0, 0, -l3], 
                                 [0, 0, 0, 1]])
        self.T_post_grasp_r = np.array([[0, 0.866, 0.5, l4+l5], 
                                 [0, -0.5, 0.866, -0.3], 
                                 [1, 0, 0, -l3], 
                                 [0, 0, 0, 1]])
        
        #--------------------------------------------------------------------
        #--------------------------------------------------------------------

        #--------- MODIFY ACCORDINGLY-----------------

        self.t1l=20
        self.t1r=20
        self.t_offset = 3
        self.grasp_offset_t = 2
        self.return_t=10
        self.t2l=20
        self.t2r=20
        self.t3l=20
        self.t3r=20
        self.t4l=20
        self.t4r=20
        self.grasp_t = 2
        self.total_time= max(self.t1l, self.t1r)+self.t_offset+max(self.t2l, self.t2r)+max(self.t3l, self.t3r)+max(self.t4l, self.t4r)
        self.leftarm = True
        self.rightarm= True
        self.grasp_fcl = False
        self.grasp_fol = False
        self.grasp_fcr = False
        self.grasp_for = False
        self.fk_ee_pose_plot = True
        self.desired_ee_pose_plot = True
        
        self.T_obj = np.array([[1, 0, 0, 0.4], 
                                 [0, 1, 0, 0.45], 
                                 [0, 0, 1, -l3], 
                                 [0, 0, 0, 1]])
        self.T_offset_l = np.array([[1, 0, 0, 0.4], 
                                 [0, 1, 0, 0.45], 
                                 [0, 0, 1, -0.2], 
                                 [0, 0, 0, 1]])
        self.T_handover_l = np.array([[0, 1, 0, 0.4], 
                                 [0, 0, 1, 0.05], 
                                 [1, 0, 0, -0.4], 
                                 [0, 0, 0, 1]])
        self.T_handover_r = np.array([[0, 1, 0, 0.4], 
                                 [0, 0, 1, -0.05], 
                                 [1, 0, 0, -l2], 
                                 [0, 0, 0, 1]])
        self.T_put = np.array([[0, 0.5, 0.866, 0.4], 
                                 [0, -0.866, 0.5, -0.3], 
                                 [1, 0, 0, -0.4], 
                                 [0, 0, 0, 1]])
        self.T_1l = self.T_obj
        self.T_1r = self.T_init_r
        self.T_2l_o = self.T_offset_l
        self.T_2r_o = self.T_init_r
        self.T_2l = self.T_handover_l
        self.T_2r = self.T_handover_r
        self.T_3l = self.T_init_l
        self.T_3r = self.T_put
        self.T_4l = self.T_init_l
        self.T_4r = self.T_init_r
        

    def listener_callback(self, msg):
        name_to_position = dict(zip(msg.name, msg.position))
        self.ordered_positions = [name_to_position.get(self.joint_names[i], float('nan')) for i in range(len(self.joint_names))]
    
    def both_arm_cmd(self, t_counter, ordered_positions, goal_time_l,  T_init_l, T_final_l, goal_time_r, T_init_r, T_final_r, leftarm=True, rightarm=True):
        joints = np.concatenate((self.obj_l.get_joints(t=t_counter, traj_time=goal_time_l, 
                                                        theta=[ordered_positions[0], ordered_positions[1], ordered_positions[2], 
                                                               ordered_positions[3], ordered_positions[4], ordered_positions[5], 
                                                               ordered_positions[6], ordered_positions[7], ordered_positions[8], 
                                                               ordered_positions[9], ordered_positions[10], ordered_positions[11], 
                                                               ordered_positions[12], ordered_positions[13]], 
                                                        dh_l=self.obj_l.dh_l, T_init=T_init_l, T_final=T_final_l,
                                                        leftarm_f= leftarm, rightarm_f= not rightarm), 
                                        self.obj_r.get_joints(t=t_counter, traj_time=goal_time_r, 
                                                        theta=[ordered_positions[0], ordered_positions[1], ordered_positions[2], 
                                                               ordered_positions[3], ordered_positions[4], ordered_positions[5], 
                                                               ordered_positions[6], ordered_positions[7], ordered_positions[8], 
                                                               ordered_positions[9], ordered_positions[10], ordered_positions[11], 
                                                               ordered_positions[12], ordered_positions[13]], 
                                                        dh_l=self.obj_r.dh_l, T_init=T_init_r, T_final=T_final_r,
                                                        leftarm_f= not leftarm, rightarm_f=rightarm)))
        msg = Float64MultiArray()
        msg.data = [joints[0], joints[1], joints[2], joints[3], joints[4], joints[5], joints[6], joints[7], joints[8], joints[9], joints[10], joints[11], joints[12], joints[13], 0.0, 0.0]
        self.publisher_.publish(msg)
        return joints

    def left_arm_cmd(self, t_counter, ordered_positions, goal_time_l,  T_init_l, T_final_l,leftarm=True, rightarm=False):
        joints = np.concatenate((self.obj_l.get_joints(t=t_counter, traj_time=goal_time_l, 
                                                        theta=[ordered_positions[0], ordered_positions[1], ordered_positions[2], 
                                                               ordered_positions[3], ordered_positions[4], ordered_positions[5], 
                                                               ordered_positions[6], ordered_positions[7], ordered_positions[8], 
                                                               ordered_positions[9], ordered_positions[10], ordered_positions[11], 
                                                               ordered_positions[12], ordered_positions[13]],
                                                        dh_l=self.obj_l.dh_l, T_init=T_init_l, T_final=T_final_l,
                                                        leftarm_f=leftarm, rightarm_f=rightarm), 
                                        np.array([0.0 for _ in range(7)])))
        msg = Float64MultiArray()
        msg.data = [joints[0], joints[1], joints[2], joints[3], joints[4], joints[5], joints[6], joints[7], joints[8], joints[9], joints[10], joints[11], joints[12], joints[13], 0.0, 0.0]
        self.publisher_.publish(msg)
        return joints

    def right_arm_cmd(self, t_counter, ordered_positions, goal_time_r, T_init_r, T_final_r, leftarm=False, rightarm=True):
        joints = np.concatenate((np.array([0.0 for _ in range(7)]), 
                                         self.obj_r.get_joints(t=t_counter, traj_time=goal_time_r, 
                                                        theta=[ordered_positions[0], ordered_positions[1], ordered_positions[2], 
                                                               ordered_positions[3], ordered_positions[4], ordered_positions[5], 
                                                               ordered_positions[6], ordered_positions[7], ordered_positions[8], 
                                                               ordered_positions[9], ordered_positions[10], ordered_positions[11], 
                                                               ordered_positions[12], ordered_positions[13]], 
                                                        dh_l=self.obj_r.dh_l, T_init=T_init_r, T_final=T_final_r,
                                                        leftarm_f=leftarm, rightarm_f=rightarm)))
        msg = Float64MultiArray()
        msg.data = [joints[0], joints[1], joints[2], joints[3], joints[4], joints[5], joints[6], joints[7], joints[8], joints[9], joints[10], joints[11], joints[12], joints[13], 0.0, 0.0]
        self.publisher_.publish(msg)
        return joints

    def timer_callback(self):
        if self.ordered_positions is None:
            return
        if self.t_counter<=self.total_time:
            self.traj_status = True
            #------ Task1--------
            if self.t_counter <= max(self.t1l, self.t1r): 
                if self.t_counter<=1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching object pose...")
                elif self.t_counter >= max(self.t1l, self.t1r)-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached reached pose...")
                if self.leftarm and self.rightarm:
                    joints = self.both_arm_cmd(t_counter=self.t_counter, ordered_positions=self.ordered_positions, goal_time_l=self.t1l,  T_init_l=self.T_init_l, T_final_l=self.T_1l,
                                      goal_time_r=self.t1r, T_init_r=self.T_init_r, T_final_r=self.T_1r)

                elif self.leftarm:
                    joints = self.left_arm_cmd(t_counter=self.t_counter, ordered_positions=self.ordered_positions, goal_time_l=self.t1l,  T_init_l=self.T_init_l, T_final_l=self.T_1l)
                elif self.rightarm:
                    joints = self.right_arm_cmd(t_counter=self.t_counter, ordered_positions=self.ordered_positions, goal_time_r=self.t1r, T_init_r=self.T_init_r, T_final_r=self.T_1r)
                else:
                    joints = np.concatenate((np.array([0.0 for _ in range(7)]), np.array([0.0 for _ in range(7)])))
                self.prev_joints = joints
            #-------Gripper------------
            elif not self.grasp_fcl:
                self.get_logger().info('Sent gripper position command to grasp.')
                traj = JointTrajectory()
                traj.joint_names = self.gripper_joints
                point = JointTrajectoryPoint()
                langle = np.deg2rad([-2.9,3.1,86,35.5,
                                    -2.8,11.6,87.7,37.7,
                                    -1.5,-6.4,90,40.2])
                rangle = np.deg2rad([-2.9,3.1,86,35.5,
                                    -2.8,11.6,87.7,37.7,
                                    -1.5,-6.4,90,40.2])
                angles = np.concatenate((langle,rangle))
                point.positions = [angles[i] for i in range(len(angles))]
                point.time_from_start.sec = 2
                traj.points.append(point)
                self.gripper_publisher_.publish(traj)
                time.sleep(self.grasp_t)
                self.grasp_fcl = True
            #------- up offset left
            elif self.t_counter <= max(self.t1l, self.t1r)+self.t_offset:
                if self.t_counter<=max(self.t1l, self.t1r)+1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching offset ...")
                elif self.t_counter >= max(self.t1l, self.t1r)+self.t_offset-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached offset pose ...")
                if self.leftarm and self.rightarm:
                    joints = self.both_arm_cmd(t_counter=self.t_counter-max(self.t1l, self.t1r), ordered_positions=self.ordered_positions, goal_time_l=self.t_offset,  T_init_l=self.T_1l, T_final_l=self.T_2l_o,
                                      goal_time_r=self.t_offset, T_init_r=self.T_1r, T_final_r=self.T_2r_o)

                elif self.leftarm:
                    joints = self.left_arm_cmd(t_counter=self.t_counter-max(self.t1l, self.t1r), ordered_positions=self.ordered_positions, goal_time_l=self.t_offset,  T_init_l=self.T_1l, T_final_l=self.T_2l_o)
                elif self.rightarm:
                    joints = self.right_arm_cmd(t_counter=self.t_counter-max(self.t1l, self.t1r), ordered_positions=self.ordered_positions, goal_time_r=self.t_offset, T_init_r=self.T_1r, T_final_r=self.T_2r_o)
                else:
                    joints = np.concatenate((np.array([0.0 for _ in range(7)]), np.array([0.0 for _ in range(7)])))
                self.prev_joints = joints
            
            #------ planning: task2 ----
            elif self.t_counter <= max(self.t1l, self.t1r)+max(self.t2l, self.t2r)+self.t_offset:
                if self.t_counter<=max(self.t1l, self.t1r)+self.t_offset+1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching handover pose => task2 ...")
                elif self.t_counter >= max(self.t1l, self.t1r)+max(self.t2l, self.t2r)+self.t_offset-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached handover pose ...")
                if self.leftarm and self.rightarm:
                    joints = self.both_arm_cmd(t_counter=self.t_counter-(max(self.t1l, self.t1r)+self.t_offset), ordered_positions=self.ordered_positions, goal_time_l=self.t2l,  T_init_l=self.T_2l_o, T_final_l=self.T_2l,
                                      goal_time_r=self.t2r, T_init_r=self.T_2r_o, T_final_r=self.T_2r)

                elif self.leftarm:
                    joints = self.left_arm_cmd(t_counter=self.t_counter-(max(self.t1l, self.t1r)+self.t_offset), ordered_positions=self.ordered_positions, goal_time_l=self.t2l,  T_init_l=self.T_2l_o, T_final_l=self.T_2l)
                elif self.rightarm:
                    joints = self.right_arm_cmd(t_counter=self.t_counter-(max(self.t1l, self.t1r)+self.t_offset), ordered_positions=self.ordered_positions, goal_time_r=self.t2r, T_init_r=self.T_2r_o, T_final_r=self.T_2r)
                else:
                    joints = np.concatenate((np.array([0.0 for _ in range(7)]), np.array([0.0 for _ in range(7)])))
                self.prev_joints = joints
            # ------ planning: obj gripping --------
            elif not self.grasp_fcr:
                self.get_logger().info('Sent gripper position command to grasp.')
                traj = JointTrajectory()
                traj.joint_names = self.gripper_joints
                point = JointTrajectoryPoint()
                langle = np.deg2rad([-2.9,3.1,86,35.5,
                                    -2.8,11.6,87.7,37.7,
                                    -1.5,-6.4,90,40.2])
                rangle = np.deg2rad([-2.9,3.1,86,35.5,
                                    -2.8,11.6,87.7,37.7,
                                    -1.5,-6.4,90,40.2])
                angles = np.concatenate((langle,rangle))
                point.positions = [angles[i] for i in range(len(angles))]
                point.time_from_start.sec = 1
                traj.points.append(point)
                self.gripper_publisher_.publish(traj)
                time.sleep(self.grasp_t)
                self.grasp_fcr = True
            elif not self.grasp_fol:
                self.get_logger().info('Sent gripper position command to grasp.')
                traj = JointTrajectory()
                traj.joint_names = self.gripper_joints
                point = JointTrajectoryPoint()
                langle = np.deg2rad([-2.9,3.1,86,35.5,
                                    -2.8,11.6,87.7,37.7,
                                    -1.5,-6.4,90,40.2])
                rangle = np.deg2rad([-2.9,3.1,86,35.5,
                                    -2.8,11.6,87.7,37.7,
                                    -1.5,-6.4,90,40.2])
                angles = np.concatenate((langle,rangle))
                point.positions = [angles[i] for i in range(len(angles))]
                point.time_from_start.sec = 1
                traj.points.append(point)
                self.gripper_publisher_.publish(traj)
                time.sleep(self.grasp_t)
                self.grasp_fol = True
            
            #------ planning: task3------
            elif self.t_counter <= max(self.t1l, self.t1r)+max(self.t2l, self.t2r)+max(self.t3l, self.t3r)+self.t_offset:
                if self.t_counter<=max(self.t1l, self.t1r)+max(self.t2l, self.t2r)+self.t_offset+1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching task3 pose...")
                elif self.t_counter >= max(self.t1l, self.t1r)+max(self.t2l, self.t2r)+max(self.t3l, self.t3r)+self.t_offset-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached task3 pose...")
                if self.leftarm and self.rightarm:
                    joints = self.both_arm_cmd(t_counter=self.t_counter-(max(self.t1l, self.t1r)+max(self.t2l, self.t2r)+self.t_offset), ordered_positions=self.ordered_positions, goal_time_l=self.t3l,  T_init_l=self.T_2l, T_final_l=self.T_3l,
                                      goal_time_r=self.t3r, T_init_r=self.T_2r, T_final_r=self.T_3r)

                elif self.leftarm:
                    joints = self.left_arm_cmd(t_counter=self.t_counter-(max(self.t1l, self.t1r)+max(self.t2l, self.t2r)+self.t_offset), ordered_positions=self.ordered_positions, goal_time_l=self.t3l,  T_init_l=self.T_2l, T_final_l=self.T_3l)
                elif self.rightarm:
                    joints = self.right_arm_cmd(t_counter=self.t_counter-(max(self.t1l, self.t1r)+max(self.t2l, self.t2r)+self.t_offset), ordered_positions=self.ordered_positions, goal_time_r=self.t3r, T_init_r=self.T_2r, T_final_r=self.T_3r)
                else:
                    joints = np.concatenate((np.array([0.0 for _ in range(7)]), np.array([0.0 for _ in range(7)])))
                self.prev_joints = joints
            #----- gripper-------
            elif not self.grasp_for:
                self.get_logger().info(f"Openning gripper...")
                traj = JointTrajectory()
                traj.joint_names = self.gripper_joints
                point = JointTrajectoryPoint()
                point.positions = [0.0]*24
                point.time_from_start.sec = 2
                traj.points.append(point)
                self.gripper_publisher_.publish(traj)
                self.get_logger().info('Sent gripper position command to open.')
                time.sleep(self.grasp_t)
                self.grasp_for = True
            #------ planning: task4----- 
            elif self.t_counter <= max(self.t1l, self.t1r)+max(self.t2l, self.t2r)+max(self.t3l, self.t3r)+max(self.t4l, self.t4r)+self.t_offset:
                if self.t_counter<=max(self.t1l, self.t1r)+max(self.t2l, self.t2r)+max(self.t3l, self.t3r)+self.t_offset+1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching =>task4...")
                elif self.t_counter >= max(self.t1l, self.t1r)+max(self.t2l, self.t2r)+max(self.t3l, self.t3r)+max(self.t4l, self.t4r)+self.t_offset-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached =>task4...")
                if self.leftarm and self.rightarm:
                    joints = self.both_arm_cmd(t_counter=self.t_counter-(max(self.t1l, self.t1r)+max(self.t2l, self.t2r)+max(self.t3l, self.t3r)+self.t_offset), ordered_positions=self.ordered_positions, goal_time_l=self.t4l,  T_init_l=self.T_3l, T_final_l=self.T_4l,
                                      goal_time_r=self.t4r, T_init_r=self.T_3r, T_final_r=self.T_4r)

                elif self.leftarm:
                    joints = self.left_arm_cmd(t_counter=self.t_counter-(max(self.t1l, self.t1r)+max(self.t2l, self.t2r)+max(self.t3l, self.t3r)+self.t_offset), ordered_positions=self.ordered_positions, goal_time_l=self.t4l,  T_init_l=self.T_3l, T_final_l=self.T_4l)
                elif self.rightarm:
                    joints = self.right_arm_cmd(t_counter=self.t_counter-(max(self.t1l, self.t1r)+max(self.t2l, self.t2r)+max(self.t3l, self.t3r)+self.t_offset), ordered_positions=self.ordered_positions, goal_time_r=self.t4r, T_init_r=self.T_3r, T_final_r=self.T_4r)
                else:
                    joints = np.concatenate((np.array([0.0 for _ in range(7)]), np.array([0.0 for _ in range(7)])))
                self.prev_joints = joints
            
            else:
                self.get_logger().info(f"Before end of task time => holding same position. Please check planning conditions.")
                msg = Float64MultiArray()
                joints = self.prev_joints
                msg.data = [joints[0], joints[1], joints[2], joints[3], joints[4], joints[5], joints[6], joints[7], joints[8], joints[9], joints[10], joints[11], joints[12], joints[13], 0.0, 0.0]
                self.publisher_.publish(msg)
            self.t_counter += 1/self.sampling_frequency
        else:
            if self.traj_status:
                self.traj_status = False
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
