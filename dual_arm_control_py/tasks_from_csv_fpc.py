import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, String
import math
from dual_arm_control_py.online_trajectory_generator_screw import TrajectoryGenerator
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
#from dual_arm_control_py.traj_generator_ik import TrajectoryGenerator
from sensor_msgs.msg import JointState
import numpy as np
import pandas as pd
from dualarm_custom_msgs.msg import TrajStatus 
import time
from dual_arm_control_py.utilities import pose_to_htm
import json



class PositionCommander(Node):
    def __init__(self):
        super().__init__('position_commander')
        #----------- DO NOT MODIFY------------
        self.publisher_ = self.create_publisher(Float64MultiArray, '/position_controller/commands', 10)
        self.publisher_ee = self.create_publisher(TrajStatus, '/fk/left_right/ee_pose', 10)
        self.publisher_ee_d = self.create_publisher(TrajStatus, '/desired/left_right/ee_pose', 10)
        self.gripper_publisher_ = self.create_publisher(JointTrajectory, '/gripper_position_controller/joint_trajectory', 10)
        self.create_subscription(JointState,'/joint_states',self.listener_callback,10)
        self.create_subscription(String, '/current_tasks', self.task_callback, 10)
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
        self.obj_r = TrajectoryGenerator(controller=True, null_space=True, sampling_frequency=self.sampling_frequency)
        self.obj_l = TrajectoryGenerator(controller=True, null_space=True, sampling_frequency=self.sampling_frequency)
        self.timer = self.create_timer(1/self.sampling_frequency, self.timer_callback)  # 100 Hz
        self.dh_l = self.obj_r.dh_l
        l1,l2,l3,l4,l5 = self.dh_l
        self.t_counter = 0.0
        self.pose_pick_l = None
        self.pose_pick_r = None
        self.pose_place = None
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

        self.t1l=10
        self.t1r=10
        self.grasp_offset_t = 2
        self.return_t=10
        self.t2l=10
        self.t2r=10
        self.grasp_t = 2
        self.total_time= max(self.t1l, self.t1r)
        self.leftarm = False
        self.rightarm= True
        self.grasp_fc = False
        self.grasp_fo = False
        self.fk_ee_pose_plot = True
        self.desired_ee_pose_plot = True
        self.save_joint_traj = True
        self.joint_traj = []


        ###     TASKS  
        self.T_1l = None
        self.T_1r = None
        self.T_2l = np.array([[0, -1, 0, l4+l5], 
                                 [0, 0, -1, 0.6], 
                                 [1, 0, 0, -l3], 
                                 [0, 0, 0, 1]])
        self.T_2r = np.array([[0, 0, 1, l4+l5+0.2], 
                                 [0, -1, 0, -0.6], 
                                 [1, 0, 0, -l3], 
                                 [0, 0, 0, 1]])
        

    def listener_callback(self, msg):
        name_to_position = dict(zip(msg.name, msg.position))
        self.ordered_positions = [name_to_position.get(self.joint_names[i], float('nan')) for i in range(len(self.joint_names))]
    
    def task_callback(self, msg):
        # Parse JSON string into dictionary
        row_dict = json.loads(msg.data)
        self.get_logger().info(f"Received tasks: {row_dict}")

        # Assign each row to its own variable
        self.pose_pick_l = row_dict.get("task1", [])
        self.pose_pick_r = row_dict.get("task2", [])
        self.T_1l = pose_to_htm(self.pose_pick_l)
        self.T_1r = pose_to_htm(self.pose_pick_r)
        

    def both_arm_cmd(self, t_counter, ordered_positions, goal_time_l,  T_init_l, T_final_l, goal_time_r, T_init_r, T_final_r, leftarm=True, rightarm=True):
        joints = np.concatenate((self.obj_l.get_joints(t=t_counter, traj_time=goal_time_l,
                                                    theta=[ordered_positions[0], ordered_positions[1], ordered_positions[2], ordered_positions[3],
                                                        ordered_positions[4], ordered_positions[5], ordered_positions[6], ordered_positions[7],
                                                        ordered_positions[8], ordered_positions[9], ordered_positions[10], ordered_positions[11],
                                                        ordered_positions[12], ordered_positions[13]], 
                                                    T_init=T_init_l, T_final=T_final_l,leftarm_f= leftarm, rightarm_f= not rightarm), 
                                self.obj_r.get_joints(t=t_counter, traj_time=goal_time_r, 
                                                    theta=[ordered_positions[0], ordered_positions[1], ordered_positions[2], ordered_positions[3],
                                                        ordered_positions[4], ordered_positions[5], ordered_positions[6], ordered_positions[7], 
                                                        ordered_positions[8], ordered_positions[9], ordered_positions[10], ordered_positions[11], 
                                                        ordered_positions[12], ordered_positions[13]], 
                                                    T_init=T_init_r, T_final=T_final_r,leftarm_f= not leftarm, rightarm_f=rightarm)))
        msg = Float64MultiArray()
        msg.data = [joints[0], joints[1], joints[2], joints[3], joints[4], joints[5], joints[6], joints[7], joints[8], joints[9], joints[10], joints[11], joints[12], joints[13], 0.0, 0.0]
        self.publisher_.publish(msg)
        return joints

    def left_arm_cmd(self, t_counter, ordered_positions, goal_time_l,  T_init_l, T_final_l,leftarm=True, rightarm=False):
        joints = np.concatenate((self.obj_l.get_joints(t=t_counter, traj_time=goal_time_l, 
                                                    theta=[ordered_positions[0], ordered_positions[1], ordered_positions[2], ordered_positions[3],
                                                        ordered_positions[4], ordered_positions[5], ordered_positions[6], ordered_positions[7],
                                                        ordered_positions[8], ordered_positions[9], ordered_positions[10], ordered_positions[11],
                                                        ordered_positions[12], ordered_positions[13]], 
                                                    T_init=T_init_l, T_final=T_final_l,leftarm_f=leftarm, rightarm_f=rightarm), 
                                np.array([0.0 for _ in range(7)])))
        msg = Float64MultiArray()
        msg.data = [joints[0], joints[1], joints[2], joints[3], joints[4], joints[5], joints[6], joints[7], joints[8], joints[9], joints[10], joints[11], joints[12], joints[13], 0.0, 0.0]
        self.publisher_.publish(msg)
        return joints

    def right_arm_cmd(self, t_counter, ordered_positions, goal_time_r, T_init_r, T_final_r, leftarm=False, rightarm=True):
        joints = np.concatenate((np.array([0.0 for _ in range(7)]), 
                                self.obj_r.get_joints(t=t_counter, traj_time=goal_time_r, 
                                                    theta=[ordered_positions[0], ordered_positions[1], ordered_positions[2], ordered_positions[3],
                                                        ordered_positions[4], ordered_positions[5], ordered_positions[6], ordered_positions[7],
                                                        ordered_positions[8], ordered_positions[9], ordered_positions[10], ordered_positions[11],
                                                        ordered_positions[12], ordered_positions[13]], 
                                                    T_init=T_init_r, T_final=T_final_r,leftarm_f=leftarm, rightarm_f=rightarm)))
        msg = Float64MultiArray()
        msg.data = [joints[0], joints[1], joints[2], joints[3], joints[4], joints[5], joints[6], joints[7], joints[8], joints[9], joints[10], joints[11], joints[12], joints[13], 0.0, 0.0]
        self.publisher_.publish(msg)
        return joints

    def timer_callback(self):
        if self.ordered_positions is None or self.pose_pick_r is None or self.T_1r is None:
            return
        if self.t_counter<=self.total_time:
            self.traj_status = True
            #------ planning: pregrasp--------
            if self.t_counter <= max(self.t1l, self.t1r): 
                if self.t_counter<=1/self.sampling_frequency:
                    self.get_logger().info(f"Reaching pre grasp pose...")
                elif self.t_counter >= max(self.t1l, self.t1r)-1/self.sampling_frequency:
                    self.get_logger().info(f"Reached pre grasp pose...")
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
                self.joint_traj.append(joints)
            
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
                if self.save_joint_traj:
                    columns = ["jl1", "jl2", "jl3", "jl4", "jl5", "jl6", "jl7", "jr1", "jr2", "jr3", "jr4", "jr5", "jr6", "jr7"]
                    df = pd.DataFrame(self.joint_traj, columns=columns)
                    df.to_csv("/home/cstar/Documents/dual_arm_ws/src/dual_arm_control_py/data/joint_traj.csv", index=False)
                    print("CSV file 'sample_rowwise_6x4.csv' has been created.")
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
