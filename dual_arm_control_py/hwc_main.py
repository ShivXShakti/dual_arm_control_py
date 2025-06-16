import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
#from dual_arm_control_py.traj_generator_ik import TrajectoryGenerator
from dual_arm_control_py.online_trajectory_generator import TrajectoryGenerator
from sensor_msgs.msg import JointState
import darm_msgs.msg
import numpy as np
import time
import threading

class PositionCommander(Node):
    def __init__(self):
        super().__init__('position_commander')
        self.sampling_frequency = 100    
        self.timer = self.create_timer(1/self.sampling_frequency, self.timer_callback)  # 100 Hz
        self.obj = TrajectoryGenerator()
        self.t_counter = 0.0
        self.js_prev = None
        self.joint_state_actual = np.zeros((14,))

        #### hwc
        self.status = darm_msgs.msg.UiStatus()
        self.obj_l = TrajectoryGenerator()
        self.obj_r = TrajectoryGenerator()
        self.dh_l = self.obj_l.dh_l
        l1,l2,l3,l4,l5 = self.dh_l
        self.joint_callback_status = False
        self.pub = self.create_publisher(darm_msgs.msg.UiCommand,"svaya/ui/command",10)
        self.sub = self.create_subscription(darm_msgs.msg.UiStatus, "svaya/ui/status",self.callback,10)


        self.obj_reach_l = 10
        self.obj_reach_r = 20
        self.leftarm = False
        self.rightarm= False

        self.T_init_l = np.array([[0, -1, 0, 0], 
                                 [0, 0, -1, 0.10555+0.176+0.3+0.32+0.225], #0.10555,0.176,0.3,0.32,0.2251
                                 [1, 0, 0, 0], 
                                 [0, 0, 0, 1]])
        
        self.T_final_l = np.array([[0, -1, 0, 0], 
                                 [1, 0, 0, l1+l2], #0.10555,0.176,0.3,0.32,0.2251
                                 [0, 0, 1, -l3-l4-l5], 
                                 [0, 0, 0, 1]])
        """self.T_final_l = np.array([[0, -1, 0, 0.6], 
                                 [1, 0, 0, l1+l2], #0.10555,0.176,0.3,0.32,0.2251
                                 [0, 0, 1, -l3], 
                                 [0, 0, 0, 1]])"""
        
        self.T_init_r = np.array([[0, -1, 0, 0], 
                                 [0, 0, -1, -l1-l2-l3-l4-l5], 
                                 [1, 0, 0, 0], 
                                 [0, 0, 0, 1]])
        self.T_final_r = np.array([[0, -1, 0, 0], 
                                 [-1, 0, 0, -l1-l2], 
                                 [0, 0, -1, -l3-l4-l5], 
                                 [0, 0, 0, 1]])
        ### obj
        self.T_final_r = np.array([[0, 0.866, 0.5, l4+l5], 
                                 [0, -0.5, 0.866, -0.3], 
                                 [1, 0, 0, -l3], 
                                 [0, 0, 0, 1]])
        """self.T_final_r = np.array([[0, -1, 0, 0.6], 
                                 [-1, 0, 0, -l1-l2], 
                                 [0, 0, -1, -l3], 
                                 [0, 0, 0, 1]])"""


    def timer_callback(self):
        if not self.joint_callback_status:
            self.get_logger().info(f"Did not receive joint states... trying again!")
            return
        else:
            if self.t_counter<self.obj.traj_time:
                angle = self.joint_state_actual
                target_angle = np.concatenate((self.obj_l.get_joints(t=self.t_counter, traj_time=self.obj_reach_l, theta=angle, 
                                                     dh_l=self.obj_l.dh_l, T_init=self.T_init_l, T_final=self.T_final_l,leftarm_f=True, rightarm_f=False), 
                                 self.obj_r.get_joints(t=self.t_counter, traj_time=self.obj_reach_r, theta=angle, 
                                                     dh_l=self.obj_r.dh_l, T_init=self.T_init_r, T_final=self.T_final_r,leftarm_f=False, rightarm_f=True)))        
                #target_angle = self.obj.get_joints(self.t_counter, angle[7:14], self.obj.dh_l)
                self.js_prev = target_angle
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
                self.t_counter += 1/self.sampling_frequency
                self.pub.publish(uicmd_msg)
            else:
                uicmd_msg  = darm_msgs.msg.UiCommand()
                uicmd_msg.developer_command.enable = True

                for i in range(16):
                    dmsg=  darm_msgs.msg.JointCommand()
                    if i<14:
                        dmsg.position = self.js_prev[i]
                    else:
                        dmsg.position = 0.0
                    dmsg.velocity = 0.0
                    uicmd_msg.developer_command.command.append(dmsg)
                self.pub.publish(uicmd_msg)
                if self.joint_callback_status:
                    self.get_logger().info(f"---------Execution completed.-------")
                    self.joint_callback_status  = False
                
                
    def callback(self, msg):
        self.status = msg
        self.joint_state_actual = np.concatenate((self.status.left_arm.position, self.status.right_arm.position))
        self.joint_callback_status  = True

def main(args=None):
    rclpy.init(args=args)
    node = PositionCommander()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
