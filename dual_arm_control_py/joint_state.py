from rclpy.node import Node
from sensor_msgs.msg import JointState
from darm_msgs.msg import UiStatus
import gripper_msgs.msg
import numpy as np
import rclpy

class JointStateMerger(Node):
    def __init__(self):
        super().__init__('joint_state_merger')
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.create_timer(0.001, self.publish_joint_state)
        self.create_subscription(UiStatus, '/svaya/ui/status', self.arm_callback, 10)
        self.create_subscription(gripper_msgs.msg.TesolloStatus, "/svaya/ui/gripper/status",self.gripper_callback,10)
        self.arm_f = False
        self.gripper_f = False
        self.joint_positions = {}
        self.joint_names_arm = ['J1_left', 'J2_left', 'J3_left', 'J4_left', 'J5_left', 'J6_left', 'J7_left',
                            'J1_right', 'J2_right', 'J3_right', 'J4_right', 'J5_right', 'J6_right', 'J7_right', 'neck_joint', 'head_joint']
        self.joint_names_gripper = ['L_F1M1', 'L_F1M2', 'L_F1M3', 'L_F1M4', 'L_F2M1', 'L_F2M2', 'L_F2M3', 'L_F2M4', 'L_F3M1', 'L_F3M2', 'L_F3M3', 'L_F3M4', 
                            'R_F1M1', 'R_F1M2', 'R_F1M3', 'R_F1M4', 'R_F2M1', 'R_F2M2', 'R_F2M3', 'R_F2M4', 'R_F3M1', 'R_F3M2', 'R_F3M3', 'R_F3M4']

    def arm_callback(self, msg: UiStatus):
        self.positions_arm = np.concatenate((msg.left_arm.position, msg.right_arm.position, msg.head.position))
        self.arm_f = True

    def gripper_callback(self, msg):
        self.positions_gripper = []
        for i, tesollo in enumerate(msg.tesollo_status):
            for j, finger in enumerate(tesollo.finger_status):
                positions = list(finger.position)
                self.positions_gripper.extend(positions)
        self.gripper_f = True

    def publish_joint_state(self):
        if self.arm_f and self.gripper_f:
            js = JointState()
            js.header.stamp = self.get_clock().now().to_msg()
            js.name = list(np.concatenate((self.joint_names_arm, self.joint_names_gripper)))
            js.position = list(np.concatenate((self.positions_arm, self.positions_gripper)))
            self.joint_pub.publish(js)

def main():
    rclpy.init()
    node = JointStateMerger()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
