import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
import numpy as np
import time

import gripper_msgs.msg
import darm_msgs.msg

class TrajectorySubscriber(Node):
    def __init__(self):
        super().__init__('trajectory_subscriber')
        self.create_subscription(
            Float64MultiArray,
            '/planned_trajectory',
            self.listener_callback,
            10)
        self.pub_hw = self.create_publisher(darm_msgs.msg.UiCommand,"svaya/ui/command",10)
        self.sub = self.create_subscription(darm_msgs.msg.UiStatus, "svaya/ui/status",self.js_callback,10)

        self.get_logger().info("Trajectory subscriber started. Listening on /planned_trajectory")

    def js_callback(self, msg):
        status = darm_msgs.msg.UiStatus()
        status = msg
        self.joint_state_actual = np.concatenate((status.left_arm.position, status.right_arm.position))
        self.head_actual = status.head.position
        self.joint_callback_status  = True
    
    def listener_callback(self, msg: Float64MultiArray):
        joints = np.concatenate((msg.data,[0.0 for _ in range(7)])) 
        self.get_logger().info(f"Received trajectory point: {joints}")
    
        uicmd_msg  = darm_msgs.msg.UiCommand()
        uicmd_msg.developer_command.enable = True
        for i in range(16):
            dmsg=  darm_msgs.msg.JointCommand()
            if i<14:
                dmsg.position = joints[i]
            else:
                dmsg.position = self.head_actual[i-14]
            dmsg.velocity = 0.0
            uicmd_msg.developer_command.command.append(dmsg)
        
        self.pub_hw.publish(uicmd_msg)

def main(args=None):
    rclpy.init(args=args)
    node = TrajectorySubscriber()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
