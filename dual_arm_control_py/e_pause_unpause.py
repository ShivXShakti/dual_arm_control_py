import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, Bool

import pandas as pd
import numpy as np

class PauseUnpause(Node):
    def __init__(self):
        super().__init__('pause_unpause')
        self.publisher_ = self.create_publisher(Bool, '/pause_unpause', 10)
        self.timer = self.create_timer(0.01, self.timer_callback)  # 100 Hz
        self.counter = 0
        self.declare_parameter('pause_unpause', True)
        self.pause_unpause = self.get_parameter('pause_unpause').get_parameter_value().bool_value
    def timer_callback(self):
        msg = Bool()
        msg.data = self.pause_unpause
        self.publisher_.publish(msg)
        self.get_logger().info(f"pause_unpause:{self.pause_unpause}")

def main(args=None):
    rclpy.init(args=args)
    node = PauseUnpause()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
