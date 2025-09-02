import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, Bool
import numpy as np

class PauseUnpause(Node):
    def __init__(self):
        super().__init__('pause_play')
        self.publisher_ = self.create_publisher(Bool, '/pause_play', 10)
        self.timer = self.create_timer(0.01, self.timer_callback)  # 100 Hz
        self.counter = 0
        self.declare_parameter('pause', True)
        self.pause = self.get_parameter('pause').get_parameter_value().bool_value
    def timer_callback(self):
        msg = Bool()
        msg.data = self.pause
        self.publisher_.publish(msg)
        self.get_logger().info(f"pause:{self.pause}")

def main(args=None):
    rclpy.init(args=args)
    node = PauseUnpause()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
