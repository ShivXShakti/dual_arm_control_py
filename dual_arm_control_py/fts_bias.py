from rclpy.node import Node
import rclpy

from std_msgs.msg import Bool, Float64MultiArray
from fts_msgs.msg import FtsData, FtsBias
import darm_msgs.msg

import numpy as np
import csv

class GetStatus(Node):
    def __init__(self):
        super().__init__('fts_bias_node')

        self.create_subscription(FtsData, "/svaya/fts/status",self.fts_callback,10)
        self.fts_bias_pub = self.create_publisher(FtsBias,"/svaya/fts/bias",10)
        self.timer = self.create_timer(1/100.0, self.timer_callback)  # 100 Hz
        self.once_f = False
    def fts_callback(self, msg):
        self.ft_l = np.array([msg.data[0]])[0]
        #self.get_logger().info(f"data: {self.ft_l.fx, self.ft_l.fy, self.ft_l.fz, self.ft_l.tx, self.ft_l.ty, self.ft_l.tz}")
        self.ft_r = np.array([msg.data[1]])[0]
        #self.get_logger().info(f"data: {self.ft_r.fx, self.ft_r.fy, self.ft_r.fz, self.ft_r.tx, self.ft_r.ty, self.ft_r.tz}")
    def timer_callback(self):
        if not self.once_f:
            fb = FtsBias()
            fb.fts_bias_command = [True, True]
            self.fts_bias_pub.publish(fb)
            self.once_f = True
              
def main(args = None):
    rclpy.init(args=args)
    node = GetStatus()
    try:
        rclpy.spin(node=node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        
if __name__ == "__main__":
    main()