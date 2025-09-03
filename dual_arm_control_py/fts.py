from rclpy.node import Node
import rclpy

from std_msgs.msg import Bool, Float64MultiArray
from fts_msgs.msg import FtsData
import darm_msgs.msg

import numpy as np
import csv

class GetStatus(Node):
    def __init__(self):
        super().__init__('fts_node')

        self.create_subscription(FtsData, "/svaya/fts/status",self.fts_callback,10)
        
       
    def fts_callback(self, msg):
        self.ft_l = np.array([msg.data[0]])[0]
        self.get_logger().info(f"data: {self.ft_l.fx, self.ft_l.fy, self.ft_l.fz, self.ft_l.tx, self.ft_l.ty, self.ft_l.tz}")
        self.ft_r = np.array([msg.data[1]])[0]
        self.get_logger().info(f"data: {self.ft_r.fx, self.ft_r.fy, self.ft_r.fz, self.ft_r.tx, self.ft_r.ty, self.ft_r.tz}")
              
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