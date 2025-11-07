import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
import numpy as np

class TrajectorySubscriber(Node):
    def __init__(self):
        super().__init__('trajectory_subscriber')

        # Subscriber: listens to planned trajectory
        self.subscription = self.create_subscription(
            Float64MultiArray,
            'planned_trajectory',
            self.listener_callback,
            10)
        self.subscription  # prevent unused variable warning

        # Publisher: republishes to position_controller
        self.publisher_ = self.create_publisher(
            Float64MultiArray,
            '/position_controller/commands', 
            10)

        self.get_logger().info("Trajectory subscriber started. Listening on /planned_trajectory")

    def listener_callback(self, msg: Float64MultiArray):
        # Log received trajectory point
        # Republish to /position_controller/commands
        joints = np.concatenate((msg.data, [0.0 for _ in range(7)]))
        msg = Float64MultiArray()
            
        msg.data = [joints[0], joints[1], joints[2], joints[3], joints[4], joints[5], joints[6], 
                    joints[7], joints[8], joints[9], joints[10], joints[11], joints[12], joints[13], 0.0, 0.0]
        self.publisher_.publish(msg)
        self.get_logger().info(f"Received trajectory point: {msg.data}")
        #self.get_logger().info("Republished to /position_controller/commands")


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
