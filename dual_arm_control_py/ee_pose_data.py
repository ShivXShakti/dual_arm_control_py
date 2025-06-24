import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
import os
import csv
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from dual_arm_control_py.online_trajectory_generator_screw import TrajectoryGenerator
import time


class PoseSubscriber(Node):
    def __init__(self):
        super().__init__('ee_sub')
        self.create_subscription(Float64MultiArray, '/fk/left_right/ee_pose', self.fk_ee_callback, 10)
        self.create_subscription(Float64MultiArray, '/desired/left_right/ee_pose', self.desired_ee_callback, 10)
        
        self.fk_ee_pose_f = False
        self.desired_ee_pose_f =False
        
        self.execution_f = False

        self.create_timer(20, self.timer_callback) # 2sec

        self.file_path_fk = '/home/cstar/Documents/dual_arm_ws/src/dual_arm_control_py/data/fk_ee_pose_1.csv'
        self.file_path_desired = '/home/cstar/Documents/dual_arm_ws/src/dual_arm_control_py/data/desired_ee_pose_1.csv'
        self.create_csv(self.file_path_fk)
        self.create_csv(self.file_path_desired)

        #-----plot ------
        self.xal_data = []
        self.yal_data = []
        self.zal_data = []
        self.xar_data = []
        self.yar_data = []
        self.zar_data = []

        self.xdl_data = []
        self.ydl_data = []
        self.zdl_data = []
        self.xdr_data = []
        self.ydr_data = []
        self.zdr_data = []

        self.fk_pose_ee_status = None
        self.desired_pose_ee_status= None
        self.plot_2d = True
        self.plot_3d = True
        self.plot = True
        
        
    def create_csv(self, file_path):
        if not os.path.exists(file_path):
            with open(file_path, mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(['pose_{}'.format(i) for i in range(6)])

    def fk_ee_callback(self, msg):
        self.fk_ee_pose_f = True
        self.fk_pose_ee_status = msg.status
        with open(self.file_path_fk, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(msg.data.data)
        self.get_logger().info(f"fk saved pose: {msg.data.data}")
    
    def desired_ee_callback(self, msg):
        self.desired_ee_pose_f = True
        self.desired_pose_ee_status = msg.status
        with open(self.file_path_desired, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(msg.data.data)
        self.get_logger().info(f"desired saved pose: {msg.data.data}")

    def plot_3d_data(self):
        if len(self.x_data) < 2:
            self.get_logger().warn("Not enough data for plotting.")
            return

        self.get_logger().info('Plotting 3D data...')
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(self.x_data, self.y_data, self.z_data, marker='o', linestyle='-')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('3D End Effector Trajectory')
        plt.show()
    def plot_2d_data(self):
        fig, ((ax1, ax2, ax3), (ax4,ax5,ax6)) = plt.subplot(2,3)
        ax1.plot(self.xal_data, self.xdl_data)
        ax1.set_title("Left arm: X")

        ax2.plot(self.yal_data, self.ydl_data)
        ax2.set_title("Left arm: Y")

        ax3.plot(self.zal_data, self.zdl_data)
        ax1.set_title("Left arm: Z")

        ax4.plot(self.xar_data, self.xdr_data)
        ax4.set_title("Right arm: X")

        ax5.plot(self.yar_data, self.ydr_data)
        ax5.set_title("Right arm: Y")

        ax6.plot(self.zar_data, self.zdr_data)
        ax6.set_title("Right arm: Z")
        fig.tight_layout()
        plt.show()
    def plot_3d_data(self):
        fig = plt.figure(figsize=(5,5))
        ax = fig.add_subplot(111, projection='3d')
        ax.set_title('3D traj')
        ax.set_xlabel('X Axis')
        ax.set_ylabel('Y Axis')
        ax.set_zlabel('Z Axis')
        ax.plot3D(self.xal_data,self.yal_data,self.zal_data, color='blue', linewidth=2)

    def timer_callback(self):
        if not self.fk_ee_pose_f and not self.desired_ee_pose_f:
            self.get_logger().info(f"topic: '/fk/left_right/ee_pose' and '/desired/left_right/ee_pose' are not publishing data.")
        elif not self.fk_pose_ee_status and not self.desired_pose_ee_status:
            self.get_logger(f"")
            if self.plot_2d:
                self.plot_2d_data()
            if self.plot_3d:
                self.plot_3d_data()
            self.plot_2d = False
            self.plot_3d = False
            time.sleep(5)

def main(args = None):
    rclpy.init(args=args)
    node = PoseSubscriber()
    try:
        rclpy.spin(node=node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        
if __name__ == "__main__":
    main()