import numpy as np
from scipy.linalg import logm, expm
import time
import sys
from scipy.spatial.transform import Rotation as R
#from python_pkg.jacobian import compute_jacobian
import logging
logging.basicConfig(level=logging.WARNING)
import pandas as pd
import core



class TrajectoryGenerator():
    def __init__(self, sampling_frequency=100, dh_l=[0.10555,0.176,0.3,0.32,0.2251],controller = False,
                max_joints_limit=np.array([3.14,1.56,3.141,2.446,3.141,1.306,6.28,3.14,1.56,3.141,2.446,3.141,1.306,6.28]), min_joints_limit = np.array([-3.141,-1.56,-3.141,-1.365,-3.141,-1.306,-6.28,-3.141,-1.56,-3.141,-1.365,-3.141,-1.306,-6.28])):
        self.traj_status = True
        self.controller = controller
        self.dh_l = dh_l
        l1,l2,l3,l4,l5 = self.dh_l
        self.sampling_frequency = sampling_frequency
        #------- trajectory execution flags -------
        self.grip_reach_f = False
        self.put_reach_f = False
        #-------- null space constraints----------
        self.max_joints_limit = max_joints_limit
        self.min_joints_limit = min_joints_limit
        self.mean_joints_limit = (self.max_joints_limit + self.min_joints_limit)/2
        self.max_min_dif_sq = (self.max_joints_limit-self.min_joints_limit)**2
        self.null_space = True
        #------- traj generator --------
        """self.T_prev = np.array([
            [0,-1,0,0],
            [-0.0131,0,-0.9999,-1.1196],
            [0.9999, 0,-0.0131, -0.007],
            [0,0,0,1]
        ])"""   #None
        self.T_prev = None
        self.prev_position = None
        self.prev_euler = None
        #-------- click ----------
        self.joint_states = None #[3.14, -1.5699755717780695, 1.57,-1.569931101434043, -1.57, 1.57]
        self.posedot = None
        self.pose = None
        self.pose_a = None
        self.joint_states_prev = None #[3.14,-1.5699755717780695, 1.57,-1.569931101434043, -1.57, 1.57]
        self.joint_angles_both = None
        self.k_ = np.array([[0.00017,0,0,0,0,0],
                            [0,0.0004,0,0,0,0],
                            [0,0,0.0016,0,0,0],
                            [0,0,0,0.16,0,0],
                            [0,0,0,0,0.16,0],
                            [0,0,0,0,0,0.16]])
        # -------screw parameters---------
        self.omega_r = np.array([
            [0,-1,0],
            [1,0,0],
            [0,-1,0],
            [1,0,0],
            [0,-1,0],
            [1,0,0],
            [0,-1,0]
        ])

        self.joints_r = np.array([
            [0, -l1, 0],
            [0, -l1-l2, 0],
            [0, -l1-l2-l3, 0],
            [0, -l1-l2-l3, 0],
            [0, -l1-l2-l3-l4, 0],
            [0, -l1-l2-l3-l4, 0],
            [0, -l1-l2-l3-l4-l5, 0]
        ])
        self.joints_vel_r = np.cross(self.joints_r, self.omega_r) 
        self.screwlist_r = np.vstack(((np.vstack(([0,-1,0],[1,0,0],[0,-1,0],[1,0,0],[0,-1,0],[1,0,0],[0,-1,0]))).T
                                      ,(np.cross(self.joints_r, self.omega_r)).T))
        self.M_r = np.array([[0, -1, 0, 0], 
                            [0, 0, -1, -l1-l2-l3-l4-l5], 
                            [1, 0, 0, 0], 
                            [0, 0, 0, 1]])
    #---------- Methods ---------------
    
    
    def compute_differentiation(self, prev, curr, dt):
        """
        Compute linear velocity given previous pose, current pose, and time increment.
        Args:
            prev (np.array): Previous position (x, y, z)
            curr (np.array): Current position (x, y, z)
            dt (float): Time increment (should be > 0)
        Returns:
            np.array: Linear velocity (vx, vy, vz)
        """
        if dt <= 0:
            raise ValueError("Time increment must be positive.")
        velocity = (curr - prev) / dt
        return velocity
    
    
    def integrate_joint_positions(self,thetadot, theta_prev, dt):
        theta_new = theta_prev + thetadot * dt
        return theta_new
    #################################
    
    #############################################
    


    def joints_trajectory(self, t, traj_time, theta, dh_l, T_init, T_final, leftarm_f, rightarm_f):
        """ Generate smooth trajectory using the exponential matrix method. """
        if t>traj_time:
            t = traj_time
            if self.traj_status:
                print(f"--------------- left:{leftarm_f}, right:{rightarm_f} arm trajectory execution complete in {traj_time}.-----------------")
                self.traj_status = False
            return self.joint_states_prev

        R_init = T_init[:3, :3]
        R_final = T_final[:3, :3]
        position_init = T_init[:3, 3]
        position_final = T_final[:3, 3]
        s = 10*(t/traj_time)**3-15*(t/traj_time)**4+6*(t/traj_time)**5
        position_instant = position_init + s * (position_final - position_init)
        R_instant = R_init @ core.MatrixExp3(core.MatrixLog3(R_init.T @ R_final) * s)

        T_instant = core.RpToTrans(R_instant, position_instant)
        print(f"T_instant:{T_instant}")
        if self.T_prev is None:
                print(f"T_prev is none")
                self.T_prev = T_instant
                posedot = np.array([np.zeros(6)])
        else:
            T_instant_dot = (T_instant - self.T_prev)/(1/self.sampling_frequency)
            print(f"T_instant_dot:{T_instant_dot},  T_instant:{T_instant}, T prev:{self.T_prev}")
            twist = T_instant_dot@core.TransInv(T_instant)
            print(f"twist: {twist}")
            posedot = self.se3ToVec(twist)
        
        print(f"posedot: {posedot}")

        #### Null space condition
        q_dot_constraints = (self.mean_joints_limit.reshape(14,1)-np.array(theta).reshape(14,1))/self.max_min_dif_sq.reshape(14,1)
        #### ik
        theta = theta[7:14]
        J = self.JacobianSpace(self.screwlist_r, theta) # 6x7
        JJT = J.T @ J    ## 7x7
        JJT_ = JJT + 0.001*np.eye(7)
        if np.linalg.det(JJT_) != 0:
            JJT_inv = np.linalg.inv(JJT_) @ J.T
        else:
            JJT_inv = np.linalg.pinv(JJT_) @ J.T 

        T_actual = self.FKinSpace(self.M_r, self.screwlist_r, theta)  # [position, orientation]
        print(f"J:{J}")
        if T_actual is None:
            logging.warning("Either didn't receive joint states or error in FK calculation->pose_actual:None")
            return

        #joint_states_dot_inst = JJT_inv@(np.array(posedot).reshape(6,1)+self.k_@(np.array(self.se3ToVec(self.MatrixLog6(self.TransInv(T_actual)@T_instant))).reshape(6,1))) #+ (np.eye(7)-JJT_inv@J)@ q_dot_constraints #JJT_inv @ (np.array(posedot).reshape(6,1)+ self.k_ @ (np.array(pose).reshape(6,1)-np.array(pose_a).reshape(6,1))) + (np.eye(7)-JJT_inv@J)@ q_dot_constraints

        #joint_states_dot_inst = JJT_inv @ (np.array(posedot).reshape(6,1)) + (np.eye(7)-JJT_inv@J)@ q_dot_constraints
        joint_states_dot_inst = JJT_inv @ (np.array(posedot).reshape(6,1))
        #joint_states_dot_inst = JJT_inv @ (np.array(posedot).reshape(6,1)) + (np.eye(7)-JJT_inv@J)@ q_dot_constraints
        #print(f"core.se3ToVec(core.MatrixLog6(core.TransInv(T_actual)@T_instant)):{self.k_@(core.se3ToVec(core.MatrixLog6(core.TransInv(T_actual)@T_instant)))}")
        print(f"joint_states_dot_inst:{joint_states_dot_inst}")

        if self.joint_states_prev is None:
            print(f"Previous joints state is {self.joint_states_prev}, Please start hardware or simulation to get current joint states.")
            self.joint_states_prev = theta
        joint_states_desired = self.integrate_joint_positions(np.array(joint_states_dot_inst).flatten(), self.joint_states_prev, 1/self.sampling_frequency)
        self.joint_states_prev = joint_states_desired
        print(f"desired js:{joint_states_desired}")
        #print(f"joint_states_dot_inst:{joint_states_dot_inst},   joint_states_desired:{joint_states_desired},    self.joint_states_prev:{self.joint_states_prev}")
        
    
        return np.concatenate((np.array([0.0 for _ in range(7)]), joint_states_desired))
        
    def get_joints(self, t, traj_time, theta, dh_l, T_init, T_final, leftarm_f, rightarm_f):
        return self.joints_trajectory(t, traj_time, theta, dh_l, T_init, T_final, leftarm_f, rightarm_f)
    
if __name__== "__main__":
    obj = TrajectoryGenerator()
    """_, T_init = obj.FK([-0.085, 1.396, -1.317, -1.365, 0.583, 0.221, -0.365], obj.dh_l)
    T_final = np.array([[0, -1, 0, 0], 
                                 [0, 0, -1, -.10555-0.176-0.3-0.32-0.2251], #0.10555,0.176,0.3,0.32,0.2251
                                 [1, 0, 0, 0], 
                                 [0, 0, 0, 1]])"""
    l1,l2,l3,l4,l5=0.10555,0.176,0.3,0.32,0.2251
    T_init_r = np.array([[0, -1, 0, 0], 
                                 [0, 0, -1, -l1-l2-l3-l4-l5], 
                                 [1, 0, 0, 0], 
                                 [0, 0, 0, 1]])
    T_final_r = np.array([[0, -1, 0, 0], 
                                [-1, 0, 0, -l1-l2], 
                                [0, 0, -1, -l3-l4-l5], 
                                [0, 0, 0, 1]])
    #print(obj.JacobianSpace(obj.screwlist_r, [np.pi, np.pi/2, np.pi/3, np.pi/4, np.pi/5, np.pi/6, np.pi/7]))
    print(f"main output: {obj.get_joints(1, 10, [0,0,0,0,0,0,0,np.pi, np.pi/2, np.pi/3, np.pi/4, np.pi/5, np.pi/6, np.pi/7], obj.dh_l, T_init_r, T_final_r,leftarm_f=False, rightarm_f=True)}")
   
