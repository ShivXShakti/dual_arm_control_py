import numpy as np
from scipy.linalg import logm, expm
import time
import sys
from scipy.spatial.transform import Rotation as R
#from python_pkg.jacobian import compute_jacobian
import logging
logging.basicConfig(level=logging.WARNING)
from functools import reduce
import operator



class TrajectoryGenerator():
    def __init__(self, sampling_frequency=100, dh_l=[0.10555,0.176,0.3,0.32,0.2251+0.106], ref_frame = "body", controller_switch='3', admittance = True,
                max_joints_limit=np.array([3.14,1.56,3.141,2.446,3.141,1.306,6.28,3.14,1.56,3.141,2.446,3.141,1.306,6.28]), 
                min_joints_limit = np.array([-3.141,-1.56,-3.141,-1.365,-3.141,-1.306,-6.28,-3.141,-1.56,-3.141,-1.365,-3.141,-1.306,-6.28])):
        #------------------------------------------------------------
        #--------------------- DO NOT MODIFY ------------------------
        self.dh_l = dh_l
        l1,l2,l3,l4,l5 = self.dh_l
        self.ref_frame = ref_frame
        #-------- null space constraints----------
        self.max_joints_limit = max_joints_limit
        self.min_joints_limit = min_joints_limit
        self.mean_joints_limit = (self.max_joints_limit + self.min_joints_limit)/2
        self.max_min_dif_sq = (self.max_joints_limit-self.min_joints_limit)**2
        self.lavda_max = 0.01 
        self.alpha = 3
        self.k=3
        self.omega_=0.025
        self.omega_l_prev = 0.0
        self.omega_r_prev = 0.0
        #------- trajectory execution flags -------
        self.completion_f = False
        #-------- click ----------
        self.joint_states_prev = None
        self.X_pcmdr = None
        self.X_pcmdl = None
        self.x_cmdl = None
        self.x_cmdr = None
        self.T_prev_l = None
        self.T_prev_r = None
        self.controller_switch = controller_switch
        self.admittance = admittance
        # -------screw parameters---------
        self.constructor_init(l1,l2,l3,l4,l5,ref_frame=self.ref_frame)
        #-----------------------------------------------------------------------
        #-----------------------------------------------------------------------
        # ------modify accordingly-------
        self.k_ = 2.5*np.array([[1.777,0,0,0,0,0],
                            [0,1.777,0,0,0,0],
                            [0,0,1.777,0,0,0],
                            [0,0,0,1.777,0,0],
                            [0,0,0,0,1.777,0],
                            [0,0,0,0,0,1.777]])
        
        """self.k_ = 2*np.array([[3,0,0,0,0,0],
                            [0,3,0,0,0,0],
                            [0,0,3,0,0,0],
                            [0,0,0,6,0,0],
                            [0,0,0,0,6,0],
                            [0,0,0,0,0,6]])"""
       
        self.kc = np.array([[0.002,0,0,0,0,0],
                            [0,0.004,0,0,0,0],
                            [0,0,0.0178,0,0,0],
                            [0,0,0,0.1777,0,0],
                            [0,0,0,0,0.1777,0],
                            [0,0,0,0,0,0.1777]])
        self.sampling_frequency = sampling_frequency
    
    #---------- Methods ---------------
    
    def constructor_init(self, l1,l2,l3,l4,l5, ref_frame="body",):
        if ref_frame == "body":
            #     right arm
            self.omega_r = np.array([
                [0,0,1],
                [0,-1,0],
                [0,0,1],
                [0,-1,0],
                [0,0,1],
                [0,-1,0],
                [0,0,1]
            ])
            self.joints_r = np.array([
                [0, 0, -l2-l3-l4-l5],
                [0, 0, -l3-l4-l5],
                [0, 0, -l4-l5],
                [0, 0, -l4-l5],
                [0, 0, -l5],
                [0, 0, -l5],
                [0, 0, 0],
            ])

            
            self.joints_vel_r = np.cross(self.joints_r, self.omega_r) 
            self.screwlist_r = np.vstack((self.omega_r.T,(np.cross(self.joints_r, self.omega_r)).T))
            self.M_er = np.array([[0, -1, 0, 0], 
                                [0, 0, -1, -l1-l2-l3-l4-l5], 
                                [1, 0, 0, 0], 
                                [0, 0, 0, 1]])
            #     left arm
            self.omega_l = np.array([
                [0,0,1],
                [0,1,0],
                [0,0,1],
                [0,1,0],
                [0,0,1],
                [0,1,0],
                [0,0,1]
            ])
            self.joints_l = np.array([
                [0, 0, l2+l3+l4+l5],
                [0, 0, l3+l4+l5],
                [0, 0, l4+l5],
                [0, 0, l4+l5],
                [0, 0, l5],
                [0, 0, l5],
                [0, 0, 0],
            ])

            self.joints_vel_l = np.cross(self.joints_l, self.omega_l) 
            self.screwlist_l = np.vstack((self.omega_l.T,(np.cross(self.joints_l, self.omega_l)).T))
            self.M_el = np.array([[0, -1, 0, 0], 
                                [0, 0, -1, l1+l2+l3+l4+l5], 
                                [1, 0, 0, 0], 
                                [0, 0, 0, 1]])
        elif ref_frame == "nullbody":
            #     right arm
            self.omega_r = np.array([
                [0,1,0],
                [0,0,1],
                [0,1,0],
                [0,0,1],
                
            ])
            self.joints_r = np.array([
                [0, -l2-l3, 0],
                [0, -l3, 0],
                [0, 0, 0],
                [0, 0, 0],
            ])
            self.joints_vel_r = np.cross(self.joints_r, self.omega_r) 
            self.screwlist_r = np.vstack((self.omega_r.T,(np.cross(self.joints_r, self.omega_r)).T))
            self.M_er = np.array([[0, 0, 1, 0], 
                                [0, -1, 0, -l1-l2-l3], 
                                [1, 0, 0, 0], 
                                [0, 0, 0, 1]])
            #     left arm
            self.omega_l = np.array([
                [0,-1,0],
                [0,0,1],
                [0,-1,0],
                [0,0,1],
            ])
            self.joints_l = np.array([
                [0, -l2-l3, 0],
                [0, -l3, 0],
                [0, 0, 0],
                [0, 0, 0],
            ])
            self.joints_vel_l = np.cross(self.joints_l, self.omega_l) 
            self.screwlist_l = np.vstack((self.omega_l.T,(np.cross(self.joints_l, self.omega_l)).T))
            self.M_el = np.array([[0, 0, -1, 0], 
                                [0, 1, 0, l1+l2+l3], 
                                [1, 0, 0, 0], 
                                [0, 0, 0, 1]])
        else:
            #     right arm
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
            self.screwlist_r = np.vstack((self.omega_r.T,(np.cross(self.joints_r, self.omega_r)).T))
            self.M_er = np.array([[0, -1, 0, 0], 
                                [0, 0, -1, -l1-l2-l3-l4-l5], 
                                [1, 0, 0, 0], 
                                [0, 0, 0, 1]])
            
            
            self.M01_r = np.array([[0, 1, 0, 0.0048],
                            [0, 0, -1, -0.1104],
                            [-1, 0, 0, 0],
                            [0, 0, 0, 1]])

            self.M12_r = np.array([[1, 0, 0, -0.0001],
                            [0, 0, 1, -0.0052],
                            [0, -1, 0, 0.2685],
                            [0, 0, 0, 1]])

            self.M23_r = np.array([[1, 0, 0, 0.0004],
                            [0, 0, -1, -0.1763],
                            [0, 1, 0, -0.0013],
                            [0, 0, 0, 1]])

            self.M34_r = np.array([[1, 0, 0, -0.0019],
                            [0, 0, 1, 0.0006],
                            [0, -1, 0, 0.1720],
                            [0, 0, 0, 1]])

            self.M45_r = np.array([[1, 0, 0, 0.0023],
                            [0, 0, -1, -0.1573],
                            [0, 1, 0, 0.0007],
                            [0, 0, 0, 1]])

            self.M56_r = np.array([[0, -1, 0, -0.0006],
                            [0, 0, 1, 0.0017],
                            [-1, 0, 0, 0.1272],
                            [0, 0, 0, 1]])

            self.M67_r = np.array([[0, 0, -1, -0.1150],
                            [0, -1, 0, 0.0001],
                            [-1, 0, 0, -0.0012],
                            [0, 0, 0, 1]])

            self.M78_r = np.array([[-1, 0, 0, -0.0005],
                            [0, -1, 0, 0],
                            [0, 0, 1, 0.0538],
                            [0, 0, 0, 1]])
            
            self.G1_r = np.diag([0.021179449, 0.018149857, 0.010600743, 4.61, 4.61, 4.61])
            self.G2_r = np.diag([0.009550997, 0.004248296, 0.009981766, 2.77, 2.77, 2.77])
            self.G3_r = np.diag([0.015766135, 0.014539597, 0.006351294, 3.48, 3.48, 3.48])
            self.G4_r = np.diag([0.014614661, 0.004016223, 0.013890893, 2.62, 2.62, 2.62])
            self.G5_r = np.diag([0.003987471, 0.003569875, 0.002516753, 2.004, 2.004, 2.004])
            self.G6_r = np.diag([0.008687129, 0.002655054, 0.008247074, 2.15, 2.15, 2.15])
            self.G7_r = np.diag([0.00027743306, 0.0002738245, 0.00030314302, 1.64, 1.64, 1.64])


            #     left arm
            self.omega_l = np.array([
                [0,-1,0],
                [-1,0,0],
                [0,-1,0],
                [-1,0,0],
                [0,-1,0],
                [-1,0,0],
                [0,-1,0]
            ])
            self.joints_l = np.array([
                [0, l1, 0],
                [0, l1+l2, 0],
                [0, l1+l2+l3, 0],
                [0, l1+l2+l3, 0],
                [0, l1+l2+l3+l4, 0],
                [0, l1+l2+l3+l4, 0],
                [0, l1+l2+l3+l4+l5, 0]
            ])
            self.joints_vel_l = np.cross(self.joints_l, self.omega_l) 
            self.screwlist_l = np.vstack((self.omega_l.T,(np.cross(self.joints_l, self.omega_l)).T))
            self.M_el = np.array([[0, -1, 0, 0], 
                                [0, 0, -1, l1+l2+l3+l4+l5], 
                                [1, 0, 0, 0], 
                                [0, 0, 0, 1]])
            self.M01_l = np.array([[0, -1, 0, -0.0048],
                            [0,  0, 1,  0.1103],
                            [-1, 0, 0,  0],
                            [0,  0, 0,  1]])

            self.M12_l = np.array([[1, 0, 0, -0.0001],
                            [0, 0, 1, -0.0052],
                            [0, -1, 0, 0.2685],
                            [0, 0, 0, 1]])

            self.M23_l = np.array([[1, 0, 0, 0.0004],
                            [0, 0, -1, -0.1763],
                            [0, 1, 0, -0.0013],
                            [0, 0, 0, 1]])

            self.M34_l = np.array([[1, 0, 0, -0.0019],
                            [0, 0, 1, 0.0006],
                            [0, -1, 0, 0.1720],
                            [0, 0, 0, 1]])

            self.M45_l = np.array([[-1, 0, 0, 0.0010],
                            [0, 0, -1, -0.1573],
                            [0, -1, 0, 0.0016],
                            [0, 0, 0, 1]])

            self.M56_l = np.array([[0, -1, 0, -0.0006],
                            [0, 0, 1, 0.0017],
                            [-1, 0, 0, 0.1272],
                            [0, 0, 0, 1]])

            self.M67_l = np.array([[0, 0, -1, -0.1150],
                            [0, -1, 0, 0.0001],
                            [-1, 0, 0, -0.0012],
                            [0, 0, 0, 1]])

            self.M78_l = np.array([[-1, 0, 0, -0.0005],
                            [0, -1, 0, 0],
                            [0, 0, 1, 0.0538],
                            [0, 0, 0, 1]])
            

            self.G1_l = np.diag([0.021179449, 0.018149857, 0.010600743, 4.61, 4.61, 4.61])
            self.G2_l = np.diag([0.009550997, 0.004248296, 0.009981766, 2.77, 2.77, 2.77])
            self.G3_l = np.diag([0.015766135, 0.014539597, 0.006351294, 3.48, 3.48, 3.48])
            self.G4_l = np.diag([0.014614661, 0.004016223, 0.013890893, 2.62, 2.62, 2.62])
            self.G5_l = np.diag([0.003987471, 0.003569875, 0.002516753, 2.004, 2.004, 2.004])
            self.G6_l = np.diag([0.008687129, 0.002655054, 0.008247074, 2.15, 2.15, 2.15])
            self.G7_l = np.diag([0.00027743306, 0.0002738245, 0.00030314302, 1.37, 1.37, 1.37])
            
    
    def ad(self, V):
        """Calculate the 6x6 matrix [adV] of the given 6-vector

        :param V: A 6-vector spatial velocity
        :return: The corresponding 6x6 matrix [adV]

        Used to calculate the Lie bracket [V1, V2] = [adV1]V2

        Example Input:
            V = np.array([1, 2, 3, 4, 5, 6])
        Output:
            np.array([[ 0, -3,  2,  0,  0,  0],
                    [ 3,  0, -1,  0,  0,  0],
                    [-2,  1,  0,  0,  0,  0],
                    [ 0, -6,  5,  0, -3,  2],
                    [ 6,  0, -4,  3,  0, -1],
                    [-5,  4,  0, -2,  1,  0]])
        """
        omgmat = self.VecToso3([V[0], V[1], V[2]])
        return np.r_[np.c_[omgmat, np.zeros((3, 3))],
                    np.c_[self.VecToso3([V[3], V[4], V[5]]), omgmat]]

    def InverseDynamics(self, thetalist, dthetalist, ddthetalist, g, Ftip, Mlist, \
                    Glist, Slist):
        """Computes inverse dynamics in the space frame for an open chain robot

        :param thetalist: n-vector of joint variables
        :param dthetalist: n-vector of joint rates
        :param ddthetalist: n-vector of joint accelerations
        :param g: Gravity vector g
        :param Ftip: Spatial force applied by the end-effector expressed in frame
                    {n+1}
        :param Mlist: List of link frames {i} relative to {i-1} at the home
                    position
        :param Glist: Spatial inertia matrices Gi of the links
        :param Slist: Screw axes Si of the joints in a space frame, in the format
                    of a matrix with axes as the columns
        :return: The n-vector of required joint forces/torques
        This function uses forward-backward Newton-Euler iterations to solve the
        equation:
        taulist = Mlist(thetalist)ddthetalist + c(thetalist,dthetalist) \
                + g(thetalist) + Jtr(thetalist)Ftip

        Example Input (3 Link Robot):
            thetalist = np.array([0.1, 0.1, 0.1])
            dthetalist = np.array([0.1, 0.2, 0.3])
            ddthetalist = np.array([2, 1.5, 1])
            g = np.array([0, 0, -9.8])
            Ftip = np.array([1, 1, 1, 1, 1, 1])
            M01 = np.array([[1, 0, 0,        0],
                            [0, 1, 0,        0],
                            [0, 0, 1, 0.089159],
                            [0, 0, 0,        1]])
            M12 = np.array([[ 0, 0, 1,    0.28],
                            [ 0, 1, 0, 0.13585],
                            [-1, 0, 0,       0],
                            [ 0, 0, 0,       1]])
            M23 = np.array([[1, 0, 0,       0],
                            [0, 1, 0, -0.1197],
                            [0, 0, 1,   0.395],
                            [0, 0, 0,       1]])
            M34 = np.array([[1, 0, 0,       0],
                            [0, 1, 0,       0],
                            [0, 0, 1, 0.14225],
                            [0, 0, 0,       1]])
            G1 = np.diag([0.010267, 0.010267, 0.00666, 3.7, 3.7, 3.7])
            G2 = np.diag([0.22689, 0.22689, 0.0151074, 8.393, 8.393, 8.393])
            G3 = np.diag([0.0494433, 0.0494433, 0.004095, 2.275, 2.275, 2.275])
            Glist = np.array([G1, G2, G3])
            Mlist = np.array([M01, M12, M23, M34])
            Slist = np.array([[1, 0, 1,      0, 1,     0],
                            [0, 1, 0, -0.089, 0,     0],
                            [0, 1, 0, -0.089, 0, 0.425]]).T
        Output:
            np.array([74.69616155, -33.06766016, -3.23057314])
        """
        n = len(thetalist)
        Mi = np.eye(4)
        Ai = np.zeros((6, n))
        AdTi = [[None]] * (n + 1)
        Vi = np.zeros((6, n + 1))
        Vdi = np.zeros((6, n + 1))
        Vdi[:, 0] = np.r_[[0, 0, 0], -np.array(g)]
        AdTi[n] = self.Adjoint(self.TransInv(Mlist[n]))
        Fi = np.array(Ftip).copy()
        taulist = np.zeros(n)
        for i in range(n):
            Mi = np.dot(Mi,Mlist[i])
            Ai[:, i] = np.dot(self.Adjoint(self.TransInv(Mi)), np.array(Slist)[:, i])
            AdTi[i] = self.Adjoint(np.dot(self.MatrixExp6(self.VecTose3(Ai[:, i] * \
                                                -thetalist[i])), \
                                    self.TransInv(Mlist[i])))
            Vi[:, i + 1] = np.dot(AdTi[i], Vi[:,i]) + Ai[:, i] * dthetalist[i]
            Vdi[:, i + 1] = np.dot(AdTi[i], Vdi[:, i]) \
                        + Ai[:, i] * ddthetalist[i] \
                        + np.dot(self.ad(Vi[:, i + 1]), Ai[:, i]) * dthetalist[i]
        for i in range (n - 1, -1, -1):
            Fi = np.dot(np.array(AdTi[i + 1]).T, Fi) \
                + np.dot(np.array(Glist[i]), Vdi[:, i + 1]) \
                - np.dot(np.array(self.ad(Vi[:, i + 1])).T, \
                        np.dot(np.array(Glist[i]), Vi[:, i + 1]))
            taulist[i] = np.dot(np.array(Fi).T, Ai[:, i])
        return taulist
    
    def GravityForces(self, thetalist, g, Mlist, Glist, Slist):
        """Computes the joint forces/torques an open chain robot requires to
        overcome gravity at its configuration

        :param thetalist: A list of joint variables
        :param g: 3-vector for gravitational acceleration
        :param Mlist: List of link frames i relative to i-1 at the home position
        :param Glist: Spatial inertia matrices Gi of the links
        :param Slist: Screw axes Si of the joints in a space frame, in the format
                    of a matrix with axes as the columns
        :return grav: The joint forces/torques required to overcome gravity at
                    thetalist
        This function calls InverseDynamics with Ftip = 0, dthetalist = 0, and
        ddthetalist = 0.

        Example Inputs (3 Link Robot):
            thetalist = np.array([0.1, 0.1, 0.1])
            g = np.array([0, 0, -9.8])
            M01 = np.array([[1, 0, 0,        0],
                            [0, 1, 0,        0],
                            [0, 0, 1, 0.089159],
                            [0, 0, 0,        1]])
            M12 = np.array([[ 0, 0, 1,    0.28],
                            [ 0, 1, 0, 0.13585],
                            [-1, 0, 0,       0],
                            [ 0, 0, 0,       1]])
            M23 = np.array([[1, 0, 0,       0],
                            [0, 1, 0, -0.1197],
                            [0, 0, 1,   0.395],
                            [0, 0, 0,       1]])
            M34 = np.array([[1, 0, 0,       0],
                            [0, 1, 0,       0],
                            [0, 0, 1, 0.14225],
                            [0, 0, 0,       1]])
            G1 = np.diag([0.010267, 0.010267, 0.00666, 3.7, 3.7, 3.7])
            G2 = np.diag([0.22689, 0.22689, 0.0151074, 8.393, 8.393, 8.393])
            G3 = np.diag([0.0494433, 0.0494433, 0.004095, 2.275, 2.275, 2.275])
            Glist = np.array([G1, G2, G3])
            Mlist = np.array([M01, M12, M23, M34])
            Slist = np.array([[1, 0, 1,      0, 1,     0],
                            [0, 1, 0, -0.089, 0,     0],
                            [0, 1, 0, -0.089, 0, 0.425]]).T
        Output:
            np.array([28.40331262, -37.64094817, -5.4415892])
        """
        n = len(thetalist)
        return self.InverseDynamics(thetalist, [0] * n, [0] * n, g, \
                            [0, 0, 0, 0, 0, 0], Mlist, Glist, Slist)
    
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
    
    def NearZero(self,z):
        """Determines whether a scalar is small enough to be treated as zero
        :param z: A scalar input to check
        :return: True if z is close to zero, false otherwise
        Example Input:
            z = -1e-7
        Output:
            True
        """
        return abs(z) < 1e-6
    
    def t_matrix(self, a, alpha, d, theta):
        """
        Function to calculate the Homogeneous Transformation Matrix using DH parameters.
        Input: a, alpha, d, theta (DH parameters)
        Output: 4x4 Homogeneous Transformation Matrix
        """
        ct = np.cos(theta)
        st = np.sin(theta)
        ca = np.cos(alpha)
        sa = np.sin(alpha)
    
        T = np.array([[ct, -st,  0, a],
                  [st*ca,  ct*ca, -sa, -d*sa],
                  [st*sa,      ct*sa,     ca,    d*ca],
                  [0,       0,      0,    1]])
        return T

    def Normalize(self,V):
        """Normalizes a vector
        :param V: A vector
        :return: A unit vector pointing in the same direction as z
        Example Input:
            V = np.array([1, 2, 3])
        Output:
            np.array([0.26726124, 0.53452248, 0.80178373])
        """
        return V / np.linalg.norm(V)

    def RotInv(self,R):
        """Inverts a rotation matrix

        :param R: A rotation matrix
        :return: The inverse of R

        Example Input:
            R = np.array([[0, 0, 1],
                        [1, 0, 0],
                        [0, 1, 0]])
        Output:
            np.array([[0, 1, 0],
                    [0, 0, 1],
                    [1, 0, 0]])
        """
        return np.array(R).T

    def VecToso3(self,omg):
        """Converts a 3-vector to an so(3) representation

        :param omg: A 3-vector
        :return: The skew symmetric representation of omg

        Example Input:
            omg = np.array([1, 2, 3])
        Output:
            np.array([[ 0, -3,  2],
                    [ 3,  0, -1],
                    [-2,  1,  0]])
        """
        return np.array([[0,      -omg[2],  omg[1]],
                        [omg[2],       0, -omg[0]],
                        [-omg[1], omg[0],       0]])

    def so3ToVec(self,so3mat):
        """Converts an so(3) representation to a 3-vector

        :param so3mat: A 3x3 skew-symmetric matrix
        :return: The 3-vector corresponding to so3mat

        Example Input:
            so3mat = np.array([[ 0, -3,  2],
                            [ 3,  0, -1],
                            [-2,  1,  0]])
        Output:
            np.array([1, 2, 3])
        """
        return np.array([so3mat[2][1], so3mat[0][2], so3mat[1][0]])

    def AxisAng3(self,expc3):
        """Converts a 3-vector of exponential coordinates for rotation into
        axis-angle form

        :param expc3: A 3-vector of exponential coordinates for rotation
        :return omghat: A unit rotation axis
        :return theta: The corresponding rotation angle

        Example Input:
            expc3 = np.array([1, 2, 3])
        Output:
            (np.array([0.26726124, 0.53452248, 0.80178373]), 3.7416573867739413)
        """
        return (self.Normalize(expc3), np.linalg.norm(expc3))
    
    def MatrixExp3(self, so3mat):
        """Computes the matrix exponential of a matrix in so(3)

        :param so3mat: A 3x3 skew-symmetric matrix
        :return: The matrix exponential of so3mat

        Example Input:
            so3mat = np.array([[ 0, -3,  2],
                            [ 3,  0, -1],
                            [-2,  1,  0]])
        Output:
            np.array([[-0.69492056,  0.71352099,  0.08929286],
                    [-0.19200697, -0.30378504,  0.93319235],
                    [ 0.69297817,  0.6313497 ,  0.34810748]])
        """
        omgtheta = self.so3ToVec(so3mat)
        if self.NearZero(np.linalg.norm(omgtheta)):
            return np.eye(3)
        else:
            theta = self.AxisAng3(omgtheta)[1]
            omgmat = so3mat / theta
            return np.eye(3) + np.sin(theta) * omgmat \
                + (1 - np.cos(theta)) * np.dot(omgmat, omgmat)

    def MatrixLog3(self, R):
        """Computes the matrix logarithm of a rotation matrix

        :param R: A 3x3 rotation matrix
        :return: The matrix logarithm of R

        Example Input:
            R = np.array([[0, 0, 1],
                        [1, 0, 0],
                        [0, 1, 0]])
        Output:
            np.array([[          0, -1.20919958,  1.20919958],
                    [ 1.20919958,           0, -1.20919958],
                    [-1.20919958,  1.20919958,           0]])
        """
        acosinput = (np.trace(R) - 1) / 2.0
        if acosinput >= 1:
            return np.zeros((3, 3))
        elif acosinput <= -1:
            if not self.NearZero(1 + R[2][2]):
                omg = (1.0 / np.sqrt(2 * (1 + R[2][2]))) \
                    * np.array([R[0][2], R[1][2], 1 + R[2][2]])
            elif not self.NearZero(1 + R[1][1]):
                omg = (1.0 / np.sqrt(2 * (1 + R[1][1]))) \
                    * np.array([R[0][1], 1 + R[1][1], R[2][1]])
            else:
                omg = (1.0 / np.sqrt(2 * (1 + R[0][0]))) \
                    * np.array([1 + R[0][0], R[1][0], R[2][0]])
            return self.VecToso3(np.pi * omg)
        else:
            theta = np.arccos(acosinput)
            return theta / 2.0 / np.sin(theta) * (R - np.array(R).T)
        
    def RpToTrans(self, R, p):
        """Converts a rotation matrix and a position vector into homogeneous
        transformation matrix

        :param R: A 3x3 rotation matrix
        :param p: A 3-vector
        :return: A homogeneous transformation matrix corresponding to the inputs

        Example Input:
            R = np.array([[1, 0,  0],
                        [0, 0, -1],
                        [0, 1,  0]])
            p = np.array([1, 2, 5])
        Output:
            np.array([[1, 0,  0, 1],
                    [0, 0, -1, 2],
                    [0, 1,  0, 5],
                    [0, 0,  0, 1]])
        """
        return np.r_[np.c_[R, p], [[0, 0, 0, 1]]]
    
    def TransToRp(self, T):
        """Converts a homogeneous transformation matrix into a rotation matrix
        and position vector

        :param T: A homogeneous transformation matrix
        :return R: The corresponding rotation matrix,
        :return p: The corresponding position vector.

        Example Input:
            T = np.array([[1, 0,  0, 0],
                        [0, 0, -1, 0],
                        [0, 1,  0, 3],
                        [0, 0,  0, 1]])
        Output:
            (np.array([[1, 0,  0],
                    [0, 0, -1],
                    [0, 1,  0]]),
            np.array([0, 0, 3]))
        """
        T = np.array(T)
        return T[0: 3, 0: 3], T[0: 3, 3]
    
    def TransInv(self,T):
        """Inverts a homogeneous transformation matrix

        :param T: A homogeneous transformation matrix
        :return: The inverse of T
        Uses the structure of transformation matrices to avoid taking a matrix
        inverse, for efficiency.

        Example input:
            T = np.array([[1, 0,  0, 0],
                        [0, 0, -1, 0],
                        [0, 1,  0, 3],
                        [0, 0,  0, 1]])
        Output:
            np.array([[1,  0, 0,  0],
                    [0,  0, 1, -3],
                    [0, -1, 0,  0],
                    [0,  0, 0,  1]])
        """
        R, p = self.TransToRp(T)
        Rt = np.array(R).T
        return np.r_[np.c_[Rt, -np.dot(Rt, p)], [[0, 0, 0, 1]]]
    
    def VecTose3(self,V):
        """Converts a spatial velocity vector into a 4x4 matrix in se3

        :param V: A 6-vector representing a spatial velocity
        :return: The 4x4 se3 representation of V

        Example Input:
            V = np.array([1, 2, 3, 4, 5, 6])
        Output:
            np.array([[ 0, -3,  2, 4],
                    [ 3,  0, -1, 5],
                    [-2,  1,  0, 6],
                    [ 0,  0,  0, 0]])
        """
        return np.r_[np.c_[self.VecToso3([V[0], V[1], V[2]]), [V[3], V[4], V[5]]],
                    np.zeros((1, 4))]
    
    def se3ToVec(self, se3mat):
        """ Converts an se3 matrix into a spatial velocity vector

        :param se3mat: A 4x4 matrix in se3
        :return: The spatial velocity 6-vector corresponding to se3mat

        Example Input:
            se3mat = np.array([[ 0, -3,  2, 4],
                            [ 3,  0, -1, 5],
                            [-2,  1,  0, 6],
                            [ 0,  0,  0, 0]])
        Output:
            np.array([1, 2, 3, 4, 5, 6])
        """
        return np.r_[[se3mat[2][1], se3mat[0][2], se3mat[1][0]],
                    [se3mat[0][3], se3mat[1][3], se3mat[2][3]]]
    
    def MatrixExp6(self, se3mat):
        """Computes the matrix exponential of an se3 representation of
        exponential coordinates

        :param se3mat: A matrix in se3
        :return: The matrix exponential of se3mat

        Example Input:
            se3mat = np.array([[0,          0,           0,          0],
                            [0,          0, -1.57079632, 2.35619449],
                            [0, 1.57079632,           0, 2.35619449],
                            [0,          0,           0,          0]])
        Output:
            np.array([[1.0, 0.0,  0.0, 0.0],
                    [0.0, 0.0, -1.0, 0.0],
                    [0.0, 1.0,  0.0, 3.0],
                    [  0,   0,    0,   1]])
        """
        se3mat = np.array(se3mat)
        omgtheta = self.so3ToVec(se3mat[0: 3, 0: 3])
        if self.NearZero(np.linalg.norm(omgtheta)):
            return np.r_[np.c_[np.eye(3), se3mat[0: 3, 3]], [[0, 0, 0, 1]]]
        else:
            theta = self.AxisAng3(omgtheta)[1]
            omgmat = se3mat[0: 3, 0: 3] / theta
            return np.r_[np.c_[self.MatrixExp3(se3mat[0: 3, 0: 3]),
                            np.dot(np.eye(3) * theta \
                                    + (1 - np.cos(theta)) * omgmat \
                                    + (theta - np.sin(theta)) \
                                        * np.dot(omgmat,omgmat),
                                    se3mat[0: 3, 3]) / theta],
                        [[0, 0, 0, 1]]]

    def Adjoint(self,T):
        """Computes the adjoint representation of a homogeneous transformation
        matrix

        :param T: A homogeneous transformation matrix
        :return: The 6x6 adjoint representation [AdT] of T

        Example Input:
            T = np.array([[1, 0,  0, 0],
                        [0, 0, -1, 0],
                        [0, 1,  0, 3],
                        [0, 0,  0, 1]])
        Output:
            np.array([[1, 0,  0, 0, 0,  0],
                    [0, 0, -1, 0, 0,  0],
                    [0, 1,  0, 0, 0,  0],
                    [0, 0,  3, 1, 0,  0],
                    [3, 0,  0, 0, 0, -1],
                    [0, 0,  0, 0, 1,  0]])
        """
        R, p = self.TransToRp(T)
        return np.r_[np.c_[R, np.zeros((3, 3))],
                    np.c_[np.dot(self.VecToso3(p), R), R]]
    
    def MatrixLog6(self,T):
        """Computes the matrix logarithm of a homogeneous transformation matrix

        :param R: A matrix in SE3
        :return: The matrix logarithm of R

        Example Input:
            T = np.array([[1, 0,  0, 0],
                        [0, 0, -1, 0],
                        [0, 1,  0, 3],
                        [0, 0,  0, 1]])
        Output:
            np.array([[0,          0,           0,           0]
                    [0,          0, -1.57079633,  2.35619449]
                    [0, 1.57079633,           0,  2.35619449]
                    [0,          0,           0,           0]])
        """
        R, p = self.TransToRp(T)
        omgmat = self.MatrixLog3(R)
        if np.array_equal(omgmat, np.zeros((3, 3))):
            return np.r_[np.c_[np.zeros((3, 3)),
                            [T[0][3], T[1][3], T[2][3]]],
                        [[0, 0, 0, 0]]]
        else:
            theta = np.arccos((np.trace(R) - 1) / 2.0)
            return np.r_[np.c_[omgmat,
                            np.dot(np.eye(3) - omgmat / 2.0 \
                            + (1.0 / theta - 1.0 / np.tan(theta / 2.0) / 2) \
                                * np.dot(omgmat,omgmat) / theta,[T[0][3],
                                                                T[1][3],
                                                                T[2][3]])],
                        [[0, 0, 0, 0]]]

    def JacobianBody(self, Blist, thetalist):
        """Computes the body Jacobian for an open chain robot

        :param Blist: The joint screw axes in the end-effector frame when the
                    manipulator is at the home position, in the format of a
                    matrix with axes as the columns
        :param thetalist: A list of joint coordinates
        :return: The body Jacobian corresponding to the inputs (6xn real
                numbers)

        Example Input:
            Blist = np.array([[0, 0, 1,   0, 0.2, 0.2],
                            [1, 0, 0,   2,   0,   3],
                            [0, 1, 0,   0,   2,   1],
                            [1, 0, 0, 0.2, 0.3, 0.4]]).T
            thetalist = np.array([0.2, 1.1, 0.1, 1.2])
        Output:
            np.array([[-0.04528405, 0.99500417,           0,   1]
                    [ 0.74359313, 0.09304865,  0.36235775,   0]
                    [-0.66709716, 0.03617541, -0.93203909,   0]
                    [ 2.32586047,    1.66809,  0.56410831, 0.2]
                    [-1.44321167, 2.94561275,  1.43306521, 0.3]
                    [-2.06639565, 1.82881722, -1.58868628, 0.4]])
        """
        Jb = np.array(Blist).copy().astype(float)
        T = np.eye(4)
        for i in range(len(thetalist) - 2, -1, -1):
            T = np.dot(T,self.MatrixExp6(self.VecTose3(np.array(Blist)[:, i + 1] \
                                            * -thetalist[i + 1])))
            Jb[:, i] = np.dot(self.Adjoint(T), np.array(Blist)[:, i])
        return Jb

    
    def JacobianSpace(self, Slist, thetalist):
        """Computes the space Jacobian for an open chain robot

        :param Slist: The joint screw axes in the space frame when the
                    manipulator is at the home position, in the format of a
                    matrix with axes as the columns
        :param thetalist: A list of joint coordinates
        :return: The space Jacobian corresponding to the inputs (6xn real
                numbers)

        Example Input:
            Slist = np.array([[0, 0, 1,   0, 0.2, 0.2],
                            [1, 0, 0,   2,   0,   3],
                            [0, 1, 0,   0,   2,   1],
                            [1, 0, 0, 0.2, 0.3, 0.4]]).T
            thetalist = np.array([0.2, 1.1, 0.1, 1.2])
        Output:
            np.array([[  0, 0.98006658, -0.09011564,  0.95749426]
                    [  0, 0.19866933,   0.4445544,  0.28487557]
                    [  1,          0,  0.89120736, -0.04528405]
                    [  0, 1.95218638, -2.21635216, -0.51161537]
                    [0.2, 0.43654132, -2.43712573,  2.77535713]
                    [0.2, 2.96026613,  3.23573065,  2.22512443]])
        """
        Js = np.array(Slist).copy().astype(float)
        T = np.eye(4)
        for i in range(1, len(thetalist)):
            T = np.dot(T, self.MatrixExp6(self.VecTose3(np.array(Slist)[:, i - 1] \
                                    * thetalist[i - 1])))
            Js[:, i] = np.dot(self.Adjoint(T), np.array(Slist)[:, i])
        return Js
    
    def FKinBody(self, M, Blist, thetalist):
        """Computes forward kinematics in the body frame for an open chain robot

        :param M: The home configuration (position and orientation) of the end-
                effector
        :param Blist: The joint screw axes in the end-effector frame when the
                    manipulator is at the home position, in the format of a
                    matrix with axes as the columns
        :param thetalist: A list of joint coordinates
        :return: A homogeneous transformation matrix representing the end-
                effector frame when the joints are at the specified coordinates
                (i.t.o Body Frame)

        Example Input:
            M = np.array([[-1, 0,  0, 0],
                        [ 0, 1,  0, 6],
                        [ 0, 0, -1, 2],
                        [ 0, 0,  0, 1]])
            Blist = np.array([[0, 0, -1, 2, 0,   0],
                            [0, 0,  0, 0, 1,   0],
                            [0, 0,  1, 0, 0, 0.1]]).T
            thetalist = np.array([np.pi / 2.0, 3, np.pi])
        Output:
            np.array([[0, 1,  0,         -5],
                    [1, 0,  0,          4],
                    [0, 0, -1, 1.68584073],
                    [0, 0,  0,          1]])
        """
        T = np.array(M)
        for i in range(len(thetalist)):
            T = np.dot(T, self.MatrixExp6(self.VecTose3(np.array(Blist)[:, i] \
                                            * thetalist[i])))
        return T

    def FKinSpace(self,M, Slist, thetalist):
        """Computes forward kinematics in the space frame for an open chain robot

        :param M: The home configuration (position and orientation) of the end-
                effector
        :param Slist: The joint screw axes in the space frame when the
                    manipulator is at the home position, in the format of a
                    matrix with axes as the columns
        :param thetalist: A list of joint coordinates
        :return: A homogeneous transformation matrix representing the end-
                effector frame when the joints are at the specified coordinates
                (i.t.o Space Frame)

        Example Input:
            M = np.array([[-1, 0,  0, 0],
                        [ 0, 1,  0, 6],
                        [ 0, 0, -1, 2],
                        [ 0, 0,  0, 1]])
            Slist = np.array([[0, 0,  1,  4, 0,    0],
                            [0, 0,  0,  0, 1,    0],
                            [0, 0, -1, -6, 0, -0.1]]).T
            thetalist = np.array([np.pi / 2.0, 3, np.pi])
        Output:
            np.array([[0, 1,  0,         -5],
                    [1, 0,  0,          4],
                    [0, 0, -1, 1.68584073],
                    [0, 0,  0,          1]])
        """
        T = np.array(M)
        for i in range(len(thetalist) - 1, -1, -1):
            T = np.dot(self.MatrixExp6(self.VecTose3(np.array(Slist)[:, i] \
                                        * thetalist[i])), T)
        return T   
    
    def rot2eul(self,rot_matrix, seq='XYZ'):
        """
        Convert rotation matrix to Euler angles.
        Uses scipy's spatial transform for high efficiency.
        """
        rotation = R.from_matrix(rot_matrix)
        eul = rotation.as_euler(seq, degrees=False)
        return eul 
    
    def cart_traj(self, t, traj_time, T_init_l, T_final_l, T_init_r, T_final_r, traj_type):
            s = 10*(t/traj_time)**3-15*(t/traj_time)**4+6*(t/traj_time)**5
            if traj_type == "screw":
                T_instant_l = T_init_l @ self.MatrixExp6(self.MatrixLog6(self.TransInv(T_init_l) @ T_final_l) * s)
                T_instant_r = T_init_r @ self.MatrixExp6(self.MatrixLog6(self.TransInv(T_init_r) @ T_final_r) * s)
            else:
                R_init_l = T_init_l[:3, :3]
                R_final_l = T_final_l[:3, :3]
                position_init_l = T_init_l[:3, 3]
                position_final_l = T_final_l[:3, 3]
                R_instant_l = R_init_l @ self.MatrixExp3(self.MatrixLog3(R_init_l.T @ R_final_l) * s)

                R_init_r = T_init_r[:3, :3]
                R_final_r = T_final_r[:3, :3]
                position_init_r = T_init_r[:3, 3]
                position_final_r = T_final_r[:3, 3]
                R_instant_r = R_init_r @ self.MatrixExp3(self.MatrixLog3(R_init_r.T @ R_final_r) * s)

                if traj_type == "ellipse":
                    a = 0.2 #major
                    b = 0.1 #minor
                    """x = position_init_l[0]
                    y = position_init_l[1] + a*(np.cos(2*np.pi*s)-1)
                    z = position_init_l[2] + b*(np.sin(2*np.pi*s)-1)
                    position_instant_l = np.array([x,y,z])"""

                    x = position_init_r[0]
                    y = position_init_r[1] + a*(np.cos(2*np.pi*s)-1)
                    z = position_init_r[2] + b*(np.sin(2*np.pi*s))
                    position_instant_r = np.array([x,y,z])
                    position_instant_l = position_init_l + s * (position_final_l - position_init_l)
                    
                else:
                    position_instant_l = position_init_l + s * (position_final_l - position_init_l)
                    position_instant_r = position_init_r + s * (position_final_r - position_init_r)
                
                T_instant_l = self.RpToTrans(R_instant_l, position_instant_l)
                T_instant_r = self.RpToTrans(R_instant_r, position_instant_r)
    
            if self.T_prev_l is None:
                self.T_prev_l = T_init_l
            T_instant_dot_l = (T_instant_l - self.T_prev_l)/(1/self.sampling_frequency)
            self.T_prev_l = T_instant_l
        
            if self.T_prev_r is None:
                self.T_prev_r = T_init_r
            T_instant_dot_r = (T_instant_r - self.T_prev_r)/(1/self.sampling_frequency)
            self.T_prev_r = T_instant_r
    
            if self.ref_frame == "body":
                twist_l = self.TransInv(T_instant_l)@T_instant_dot_l
                twist_r = self.TransInv(T_instant_r)@T_instant_dot_r
                
            else:
                twist_l = T_instant_dot_l@self.TransInv(T_instant_l)
                twist_r = T_instant_dot_r@self.TransInv(T_instant_r)
            
            posedot_l = self.se3ToVec(twist_l)
            posedot_r = self.se3ToVec(twist_r)

            return None, T_instant_l, posedot_l, None, T_instant_r, posedot_r
    
    def jacobian(self, theta, nullspace_motion="fullbody"):
        if self.ref_frame == "body":
            Jl = self.JacobianBody(self.screwlist_l, theta[0:7]) # 6x7
            Jr = self.JacobianBody(self.screwlist_r, theta[7:14]) # 6x7
        elif self.ref_frame == "space":
            Jl = self.JacobianSpace(self.screwlist_l, theta[0:7])
            Jr = self.JacobianSpace(self.screwlist_r, theta[7:14])
        else:
            theta1, theta2, theta3, theta4, theta5, theta6, theta7, theta8, theta9, theta10, theta11, theta12, theta13, theta14 = theta[0], theta[1], theta[2], theta[3], theta[4], theta[5], theta[6], theta[7], theta[8], theta[9], theta[10], theta[11], theta[12], theta[13]
            l1,l2,l3,l4,l5 = self.dh_l[0], self.dh_l[1], self.dh_l[2], self.dh_l[3], self.dh_l[4]

            Jl = np.array([
                [
                    0,
                    -np.sin(theta1 + np.pi/2),
                    np.cos(theta1 + np.pi/2)*np.sin(theta2),
                    - np.cos(theta3)*np.sin(theta1 + np.pi/2) - np.cos(theta2)*np.cos(theta1 + np.pi/2)*np.sin(theta3),
                    np.cos(theta4)*np.cos(theta1 + np.pi/2)*np.sin(theta2) - np.sin(theta4)*(np.sin(theta3)*np.sin(theta1 + np.pi/2) - np.cos(theta2)*np.cos(theta3)*np.cos(theta1 + np.pi/2)),
                    np.sin(theta5)*(np.cos(theta4)*(np.sin(theta3)*np.sin(theta1 + np.pi/2) - np.cos(theta2)*np.cos(theta3)*np.cos(theta1 + np.pi/2)) + np.cos(theta1 + np.pi/2)*np.sin(theta2)*np.sin(theta4)) - np.cos(theta5)*(np.cos(theta3)*np.sin(theta1 + np.pi/2) + np.cos(theta2)*np.cos(theta1 + np.pi/2)*np.sin(theta3)),
                    np.cos(theta6)*(np.sin(theta4)*(np.sin(theta3)*np.sin(theta1 + np.pi/2) - np.cos(theta2)*np.cos(theta3)*np.cos(theta1 + np.pi/2)) - np.cos(theta4)*np.cos(theta1 + np.pi/2)*np.sin(theta2)) - np.sin(theta6)*(np.cos(theta5)*(np.cos(theta4)*(np.sin(theta3)*np.sin(theta1 + np.pi/2) - np.cos(theta2)*np.cos(theta3)*np.cos(theta1 + np.pi/2)) + np.cos(theta1 + np.pi/2)*np.sin(theta2)*np.sin(theta4)) + np.sin(theta5)*(np.cos(theta3)*np.sin(theta1 + np.pi/2) + np.cos(theta2)*np.cos(theta1 + np.pi/2)*np.sin(theta3)))
                ],
                [
                    -1,
                    0,
                    -np.cos(theta2),
                    -np.sin(theta2)*np.sin(theta3),
                    np.cos(theta3)*np.sin(theta2)*np.sin(theta4) - np.cos(theta2)*np.cos(theta4),
                    - np.sin(theta5)*(np.cos(theta2)*np.sin(theta4) + np.cos(theta3)*np.cos(theta4)*np.sin(theta2)) - np.cos(theta5)*np.sin(theta2)*np.sin(theta3),
                    np.sin(theta6)*(np.cos(theta5)*(np.cos(theta2)*np.sin(theta4) + np.cos(theta3)*np.cos(theta4)*np.sin(theta2)) - np.sin(theta2)*np.sin(theta3)*np.sin(theta5)) - np.cos(theta6)*(np.cos(theta2)*np.cos(theta4) - np.cos(theta3)*np.sin(theta2)*np.sin(theta4))
                ],
                [
                    0,
                    np.cos(theta1 + np.pi/2),
                    np.sin(theta2)*np.sin(theta1 + np.pi/2),
                    np.cos(theta3)*np.cos(theta1 + np.pi/2) - np.cos(theta2)*np.sin(theta3)*np.sin(theta1 + np.pi/2),
                    np.sin(theta4)*(np.cos(theta1 + np.pi/2)*np.sin(theta3) + np.cos(theta2)*np.cos(theta3)*np.sin(theta1 + np.pi/2)) + np.cos(theta4)*np.sin(theta2)*np.sin(theta1 + np.pi/2),
                    np.cos(theta5)*(np.cos(theta3)*np.cos(theta1 + np.pi/2) - np.cos(theta2)*np.sin(theta3)*np.sin(theta1 + np.pi/2)) - np.sin(theta5)*(np.cos(theta4)*(np.cos(theta1 + np.pi/2)*np.sin(theta3) + np.cos(theta2)*np.cos(theta3)*np.sin(theta1 + np.pi/2)) - np.sin(theta2)*np.sin(theta4)*np.sin(theta1 + np.pi/2)),   
                    np.sin(theta6)*(np.cos(theta5)*(np.cos(theta4)*(np.cos(theta1 + np.pi/2)*np.sin(theta3) + np.cos(theta2)*np.cos(theta3)*np.sin(theta1 + np.pi/2)) - np.sin(theta2)*np.sin(theta4)*np.sin(theta1 + np.pi/2)) + np.sin(theta5)*(np.cos(theta3)*np.cos(theta1 + np.pi/2) - np.cos(theta2)*np.sin(theta3)*np.sin(theta1 + np.pi/2))) + np.cos(theta6)*(np.sin(theta4)*(np.cos(theta1 + np.pi/2)*np.sin(theta3) + np.cos(theta2)*np.cos(theta3)*np.sin(theta1 + np.pi/2)) + np.cos(theta4)*np.sin(theta2)*np.sin(theta1 + np.pi/2))
                ],
                [
                    l4*(np.sin(theta4)*(np.cos(theta1 + np.pi/2)*np.sin(theta3) + np.cos(theta2)*np.cos(theta3)*np.sin(theta1 + np.pi/2)) + np.cos(theta4)*np.sin(theta2)*np.sin(theta1 + np.pi/2)) + l5*(np.sin(theta6)*(np.cos(theta5)*(np.cos(theta4)*(np.cos(theta1 + np.pi/2)*np.sin(theta3) + np.cos(theta2)*np.cos(theta3)*np.sin(theta1 + np.pi/2)) - np.sin(theta2)*np.sin(theta4)*np.sin(theta1 + np.pi/2)) + np.sin(theta5)*(np.cos(theta3)*np.cos(theta1 + np.pi/2) - np.cos(theta2)*np.sin(theta3)*np.sin(theta1 + np.pi/2))) + np.cos(theta6)*(np.sin(theta4)*(np.cos(theta1 + np.pi/2)*np.sin(theta3) + np.cos(theta2)*np.cos(theta3)*np.sin(theta1 + np.pi/2)) + np.cos(theta4)*np.sin(theta2)*np.sin(theta1 + np.pi/2))) + l3*np.sin(theta2)*np.sin(theta1 + np.pi/2), l5*(np.sin(theta6)*(np.cos(theta5)*(np.cos(theta2)*np.cos(theta1 + np.pi/2)*np.sin(theta4) + np.cos(theta3)*np.cos(theta4)*np.cos(theta1 + np.pi/2)*np.sin(theta2)) - np.cos(theta1 + np.pi/2)*np.sin(theta2)*np.sin(theta3)*np.sin(theta5)) - np.cos(theta6)*(np.cos(theta2)*np.cos(theta4)*np.cos(theta1 + np.pi/2) - np.cos(theta3)*np.cos(theta1 + np.pi/2)*np.sin(theta2)*np.sin(theta4))) - l4*(np.cos(theta2)*np.cos(theta4)*np.cos(theta1 + np.pi/2) - np.cos(theta3)*np.cos(theta1 + np.pi/2)*np.sin(theta2)*np.sin(theta4)) - l3*np.cos(theta2)*np.cos(theta1 + np.pi/2), l4*np.sin(theta4)*(np.cos(theta3)*np.sin(theta1 + np.pi/2) + np.cos(theta2)*np.cos(theta1 + np.pi/2)*np.sin(theta3)) - l5*(np.sin(theta6)*(np.sin(theta5)*(np.sin(theta3)*np.sin(theta1 + np.pi/2) - np.cos(theta2)*np.cos(theta3)*np.cos(theta1 + np.pi/2)) - np.cos(theta4)*np.cos(theta5)*(np.cos(theta3)*np.sin(theta1 + np.pi/2) + np.cos(theta2)*np.cos(theta1 + np.pi/2)*np.sin(theta3))) - np.cos(theta6)*np.sin(theta4)*(np.cos(theta3)*np.sin(theta1 + np.pi/2) + np.cos(theta2)*np.cos(theta1 + np.pi/2)*np.sin(theta3))),
                    l5*(np.cos(theta6)*(np.cos(theta4)*(np.sin(theta3)*np.sin(theta1 + np.pi/2) - np.cos(theta2)*np.cos(theta3)*np.cos(theta1 + np.pi/2)) + np.cos(theta1 + np.pi/2)*np.sin(theta2)*np.sin(theta4)) - np.cos(theta5)*np.sin(theta6)*(np.sin(theta4)*(np.sin(theta3)*np.sin(theta1 + np.pi/2) - np.cos(theta2)*np.cos(theta3)*np.cos(theta1 + np.pi/2)) - np.cos(theta4)*np.cos(theta1 + np.pi/2)*np.sin(theta2))) + l4*(np.cos(theta4)*(np.sin(theta3)*np.sin(theta1 + np.pi/2) - np.cos(theta2)*np.cos(theta3)*np.cos(theta1 + np.pi/2)) + np.cos(theta1 + np.pi/2)*np.sin(theta2)*np.sin(theta4)),
                    -l5*np.sin(theta6)*(np.sin(theta5)*(np.cos(theta4)*(np.sin(theta3)*np.sin(theta1 + np.pi/2) - np.cos(theta2)*np.cos(theta3)*np.cos(theta1 + np.pi/2)) + np.cos(theta1 + np.pi/2)*np.sin(theta2)*np.sin(theta4)) - np.cos(theta5)*(np.cos(theta3)*np.sin(theta1 + np.pi/2) + np.cos(theta2)*np.cos(theta1 + np.pi/2)*np.sin(theta3))),
                    -l5*(np.sin(theta6)*(np.sin(theta4)*(np.sin(theta3)*np.sin(theta1 + np.pi/2) - np.cos(theta2)*np.cos(theta3)*np.cos(theta1 + np.pi/2)) - np.cos(theta4)*np.cos(theta1 + np.pi/2)*np.sin(theta2)) - np.cos(theta6)*(np.cos(theta5)*(np.cos(theta4)*(np.sin(theta3)*np.sin(theta1 + np.pi/2) - np.cos(theta2)*np.cos(theta3)*np.cos(theta1 + np.pi/2)) + np.cos(theta1 + np.pi/2)*np.sin(theta2)*np.sin(theta4)) + np.sin(theta5)*(np.cos(theta3)*np.sin(theta1 + np.pi/2) + np.cos(theta2)*np.cos(theta1 + np.pi/2)*np.sin(theta3)))),
                    0
                ],
                [
                    0,
                    l5*(np.sin(theta6)*(np.cos(theta5)*(np.sin(theta2)*np.sin(theta4) - np.cos(theta2)*np.cos(theta3)*np.cos(theta4)) + np.cos(theta2)*np.sin(theta3)*np.sin(theta5)) - np.cos(theta6)*(np.cos(theta4)*np.sin(theta2) + np.cos(theta2)*np.cos(theta3)*np.sin(theta4))) - l4*(np.cos(theta4)*np.sin(theta2) + np.cos(theta2)*np.cos(theta3)*np.sin(theta4)) - l3*np.sin(theta2),
                    l5*(np.sin(theta6)*(np.cos(theta3)*np.sin(theta2)*np.sin(theta5) + np.cos(theta4)*np.cos(theta5)*np.sin(theta2)*np.sin(theta3)) + np.cos(theta6)*np.sin(theta2)*np.sin(theta3)*np.sin(theta4)) + l4*np.sin(theta2)*np.sin(theta3)*np.sin(theta4),
                    - l4*(np.cos(theta2)*np.sin(theta4) + np.cos(theta3)*np.cos(theta4)*np.sin(theta2)) - l5*(np.cos(theta6)*(np.cos(theta2)*np.sin(theta4) + np.cos(theta3)*np.cos(theta4)*np.sin(theta2)) + np.cos(theta5)*np.sin(theta6)*(np.cos(theta2)*np.cos(theta4) - np.cos(theta3)*np.sin(theta2)*np.sin(theta4))),
                    l5*np.sin(theta6)*(np.sin(theta5)*(np.cos(theta2)*np.sin(theta4) + np.cos(theta3)*np.cos(theta4)*np.sin(theta2)) + np.cos(theta5)*np.sin(theta2)*np.sin(theta3)),
                    -l5*(np.cos(theta6)*(np.cos(theta5)*(np.cos(theta2)*np.sin(theta4) + np.cos(theta3)*np.cos(theta4)*np.sin(theta2)) - np.sin(theta2)*np.sin(theta3)*np.sin(theta5)) + np.sin(theta6)*(np.cos(theta2)*np.cos(theta4) - np.cos(theta3)*np.sin(theta2)*np.sin(theta4))),
                    0
                ],
                [
                    l4*(np.sin(theta4)*(np.sin(theta3)*np.sin(theta1 + np.pi/2) - np.cos(theta2)*np.cos(theta3)*np.cos(theta1 + np.pi/2)) - np.cos(theta4)*np.cos(theta1 + np.pi/2)*np.sin(theta2)) + l5*(np.cos(theta6)*(np.sin(theta4)*(np.sin(theta3)*np.sin(theta1 + np.pi/2) - np.cos(theta2)*np.cos(theta3)*np.cos(theta1 + np.pi/2)) - np.cos(theta4)*np.cos(theta1 + np.pi/2)*np.sin(theta2)) + np.sin(theta6)*(np.cos(theta5)*(np.cos(theta4)*(np.sin(theta3)*np.sin(theta1 + np.pi/2) - np.cos(theta2)*np.cos(theta3)*np.cos(theta1 + np.pi/2)) + np.cos(theta1 + np.pi/2)*np.sin(theta2)*np.sin(theta4)) + np.sin(theta5)*(np.cos(theta3)*np.sin(theta1 + np.pi/2) + np.cos(theta2)*np.cos(theta1 + np.pi/2)*np.sin(theta3)))) - l3*np.cos(theta1 + np.pi/2)*np.sin(theta2),
                    l5*(np.sin(theta6)*(np.cos(theta5)*(np.cos(theta2)*np.sin(theta4)*np.sin(theta1 + np.pi/2) + np.cos(theta3)*np.cos(theta4)*np.sin(theta2)*np.sin(theta1 + np.pi/2)) - np.sin(theta2)*np.sin(theta3)*np.sin(theta5)*np.sin(theta1 + np.pi/2)) - np.cos(theta6)*(np.cos(theta2)*np.cos(theta4)*np.sin(theta1 + np.pi/2) - np.cos(theta3)*np.sin(theta2)*np.sin(theta4)*np.sin(theta1 + np.pi/2))) - l4*(np.cos(theta2)*np.cos(theta4)*np.sin(theta1 + np.pi/2) - np.cos(theta3)*np.sin(theta2)*np.sin(theta4)*np.sin(theta1 + np.pi/2)) - l3*np.cos(theta2)*np.sin(theta1 + np.pi/2),
                    l5*(np.sin(theta6)*(np.sin(theta5)*(np.cos(theta1 + np.pi/2)*np.sin(theta3) + np.cos(theta2)*np.cos(theta3)*np.sin(theta1 + np.pi/2)) - np.cos(theta4)*np.cos(theta5)*(np.cos(theta3)*np.cos(theta1 + np.pi/2) - np.cos(theta2)*np.sin(theta3)*np.sin(theta1 + np.pi/2))) - np.cos(theta6)*np.sin(theta4)*(np.cos(theta3)*np.cos(theta1 + np.pi/2) - np.cos(theta2)*np.sin(theta3)*np.sin(theta1 + np.pi/2))) - l4*np.sin(theta4)*(np.cos(theta3)*np.cos(theta1 + np.pi/2) - np.cos(theta2)*np.sin(theta3)*np.sin(theta1 + np.pi/2)),
                    - l4*(np.cos(theta4)*(np.cos(theta1 + np.pi/2)*np.sin(theta3) + np.cos(theta2)*np.cos(theta3)*np.sin(theta1 + np.pi/2)) - np.sin(theta2)*np.sin(theta4)*np.sin(theta1 + np.pi/2)) - l5*(np.cos(theta6)*(np.cos(theta4)*(np.cos(theta1 + np.pi/2)*np.sin(theta3) + np.cos(theta2)*np.cos(theta3)*np.sin(theta1 + np.pi/2)) - np.sin(theta2)*np.sin(theta4)*np.sin(theta1 + np.pi/2)) - np.cos(theta5)*np.sin(theta6)*(np.sin(theta4)*(np.cos(theta1 + np.pi/2)*np.sin(theta3) + np.cos(theta2)*np.cos(theta3)*np.sin(theta1 + np.pi/2)) + np.cos(theta4)*np.sin(theta2)*np.sin(theta1 + np.pi/2))), 
                    l5*np.sin(theta6)*(np.sin(theta5)*(np.cos(theta4)*(np.cos(theta1 + np.pi/2)*np.sin(theta3) + np.cos(theta2)*np.cos(theta3)*np.sin(theta1 + np.pi/2)) - np.sin(theta2)*np.sin(theta4)*np.sin(theta1 + np.pi/2)) - np.cos(theta5)*(np.cos(theta3)*np.cos(theta1 + np.pi/2) - np.cos(theta2)*np.sin(theta3)*np.sin(theta1 + np.pi/2))), 
                    l5*(np.sin(theta6)*(np.sin(theta4)*(np.cos(theta1 + np.pi/2)*np.sin(theta3) + np.cos(theta2)*np.cos(theta3)*np.sin(theta1 + np.pi/2)) + np.cos(theta4)*np.sin(theta2)*np.sin(theta1 + np.pi/2)) - np.cos(theta6)*(np.cos(theta5)*(np.cos(theta4)*(np.cos(theta1 + np.pi/2)*np.sin(theta3) + np.cos(theta2)*np.cos(theta3)*np.sin(theta1 + np.pi/2)) - np.sin(theta2)*np.sin(theta4)*np.sin(theta1 + np.pi/2)) + np.sin(theta5)*(np.cos(theta3)*np.cos(theta1 + np.pi/2) - np.cos(theta2)*np.sin(theta3)*np.sin(theta1 + np.pi/2)))),
                    0
                ]

            ])

            Jr = np.array([
                [
                    0,
                    np.sin(theta8 + np.pi/2),
                    -np.cos(theta8 + np.pi/2)*np.sin(theta9),
                    np.cos(theta10)*np.sin(theta8 + np.pi/2) + np.cos(theta9)*np.cos(theta8 + np.pi/2)*np.sin(theta10),
                    np.sin(theta11)*(np.sin(theta10)*np.sin(theta8 + np.pi/2) - np.cos(theta9)*np.cos(theta10)*np.cos(theta8 + np.pi/2)) - np.cos(theta11)*np.cos(theta8 + np.pi/2)*np.sin(theta9),
                    np.cos(theta12)*(np.cos(theta10)*np.sin(theta8 + np.pi/2) + np.cos(theta9)*np.cos(theta8 + np.pi/2)*np.sin(theta10)) - np.sin(theta12)*(np.cos(theta11)*(np.sin(theta10)*np.sin(theta8 + np.pi/2) - np.cos(theta9)*np.cos(theta10)*np.cos(theta8 + np.pi/2)) + np.cos(theta8 + np.pi/2)*np.sin(theta9)*np.sin(theta11)), 
                    np.cos(theta13)*(np.sin(theta11)*(np.sin(theta10)*np.sin(theta8 + np.pi/2) - np.cos(theta9)*np.cos(theta10)*np.cos(theta8 + np.pi/2)) - np.cos(theta11)*np.cos(theta8 + np.pi/2)*np.sin(theta9)) + np.sin(theta13)*(np.cos(theta12)*(np.cos(theta11)*(np.sin(theta10)*np.sin(theta8 + np.pi/2) - np.cos(theta9)*np.cos(theta10)*np.cos(theta8 + np.pi/2)) + np.cos(theta8 + np.pi/2)*np.sin(theta9)*np.sin(theta11)) + np.sin(theta12)*(np.cos(theta10)*np.sin(theta8 + np.pi/2) + np.cos(theta9)*np.cos(theta8 + np.pi/2)*np.sin(theta10)))
                ],
                [
                    -1,
                    0,
                    -np.cos(theta9),
                    -np.sin(theta9)*np.sin(theta10),
                    np.cos(theta10)*np.sin(theta9)*np.sin(theta11) - np.cos(theta9)*np.cos(theta11),
                    - np.sin(theta12)*(np.cos(theta9)*np.sin(theta11) + np.cos(theta10)*np.cos(theta11)*np.sin(theta9)) - np.cos(theta12)*np.sin(theta9)*np.sin(theta10), 
                    np.sin(theta13)*(np.cos(theta12)*(np.cos(theta9)*np.sin(theta11) + np.cos(theta10)*np.cos(theta11)*np.sin(theta9)) - np.sin(theta9)*np.sin(theta10)*np.sin(theta12)) - np.cos(theta13)*(np.cos(theta9)*np.cos(theta11) - np.cos(theta10)*np.sin(theta9)*np.sin(theta11))
                ],
                [
                    0,
                    -np.cos(theta8 + np.pi/2),
                    -np.sin(theta9)*np.sin(theta8 + np.pi/2),
                    np.cos(theta9)*np.sin(theta10)*np.sin(theta8 + np.pi/2) - np.cos(theta10)*np.cos(theta8 + np.pi/2),
                    - np.sin(theta11)*(np.cos(theta8 + np.pi/2)*np.sin(theta10) + np.cos(theta9)*np.cos(theta10)*np.sin(theta8 + np.pi/2)) - np.cos(theta11)*np.sin(theta9)*np.sin(theta8 + np.pi/2), 
                    np.sin(theta12)*(np.cos(theta11)*(np.cos(theta8 + np.pi/2)*np.sin(theta10) + np.cos(theta9)*np.cos(theta10)*np.sin(theta8 + np.pi/2)) - np.sin(theta9)*np.sin(theta11)*np.sin(theta8 + np.pi/2)) - np.cos(theta12)*(np.cos(theta10)*np.cos(theta8 + np.pi/2) - np.cos(theta9)*np.sin(theta10)*np.sin(theta8 + np.pi/2)), 
                    - np.sin(theta13)*(np.cos(theta12)*(np.cos(theta11)*(np.cos(theta8 + np.pi/2)*np.sin(theta10) + np.cos(theta9)*np.cos(theta10)*np.sin(theta8 + np.pi/2)) - np.sin(theta9)*np.sin(theta11)*np.sin(theta8 + np.pi/2)) + np.sin(theta12)*(np.cos(theta10)*np.cos(theta8 + np.pi/2) - np.cos(theta9)*np.sin(theta10)*np.sin(theta8 + np.pi/2))) - np.cos(theta13)*(np.sin(theta11)*(np.cos(theta8 + np.pi/2)*np.sin(theta10) + np.cos(theta9)*np.cos(theta10)*np.sin(theta8 + np.pi/2)) + np.cos(theta11)*np.sin(theta9)*np.sin(theta8 + np.pi/2))
                ],
                [
                    l4*(np.sin(theta11)*(np.cos(theta8 + np.pi/2)*np.sin(theta10) + np.cos(theta9)*np.cos(theta10)*np.sin(theta8 + np.pi/2)) + np.cos(theta11)*np.sin(theta9)*np.sin(theta8 + np.pi/2)) + l5*(np.sin(theta13)*(np.cos(theta12)*(np.cos(theta11)*(np.cos(theta8 + np.pi/2)*np.sin(theta10) + np.cos(theta9)*np.cos(theta10)*np.sin(theta8 + np.pi/2)) - np.sin(theta9)*np.sin(theta11)*np.sin(theta8 + np.pi/2)) + np.sin(theta12)*(np.cos(theta10)*np.cos(theta8 + np.pi/2) - np.cos(theta9)*np.sin(theta10)*np.sin(theta8 + np.pi/2))) + np.cos(theta13)*(np.sin(theta11)*(np.cos(theta8 + np.pi/2)*np.sin(theta10) + np.cos(theta9)*np.cos(theta10)*np.sin(theta8 + np.pi/2)) + np.cos(theta11)*np.sin(theta9)*np.sin(theta8 + np.pi/2))) + l3*np.sin(theta9)*np.sin(theta8 + np.pi/2), 
                    l5*(np.sin(theta13)*(np.cos(theta12)*(np.cos(theta9)*np.cos(theta8 + np.pi/2)*np.sin(theta11) + np.cos(theta10)*np.cos(theta11)*np.cos(theta8 + np.pi/2)*np.sin(theta9)) - np.cos(theta8 + np.pi/2)*np.sin(theta9)*np.sin(theta10)*np.sin(theta12)) - np.cos(theta13)*(np.cos(theta9)*np.cos(theta11)*np.cos(theta8 + np.pi/2) - np.cos(theta10)*np.cos(theta8 + np.pi/2)*np.sin(theta9)*np.sin(theta11))) - l4*(np.cos(theta9)*np.cos(theta11)*np.cos(theta8 + np.pi/2) - np.cos(theta10)*np.cos(theta8 + np.pi/2)*np.sin(theta9)*np.sin(theta11)) - l3*np.cos(theta9)*np.cos(theta8 + np.pi/2),
                    l4*np.sin(theta11)*(np.cos(theta10)*np.sin(theta8 + np.pi/2) + np.cos(theta9)*np.cos(theta8 + np.pi/2)*np.sin(theta10)) - l5*(np.sin(theta13)*(np.sin(theta12)*(np.sin(theta10)*np.sin(theta8 + np.pi/2) - np.cos(theta9)*np.cos(theta10)*np.cos(theta8 + np.pi/2)) - np.cos(theta11)*np.cos(theta12)*(np.cos(theta10)*np.sin(theta8 + np.pi/2) + np.cos(theta9)*np.cos(theta8 + np.pi/2)*np.sin(theta10))) - np.cos(theta13)*np.sin(theta11)*(np.cos(theta10)*np.sin(theta8 + np.pi/2) + np.cos(theta9)*np.cos(theta8 + np.pi/2)*np.sin(theta10))), 
                    l5*(np.cos(theta13)*(np.cos(theta11)*(np.sin(theta10)*np.sin(theta8 + np.pi/2) - np.cos(theta9)*np.cos(theta10)*np.cos(theta8 + np.pi/2)) + np.cos(theta8 + np.pi/2)*np.sin(theta9)*np.sin(theta11)) - np.cos(theta12)*np.sin(theta13)*(np.sin(theta11)*(np.sin(theta10)*np.sin(theta8 + np.pi/2) - np.cos(theta9)*np.cos(theta10)*np.cos(theta8 + np.pi/2)) - np.cos(theta11)*np.cos(theta8 + np.pi/2)*np.sin(theta9))) + l4*(np.cos(theta11)*(np.sin(theta10)*np.sin(theta8 + np.pi/2) - np.cos(theta9)*np.cos(theta10)*np.cos(theta8 + np.pi/2)) + np.cos(theta8 + np.pi/2)*np.sin(theta9)*np.sin(theta11)),
                    -l5*np.sin(theta13)*(np.sin(theta12)*(np.cos(theta11)*(np.sin(theta10)*np.sin(theta8 + np.pi/2) - np.cos(theta9)*np.cos(theta10)*np.cos(theta8 + np.pi/2)) + np.cos(theta8 + np.pi/2)*np.sin(theta9)*np.sin(theta11)) - np.cos(theta12)*(np.cos(theta10)*np.sin(theta8 + np.pi/2) + np.cos(theta9)*np.cos(theta8 + np.pi/2)*np.sin(theta10))),
                    -l5*(np.sin(theta13)*(np.sin(theta11)*(np.sin(theta10)*np.sin(theta8 + np.pi/2) - np.cos(theta9)*np.cos(theta10)*np.cos(theta8 + np.pi/2)) - np.cos(theta11)*np.cos(theta8 + np.pi/2)*np.sin(theta9)) - np.cos(theta13)*(np.cos(theta12)*(np.cos(theta11)*(np.sin(theta10)*np.sin(theta8 + np.pi/2) - np.cos(theta9)*np.cos(theta10)*np.cos(theta8 + np.pi/2)) + np.cos(theta8 + np.pi/2)*np.sin(theta9)*np.sin(theta11)) + np.sin(theta12)*(np.cos(theta10)*np.sin(theta8 + np.pi/2) + np.cos(theta9)*np.cos(theta8 + np.pi/2)*np.sin(theta10)))),
                    0
                ],
                [
                    0,
                    l4*(np.cos(theta11)*np.sin(theta9) + np.cos(theta9)*np.cos(theta10)*np.sin(theta11)) - l5*(np.sin(theta13)*(np.cos(theta12)*(np.sin(theta9)*np.sin(theta11) - np.cos(theta9)*np.cos(theta10)*np.cos(theta11)) + np.cos(theta9)*np.sin(theta10)*np.sin(theta12)) - np.cos(theta13)*(np.cos(theta11)*np.sin(theta9) + np.cos(theta9)*np.cos(theta10)*np.sin(theta11))) + l3*np.sin(theta9), 
                    - l5*(np.sin(theta13)*(np.cos(theta10)*np.sin(theta9)*np.sin(theta12) + np.cos(theta11)*np.cos(theta12)*np.sin(theta9)*np.sin(theta10)) + np.cos(theta13)*np.sin(theta9)*np.sin(theta10)*np.sin(theta11)) - l4*np.sin(theta9)*np.sin(theta10)*np.sin(theta11),
                    l4*(np.cos(theta9)*np.sin(theta11) + np.cos(theta10)*np.cos(theta11)*np.sin(theta9)) + l5*(np.cos(theta13)*(np.cos(theta9)*np.sin(theta11) + np.cos(theta10)*np.cos(theta11)*np.sin(theta9)) + np.cos(theta12)*np.sin(theta13)*(np.cos(theta9)*np.cos(theta11) - np.cos(theta10)*np.sin(theta9)*np.sin(theta11))),
                    -l5*np.sin(theta13)*(np.sin(theta12)*(np.cos(theta9)*np.sin(theta11) + np.cos(theta10)*np.cos(theta11)*np.sin(theta9)) + np.cos(theta12)*np.sin(theta9)*np.sin(theta10)),
                    l5*(np.cos(theta13)*(np.cos(theta12)*(np.cos(theta9)*np.sin(theta11) + np.cos(theta10)*np.cos(theta11)*np.sin(theta9)) - np.sin(theta9)*np.sin(theta10)*np.sin(theta12)) + np.sin(theta13)*(np.cos(theta9)*np.cos(theta11) - np.cos(theta10)*np.sin(theta9)*np.sin(theta11))),
                    0
                ],
                [
                    l4*(np.sin(theta11)*(np.sin(theta10)*np.sin(theta8 + np.pi/2) - np.cos(theta9)*np.cos(theta10)*np.cos(theta8 + np.pi/2)) - np.cos(theta11)*np.cos(theta8 + np.pi/2)*np.sin(theta9)) + l5*(np.cos(theta13)*(np.sin(theta11)*(np.sin(theta10)*np.sin(theta8 + np.pi/2) - np.cos(theta9)*np.cos(theta10)*np.cos(theta8 + np.pi/2)) - np.cos(theta11)*np.cos(theta8 + np.pi/2)*np.sin(theta9)) + np.sin(theta13)*(np.cos(theta12)*(np.cos(theta11)*(np.sin(theta10)*np.sin(theta8 + np.pi/2) - np.cos(theta9)*np.cos(theta10)*np.cos(theta8 + np.pi/2)) + np.cos(theta8 + np.pi/2)*np.sin(theta9)*np.sin(theta11)) + np.sin(theta12)*(np.cos(theta10)*np.sin(theta8 + np.pi/2) + np.cos(theta9)*np.cos(theta8 + np.pi/2)*np.sin(theta10)))) - l3*np.cos(theta8 + np.pi/2)*np.sin(theta9), 
                    l5*(np.sin(theta13)*(np.cos(theta12)*(np.cos(theta9)*np.sin(theta11)*np.sin(theta8 + np.pi/2) + np.cos(theta10)*np.cos(theta11)*np.sin(theta9)*np.sin(theta8 + np.pi/2)) - np.sin(theta9)*np.sin(theta10)*np.sin(theta12)*np.sin(theta8 + np.pi/2)) - np.cos(theta13)*(np.cos(theta9)*np.cos(theta11)*np.sin(theta8 + np.pi/2) - np.cos(theta10)*np.sin(theta9)*np.sin(theta11)*np.sin(theta8 + np.pi/2))) - l4*(np.cos(theta9)*np.cos(theta11)*np.sin(theta8 + np.pi/2) - np.cos(theta10)*np.sin(theta9)*np.sin(theta11)*np.sin(theta8 + np.pi/2)) - l3*np.cos(theta9)*np.sin(theta8 + np.pi/2), l5*(np.sin(theta13)*(np.sin(theta12)*(np.cos(theta8 + np.pi/2)*np.sin(theta10) + np.cos(theta9)*np.cos(theta10)*np.sin(theta8 + np.pi/2)) - np.cos(theta11)*np.cos(theta12)*(np.cos(theta10)*np.cos(theta8 + np.pi/2) - np.cos(theta9)*np.sin(theta10)*np.sin(theta8 + np.pi/2))) - np.cos(theta13)*np.sin(theta11)*(np.cos(theta10)*np.cos(theta8 + np.pi/2) - np.cos(theta9)*np.sin(theta10)*np.sin(theta8 + np.pi/2))) - l4*np.sin(theta11)*(np.cos(theta10)*np.cos(theta8 + np.pi/2) - np.cos(theta9)*np.sin(theta10)*np.sin(theta8 + np.pi/2)),
                    - l4*(np.cos(theta11)*(np.cos(theta8 + np.pi/2)*np.sin(theta10) + np.cos(theta9)*np.cos(theta10)*np.sin(theta8 + np.pi/2)) - np.sin(theta9)*np.sin(theta11)*np.sin(theta8 + np.pi/2)) - l5*(np.cos(theta13)*(np.cos(theta11)*(np.cos(theta8 + np.pi/2)*np.sin(theta10) + np.cos(theta9)*np.cos(theta10)*np.sin(theta8 + np.pi/2)) - np.sin(theta9)*np.sin(theta11)*np.sin(theta8 + np.pi/2)) - np.cos(theta12)*np.sin(theta13)*(np.sin(theta11)*(np.cos(theta8 + np.pi/2)*np.sin(theta10) + np.cos(theta9)*np.cos(theta10)*np.sin(theta8 + np.pi/2)) + np.cos(theta11)*np.sin(theta9)*np.sin(theta8 + np.pi/2))),
                    l5*np.sin(theta13)*(np.sin(theta12)*(np.cos(theta11)*(np.cos(theta8 + np.pi/2)*np.sin(theta10) + np.cos(theta9)*np.cos(theta10)*np.sin(theta8 + np.pi/2)) - np.sin(theta9)*np.sin(theta11)*np.sin(theta8 + np.pi/2)) - np.cos(theta12)*(np.cos(theta10)*np.cos(theta8 + np.pi/2) - np.cos(theta9)*np.sin(theta10)*np.sin(theta8 + np.pi/2))),
                    l5*(np.sin(theta13)*(np.sin(theta11)*(np.cos(theta8 + np.pi/2)*np.sin(theta10) + np.cos(theta9)*np.cos(theta10)*np.sin(theta8 + np.pi/2)) + np.cos(theta11)*np.sin(theta9)*np.sin(theta8 + np.pi/2)) - np.cos(theta13)*(np.cos(theta12)*(np.cos(theta11)*(np.cos(theta8 + np.pi/2)*np.sin(theta10) + np.cos(theta9)*np.cos(theta10)*np.sin(theta8 + np.pi/2)) - np.sin(theta9)*np.sin(theta11)*np.sin(theta8 + np.pi/2)) + np.sin(theta12)*(np.cos(theta10)*np.cos(theta8 + np.pi/2) - np.cos(theta9)*np.sin(theta10)*np.sin(theta8 + np.pi/2)))),
                    0
                ]
            ])

        JJT_l = Jl.T @ Jl    ## 7x7
        JJT_l_ = JJT_l + self.lambda_(lavda_max=self.lavda_max, alpha=self.alpha, J=Jl, blending=nullspace_motion)*np.eye(7)
        if np.linalg.det(JJT_l_) != 0:
            JJT_inv_l = np.linalg.inv(JJT_l_) @ Jl.T
        else:
            JJT_inv_l = np.linalg.pinv(JJT_l_) @ Jl.T 

        JJT_r = Jr.T @ Jr    ## 7x7
        JJT_r_ = JJT_r + self.lambda_(lavda_max=self.lavda_max, alpha=self.alpha, J=Jr, blending=nullspace_motion)*np.eye(7)
        if np.linalg.det(JJT_r_) != 0:
            JJT_inv_r = np.linalg.inv(JJT_r_) @ Jr.T
        else:
            JJT_inv_r = np.linalg.pinv(JJT_r_) @ Jr.T 
        return Jl, Jr, JJT_inv_l, JJT_inv_r
    
    def fk(self, theta):
        if self.ref_frame == "body":
            T_actual_l = self.FKinBody(self.M_el, self.screwlist_l, theta[0:7])  # [position, orientation]
            T_actual_r = self.FKinBody(self.M_er, self.screwlist_r, theta[7:14])  # [position, orientation]
        elif self.ref_frame == "space":
            T_actual_l = self.FKinSpace(self.M_el, self.screwlist_l, theta[0:7])  # [position, orientation]
            T_actual_r = self.FKinSpace(self.M_er, self.screwlist_r, theta[7:14])  # [position, orientation]
        else:
            t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14 = theta[0], theta[1], theta[2], theta[3], theta[4], theta[5], theta[6], theta[7], theta[8], theta[9], theta[10], theta[11], theta[12], theta[13]
            l1,l2,l3,l4,l5 = self.dh_l

            dh_params_l = np.array([
                [0.0, np.pi/2,       -l1, t1+np.pi/2],
                [0.0, 0.0,         -l2, 0.0],
                [0.0, -np.pi/2,       0.0, t2],
                [0.0, np.pi/2,   -l3, t3],
                [0.0, -np.pi/2,   0.0, t4],
                [0.0,  np.pi/2,   -l4, t5],
                [0.0,   -np.pi/2,      0.0, t6],
                [0.0,   np.pi/2,      -l5, t7]])

            dh_params_r = np.array([
                [0,        np.pi/2,      l1,      t8+np.pi/2],
                [0,        0,            l2,      0],
                [0,        np.pi/2,      0,      t9],
                [0,        -np.pi/2,     l3,      t10],
                [0,        np.pi/2,      0,      t11],
                [0,        -np.pi/2,     l4,      t12],
                [0,        np.pi/2,      0,      t13],
                [0,        -np.pi/2,     l5,      t14]])
            # Homogeneous Transformation Matrices
            T01 = self.t_matrix(dh_params_l[0,0], dh_params_l[0,1], dh_params_l[0,2], dh_params_l[0,3])
            T1d = self.t_matrix(dh_params_l[1,0], dh_params_l[1,1], dh_params_l[1,2], dh_params_l[1,3])
            Td2 = self.t_matrix(dh_params_l[2,0], dh_params_l[2,1], dh_params_l[2,2], dh_params_l[2,3])
            T23 = self.t_matrix(dh_params_l[3,0], dh_params_l[3,1], dh_params_l[3,2], dh_params_l[3,3])
            T34 = self.t_matrix(dh_params_l[4,0], dh_params_l[4,1], dh_params_l[4,2], dh_params_l[4,3])
            T45 = self.t_matrix(dh_params_l[5,0], dh_params_l[5,1], dh_params_l[5,2], dh_params_l[5,3])
            T56 = self.t_matrix(dh_params_l[6,0], dh_params_l[6,1], dh_params_l[6,2], dh_params_l[6,3])
            T67 = self.t_matrix(dh_params_l[7,0], dh_params_l[7,1], dh_params_l[7,2], dh_params_l[7,3])
            T_actual_l = T01 @T1d @ Td2 @ T23 @ T34 @ T45 @ T56 @T67

            T01 = self.t_matrix(dh_params_r[0,0], dh_params_r[0,1], dh_params_r[0,2], dh_params_r[0,3])
            T1d = self.t_matrix(dh_params_r[1,0], dh_params_r[1,1], dh_params_r[1,2], dh_params_r[1,3])
            Td2 = self.t_matrix(dh_params_r[2,0], dh_params_r[2,1], dh_params_r[2,2], dh_params_r[2,3])
            T23 = self.t_matrix(dh_params_r[3,0], dh_params_r[3,1], dh_params_r[3,2], dh_params_r[3,3])
            T34 = self.t_matrix(dh_params_r[4,0], dh_params_r[4,1], dh_params_r[4,2], dh_params_r[4,3])
            T45 = self.t_matrix(dh_params_r[5,0], dh_params_r[5,1], dh_params_r[5,2], dh_params_r[5,3])
            T56 = self.t_matrix(dh_params_r[6,0], dh_params_r[6,1], dh_params_r[6,2], dh_params_r[6,3])
            T67 = self.t_matrix(dh_params_r[7,0], dh_params_r[7,1], dh_params_r[7,2], dh_params_r[7,3])
            T_actual_r = T01 @T1d @ Td2 @ T23 @ T34 @ T45 @ T56 @T67

        if T_actual_l is None and T_actual_r is None:
            logging.warning("Either didn't receive joint states or error in FK calculation->pose_actual:None")
            return
        return T_actual_l, T_actual_r
    
    def offset_error(self, Td, Ta,Tdo, Tao):
        if self.ref_frame == "body" or self.ref_frame == "space":
            offset_d = self.TransInv(Td)@Tdo
            offset_a = self.TransInv(Ta)@Tao
            oe = self.TransInv(offset_a)@offset_d
        else:
            td = self.TransInv(Td)@Tdo
            ta = self.TransInv(Ta)@Tao
            offset_d = self.rot2eul(td[:3,:3])
            offset_a = self.rot2eul(ta[:3,:3])
            oe = offset_d-offset_a
        return oe

            
    def manipulability_index(self, J):
        _, s, _ = np.linalg.svd(J)
        omega = reduce(operator.mul, s, 1)
        return omega
    
    def lambda_(self, J, lavda_max, alpha, blending):
        if blending=="blending":
            l = lavda_max*np.e**(-alpha*self.manipulability_index(J=J))
        else:
            l = 0.01
        return l

    def cal_q_dot_constraints(self,t, traj_time, Jl_, Jr_, theta,f='fullbody'):
        #print(f"==================================== inside ===============================")
        theta = theta[0:14]
        l1,l2,l3,l4,l5 = self.dh_l
        beta = np.zeros((2,1))
        q_dot_mi = np.zeros((14,1))
        
        omega_l = self.manipulability_index(J=Jl_)
        omega_r = self.manipulability_index(J=Jr_)
        omega = np.concatenate(([omega_l], [omega_r]))
        if f == 'fullbody':
            q_dot_constraints = (self.mean_joints_limit.reshape(14,1)-np.array(theta).reshape(14,1))/self.max_min_dif_sq.reshape(14,1)
        elif f == 'blending':

            q_dot_constraints = (self.mean_joints_limit.reshape(14,1)-np.array(theta).reshape(14,1))/self.max_min_dif_sq.reshape(14,1)
            #print(f"===============================================theta:{theta}, self.joint_states_prev:{self.joint_states_prev},np.subtract(theta-self.joint_states_prev):{np.subtract(np.array(theta),np.array(self.joint_states_prev))}")
            thetad = np.round(np.subtract(np.array(theta),np.array(self.joint_states_prev)), decimals=5)
            #print(f"thetad:{thetad}")
            if np.any(thetad==0):
                q_dot_lmi = np.array([0.0 for _ in range(7)]).reshape(7,1)
                q_dot_rmi = np.array([0.0 for _ in range(7)]).reshape(7,1)
            else:
                q_dot_lmi = (omega_l - self.omega_l_prev)/thetad[0:7].reshape(7,1)
                q_dot_rmi = (omega_r - self.omega_r_prev)/thetad[7:14].reshape(7,1)
            
            q_dot_mi = 0.1*np.vstack((q_dot_lmi, q_dot_rmi))

            beta_l = 1.0/(1+np.e**(self.k*(omega_l-self.omega_)))
            beta_r = 1.0/(1+np.e**(self.k*(omega_r-self.omega_)))
            beta = np.vstack((beta_l, beta_r))
            
            self.omega_l_prev = omega_l
            self.omega_r_prev = omega_r
        else:
            #     right arm
            omega_r = np.array([
                [0,1,0],
                [0,0,1],
                [0,1,0],
                [0,0,1],
                
            ])
            joints_r = np.array([
                [0, -l2-l3, 0],
                [0, -l3, 0],
                [0, 0, 0],
                [0, 0, 0],
            ])
            joints_vel_r = np.cross(joints_r, omega_r) # 4x3
            screwlist_r = np.vstack((omega_r.T,(np.cross(joints_r, omega_r)).T))
            M_er = np.array([[0, 0, 1, 0], 
                                [0, -1, 0, -l1-l2-l3], 
                                [1, 0, 0, 0], 
                                [0, 0, 0, 1]])
            #     left arm
            omega_l = np.array([
                [0,-1,0],
                [0,0,1],
                [0,-1,0],
                [0,0,1],
            ])
            joints_l = np.array([
                [0, -l2-l3, 0],
                [0, -l3, 0],
                [0, 0, 0],
                [0, 0, 0],
            ])
            joints_vel_l = np.cross(joints_l, omega_l) 
            screwlist_l = np.vstack((omega_l.T,(np.cross(joints_l, omega_l)).T))
            M_el = np.array([[0, 0, -1, 0], 
                                [0, 1, 0, l1+l2+l3], 
                                [1, 0, 0, 0], 
                                [0, 0, 0, 1]])
            

            T_actual_l = self.FKinBody(M_el, screwlist_l, theta[0:4])  # [position, orientation]
            T_actual_r = self.FKinBody(M_er, screwlist_r, theta[7:11])

            Jl = self.JacobianBody(screwlist_l, theta[0:4]) # 6x7
            Jl = Jl[3:, :]
            Jr = self.JacobianBody(screwlist_r, theta[7:11]) # 6x7
            Jr = Jr[3:, :]
            JJT_l = Jl.T @ Jl    ## 4x4
            JJT_l_ = JJT_l + 0.001*np.eye(4)
            if np.linalg.det(JJT_l_) != 0:
                JJT_inv_l = np.linalg.inv(JJT_l_) @ Jl.T
            else:
                JJT_inv_l = np.linalg.pinv(JJT_l_) @ Jl.T 

            JJT_r = Jr.T @ Jr    ## 7x7
            JJT_r_ = JJT_r + 0.001*np.eye(4)
            if np.linalg.det(JJT_r_) != 0:
                JJT_inv_r = np.linalg.inv(JJT_r_) @ Jr.T
            else:
                JJT_inv_r = np.linalg.pinv(JJT_r_) @ Jr.T 

            center_r = np.array([0.0933, -0.2815, -0.2014])
            center_l = np.array([0.0933, 0.2815, -0.2014])

            plane = np.array([1,0,0])
            r = 0.199

            tc = traj_time/2
            if t<=tc:
                s = 10*(t/tc)**3-15*(t/tc)**4+6*(t/tc)**5
                ang_l = 0.5*np.pi*s
            else:
                s = 10*((t-tc)/tc)**3-15*((t-tc)/tc)**4+6*((t-tc)/tc)**5
                ang_l = -0.5*np.pi*s - 0.5*np.pi
            position_inst_l = center_l + r*(np.array([0.0, np.cos(ang_l), np.sin(ang_l)])) 
            position_act_l = T_actual_l[:3, 3]

            error_l = position_inst_l-position_act_l
            vec_l = position_act_l-center_l
            vec_hat_l = vec_l/np.linalg.norm(vec_l)
            tan_vec_l = np.cross(plane, vec_hat_l)
            error_tan_l = np.dot(error_l, tan_vec_l)*tan_vec_l
            vel_l = 1*error_tan_l
            q_dot_constraints_l = JJT_inv_l@vel_l.reshape(3,1)
            q_dot_constraints_l = np.vstack((q_dot_constraints_l, np.array([0.0, 0.0, 0.0]).reshape(3,1)))

            if t<=tc:
                s = 10*(t/tc)**3-15*(t/tc)**4+6*(t/tc)**5
                ang_r = -0.5*np.pi*s
            else:
                s = 10*((t-tc)/tc)**3-15*((t-tc)/tc)**4+6*((t-tc)/tc)**5
                ang_r = (0.5*np.pi*s)+0.5*np.pi
            position_inst_r = center_r + r*(np.array([0.0, np.cos(ang_r), np.sin(ang_r)])) 
            position_act_r = T_actual_r[:3, 3]

            error_r = position_inst_r-position_act_r
            vec_r = position_act_r-center_r
            vec_hat_r = vec_r/np.linalg.norm(vec_r)            
            tan_vec_r = np.cross(plane, vec_hat_r)
            error_tan_r = np.dot(error_r, tan_vec_r)*tan_vec_r
            
            vel_r = 1*error_tan_r
            q_dot_constraints_r = JJT_inv_r@vel_r.reshape(3,1)
            q_dot_constraints_r = np.vstack((q_dot_constraints_r, np.array([0.0, 0.0, 0.0]).reshape(3,1)))
            q_dot_constraints = np.vstack((q_dot_constraints_l, q_dot_constraints_r))
        return q_dot_constraints, q_dot_mi, beta, omega

    ### ======================== main generator ======================
    def joints_trajectory(self, t, traj_time, theta, T_init_l, T_final_l, T_init_r, T_final_r, controller_switch, nullspace_motion, traj_type, fts_data):
        if t>traj_time:
            t = traj_time
            if not self.completion_f:
                print(f"Execution completed in {traj_time}.")
                self.completion_f = True
            return self.joint_states_prev
        
        _, T_instant_l, posedot_l, _, T_instant_r, posedot_r = self.cart_traj(t, traj_time, T_init_l, T_final_l, T_init_r, T_final_r, traj_type=traj_type)

        Jl, Jr, JJT_inv_l, JJT_inv_r = self.jacobian(theta=theta, nullspace_motion=nullspace_motion)
        T_actual_l, T_actual_r = self.fk(theta=theta)
        #print(f"T_instant_l:{T_instant_l}, Jl:{Jl}")
        R_tor_ee = np.array([[0,-1,0],[0,0,-1], [1,0,0]])
        if self.X_pcmdl is None:
            self.X_pcmdl = np.array([0.0 for _ in range(6)])
            self.x_cmdl = np.array([0.0 for _ in range(6)])
        if self.X_pcmdr is None:
            self.X_pcmdr = np.array([0.0 for _ in range(6)])
            self.x_cmdr = np.array([0.0 for _ in range(6)])
        
        
        #print(f"=============before admittance:{self.k_ @ (np.array(self.se3ToVec(self.MatrixLog6(self.TransInv(T_actual_l)@T_instant_l)))).reshape(6,1)}")
        x_dot_cmdl = self.admittance_control(fts_data=fts_data[0:6], x_cmd=self.x_cmdl.squeeze(), T_actual=T_actual_l, T_instant=T_instant_l, posedot=posedot_l)
        x_dot_cmdr = self.admittance_control(fts_data=fts_data[6:12], x_cmd=self.x_cmdr.squeeze(), T_actual=T_actual_r, T_instant=T_instant_r, posedot=posedot_r)

        self.x_cmdl = self.integrate_joint_positions(theta_prev=self.X_pcmdl.reshape(6,1), thetadot=x_dot_cmdl.reshape(6,1), dt=1/self.sampling_frequency)
        self.x_cmdr = self.integrate_joint_positions(theta_prev=self.X_pcmdr.reshape(6,1), thetadot=x_dot_cmdr.reshape(6,1), dt=1/self.sampling_frequency)

        self.X_pcmdl = self.x_cmdl
        self.X_pcmdr = self.x_cmdr
        #print(f"T_instant_l:{T_instant_r}")

        # T_instant_l[0:3,3] = T_instant_l[0:3,3] + x_cmdl.reshape(1,3).squeeze()
        # T_instant_r[0:3,3] = T_instant_r[0:3,3] + np.array([0,self.x_cmdr.squeeze()[1],0]).reshape(1,3)#x_cmdr.reshape(1,3).squeeze()
        # print(f"T_instant_l:{T_instant_r}")

        #---------- Null space condition----------
        if self.joint_states_prev is None:
            self.joint_states_prev = theta
        q_dot_constraints, q_dot_mi, beta, omega = self.cal_q_dot_constraints(t=t, traj_time=traj_time, Jl_= Jl, Jr_= Jr, theta=theta, f= nullspace_motion)
        #print(f"++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
        #print(f"q_dot_constraints:{q_dot_constraints}, q_dot_mi:{q_dot_mi}, beta:{beta}")
        offset_error_l = self.offset_error(T_instant_l, T_actual_l, T_instant_r, T_actual_r)
        offset_error_r = self.offset_error(T_instant_r, T_actual_r, T_instant_l, T_actual_l)

        

        joint_states_dot_inst_l = self.controller(Jl, JJT_inv_l, T_instant_l, T_actual_l, posedot_l, q_dot_constraints[0:7], q_dot_mi[0:7], beta[0], offset_error_l,controller_switch=controller_switch, x_dot_cmd=x_dot_cmdl)
        joint_states_dot_inst_r = self.controller(Jr, JJT_inv_r, T_instant_r, T_actual_r, posedot_r, q_dot_constraints[7:14], q_dot_mi[7:14], beta[1], offset_error_r,controller_switch=controller_switch, x_dot_cmd=x_dot_cmdr)
        
        joint_states_desired_l = self.integrate_joint_positions(np.array(joint_states_dot_inst_l).flatten(), self.joint_states_prev[0:7], 1/self.sampling_frequency)
        joint_states_desired_r = self.integrate_joint_positions(np.array(joint_states_dot_inst_r).flatten(), self.joint_states_prev[7:14], 1/self.sampling_frequency)
        joint_states_desired = np.concatenate((joint_states_desired_l, joint_states_desired_r))
        self.joint_states_prev = joint_states_desired
        if t==0:
            print(f"-------------Executing trajectory-------------------")
        return joint_states_desired
    
    
    def controller(self, J, JJT_inv, T_instant, T_actual, posedot, q_dot_constraints, q_dot_mi, beta, offset_error,controller_switch, x_dot_cmd):
        """case 1:
                2:
                3:
                4:
                5: blending->manipulability and limit constraints
                6: admittance control
                """
        match controller_switch:
            case '0':
                if self.ref_frame == "body":
                    if self.admittance:
                        joint_states_dot_inst = JJT_inv @ (x_dot_cmd.reshape(6,1) + np.array(posedot).reshape(6,1))#+ self.k_ @ (np.array(self.se3ToVec(self.MatrixLog6(self.TransInv(T_actual)@T_instant)))).reshape(6,1))
                        #joint_states_dot_inst = JJT_inv @ (np.array(posedot).reshape(6,1) + self.k_ @ (np.array(self.se3ToVec(self.MatrixLog6(self.TransInv(T_actual)@T_instant)))).reshape(6,1))
                    else:
                        joint_states_dot_inst = JJT_inv @ (self.Adjoint(self.TransInv(T_actual)@T_instant)@np.array(posedot).reshape(6,1))
                elif self.ref_frame == "space":
                    joint_states_dot_inst = JJT_inv @ (np.array(posedot).reshape(6,1))
                else:
                    joint_states_dot_inst = JJT_inv @ (np.array(posedot).reshape(6,1))
                return joint_states_dot_inst
            case '1':
                if self.ref_frame == "body":
                    joint_states_dot_inst = JJT_inv @ (self.Adjoint(self.TransInv(T_actual)@T_instant)@np.array(posedot).reshape(6,1))+ (np.eye(7)-JJT_inv@J)@ q_dot_constraints
                elif self.ref_frame == "space":
                    joint_states_dot_inst = JJT_inv @ (np.array(posedot).reshape(6,1)+ (np.eye(7)-JJT_inv@J)@ q_dot_constraints)
                else:
                    joint_states_dot_inst = JJT_inv @ np.array(posedot).reshape(6,1)+ (np.eye(7)-JJT_inv@J)@ q_dot_constraints
                return joint_states_dot_inst
            case '2':
                if self.ref_frame == "body":
                    joint_states_dot_inst = JJT_inv @ (self.Adjoint(self.TransInv(T_actual)@T_instant)@np.array(posedot).reshape(6,1)+ self.k_ @ (np.array(self.se3ToVec(self.MatrixLog6(self.TransInv(T_actual)@T_instant)))).reshape(6,1))
                elif self.ref_frame == "space":
                    joint_states_dot_inst = JJT_inv @ (np.array(posedot).reshape(6,1)+ self.k_ @ (np.array(self.se3ToVec(self.MatrixLog6(self.TransInv(T_actual)@T_instant)))).reshape(6,1))
                else:
                    pose = np.concatenate((self.rot2eul(T_instant[:3,:3]), T_instant[:3,3]))
                    pose_a = np.concatenate((self.rot2eul(T_actual[:3,:3]), T_actual[:3,3]))
                    joint_states_dot_inst = JJT_inv @ (np.array(posedot).reshape(6,1)+ self.k_ @ (np.array(pose).reshape(6,1)-np.array(pose_a).reshape(6,1)))
                return joint_states_dot_inst
            case '3':
                if self.ref_frame == "body":
                    joint_states_dot_inst = JJT_inv @ (self.Adjoint(self.TransInv(T_actual)@T_instant)@np.array(posedot).reshape(6,1)+ self.k_ @ (np.array(self.se3ToVec(self.MatrixLog6(self.TransInv(T_actual)@T_instant)))).reshape(6,1)) + (np.eye(7)-JJT_inv@J)@ q_dot_constraints
                elif self.ref_frame == "space" or self.ref_frame == "dh":
                    joint_states_dot_inst = JJT_inv @ (np.array(posedot).reshape(6,1)+ self.k_ @ (np.array(self.se3ToVec(self.MatrixLog6(T_instant@self.TransInv(T_actual))))).reshape(6,1)) + (np.eye(7)-JJT_inv@J)@ q_dot_constraints
                else:
                    pose = np.concatenate((self.rot2eul(T_instant[:3,:3]), T_instant[:3,3]))
                    pose_a = np.concatenate((self.rot2eul(T_actual[:3,:3]), T_actual[:3,3]))
                    joint_states_dot_inst = JJT_inv @ (np.array(posedot).reshape(6,1)+ self.k_ @ (np.array(pose).reshape(6,1)-np.array(pose_a).reshape(6,1))) + (np.eye(7)-JJT_inv@J)@ q_dot_constraints
                return joint_states_dot_inst
            case '4':
                if self.ref_frame == "body":
                    joint_states_dot_inst = JJT_inv @ (self.Adjoint(self.TransInv(T_actual)@T_instant)@np.array(posedot).reshape(6,1)+ self.k_ @ (np.array(self.se3ToVec(self.MatrixLog6(self.TransInv(T_actual)@T_instant)))).reshape(6,1)+self.kc@(self.se3ToVec(self.MatrixLog6(offset_error))).reshape(6,1)) + (np.eye(7)-JJT_inv@J)@ q_dot_constraints
                elif self.ref_frame == "space":
                    joint_states_dot_inst = JJT_inv @ (np.array(posedot).reshape(6,1)+ self.k_ @ (np.array(self.se3ToVec(self.MatrixLog6(self.TransInv(T_actual)@T_instant)))).reshape(6,1) +self.kc@self.se3ToVec(self.MatrixLog6(offset_error))) + (np.eye(7)-JJT_inv@J)@ q_dot_constraints
                else:
                    pose = np.concatenate((self.rot2eul(T_instant[:3,:3]), T_instant[:3,3]))
                    pose_a = np.concatenate((self.rot2eul(T_actual[:3,:3]), T_actual[:3,3]))
                    joint_states_dot_inst = JJT_inv @ (np.array(posedot).reshape(6,1)+ self.k_ @ (np.array(pose).reshape(6,1)-np.array(pose_a).reshape(6,1))) + self.kc@offset_error.reshape(6,1)+(np.eye(7)-JJT_inv@J)@ q_dot_constraints
                return joint_states_dot_inst
            case '5':
                if self.ref_frame == "body":
                    joint_states_dot_inst = JJT_inv @ (self.Adjoint(self.TransInv(T_actual)@T_instant)@np.array(posedot).reshape(6,1)+ self.k_ @ (np.array(self.se3ToVec(self.MatrixLog6(self.TransInv(T_actual)@T_instant)))).reshape(6,1)+self.kc@(self.se3ToVec(self.MatrixLog6(offset_error))).reshape(6,1)) + (np.eye(7)-JJT_inv@J)@ ((1-beta)*q_dot_constraints + beta*q_dot_mi)
                elif self.ref_frame == "space":
                    joint_states_dot_inst = JJT_inv @ (np.array(posedot).reshape(6,1)+ self.k_ @ (np.array(self.se3ToVec(self.MatrixLog6(self.TransInv(T_actual)@T_instant)))).reshape(6,1) +self.kc@self.se3ToVec(self.MatrixLog6(offset_error))) + (np.eye(7)-JJT_inv@J)@ ((1-beta)*q_dot_constraints + beta*q_dot_mi)
                else:
                    pose = np.concatenate((self.rot2eul(T_instant[:3,:3]), T_instant[:3,3]))
                    pose_a = np.concatenate((self.rot2eul(T_actual[:3,:3]), T_actual[:3,3]))
                    joint_states_dot_inst = JJT_inv @ (np.array(posedot).reshape(6,1)+ self.k_ @ (np.array(pose).reshape(6,1)-np.array(pose_a).reshape(6,1))) + self.kc@offset_error.reshape(6,1)+(np.eye(7)-JJT_inv@J)@ ((1-beta)*q_dot_constraints + beta*q_dot_mi)
                return joint_states_dot_inst
            case '6':
                if self.ref_frame == "body":
                    joint_states_dot_inst = JJT_inv @ (self.Adjoint(self.TransInv(T_actual)@T_instant)@np.array(posedot).reshape(6,1)+ self.k_ @ (np.array(self.se3ToVec(self.MatrixLog6(self.TransInv(T_actual)@T_instant)))).reshape(6,1)+self.kc@(self.se3ToVec(self.MatrixLog6(offset_error))).reshape(6,1)) + (np.eye(7)-JJT_inv@J)@ ((1-beta)*q_dot_constraints + beta*q_dot_mi)
                elif self.ref_frame == "space":
                    joint_states_dot_inst = JJT_inv @ (np.array(posedot).reshape(6,1)+ self.k_ @ (np.array(self.se3ToVec(self.MatrixLog6(self.TransInv(T_actual)@T_instant)))).reshape(6,1) +self.kc@self.se3ToVec(self.MatrixLog6(offset_error))) + (np.eye(7)-JJT_inv@J)@ ((1-beta)*q_dot_constraints + beta*q_dot_mi)
                else:
                    pose = np.concatenate((self.rot2eul(T_instant[:3,:3]), T_instant[:3,3]))
                    pose_a = np.concatenate((self.rot2eul(T_actual[:3,:3]), T_actual[:3,3]))
                    joint_states_dot_inst = JJT_inv @ (np.array(posedot).reshape(6,1)+ self.k_ @ (np.array(pose).reshape(6,1)-np.array(pose_a).reshape(6,1))) + self.kc@offset_error.reshape(6,1)+(np.eye(7)-JJT_inv@J)@ ((1-beta)*q_dot_constraints + beta*q_dot_mi)
                return joint_states_dot_inst
            case _:
                raise ValueError(f"Unknown controller type: {controller_switch}")
        
    def get_joints(self, t, traj_time, theta, T_init_l, T_final_l, T_init_r, T_final_r, fts_data, controller_switch='3', nullspace_motion='fullbody', traj_type="screw"):
        return self.joints_trajectory(t, traj_time, theta, T_init_l, T_final_l, T_init_r, T_final_r, controller_switch=controller_switch, nullspace_motion=nullspace_motion, traj_type=traj_type, fts_data=fts_data)
    
    def get_pose(self, t, theta, traj_time, T_init_l, T_final_l, T_init_r, T_final_r, traj_type="screw"):
        T_actual_l, T_actual_r = self.fk(theta=theta)
        pose_al = np.concatenate((self.rot2eul(T_actual_l[:3,:3]), T_actual_l[:3,3]))
        pose_ar = np.concatenate((self.rot2eul(T_actual_r[:3,:3]), T_actual_r[:3,3]))

        _, T_instant_l, _, _, T_instant_r, _ = self.cart_traj(t, traj_time, T_init_l, T_final_l, T_init_r, T_final_r, traj_type=traj_type)
        pose_dl = np.concatenate((self.rot2eul(T_instant_l[:3,:3]), T_instant_l[:3,3]))
        pose_dr = np.concatenate((self.rot2eul(T_instant_r[:3,:3]), T_instant_r[:3,3]))
        return np.concatenate((pose_al, pose_ar)), np.concatenate((pose_dl, pose_dr))
    
    def get_pose_error(self, t, theta, traj_time, T_init_l, T_final_l, T_init_r, T_final_r, traj_type="screw"):
        T_actual_l, T_actual_r = self.fk(theta=theta)
        _, T_instant_l, _, _, T_instant_r, _ = self.cart_traj(t, traj_time, T_init_l, T_final_l, T_init_r, T_final_r, traj_type=traj_type)
        eul_el = self.so3ToVec(T_actual_l[:3,:3].T@T_instant_l[:3,:3])
        eul_er = self.so3ToVec(T_actual_r[:3,:3].T@T_instant_r[:3,:3])

        position_error_l = T_actual_l[:3, -1]-T_instant_l[:3,-1]
        position_error_r = T_actual_r[:3, -1]-T_instant_r[:3,-1]
        return np.concatenate((eul_el, position_error_l)), np.concatenate((eul_er, position_error_r))
    
    def get_mi_params(self, t, traj_time, theta,nullspace_motion='blending'):
        Jl, Jr, JJT_inv_l, JJT_inv_r = self.jacobian(theta=theta[0:14], nullspace_motion=nullspace_motion)
        _, _, beta, omega = self.cal_q_dot_constraints(t=t, traj_time=traj_time, Jl_=Jl, Jr_=Jr, theta=theta, f=nullspace_motion)
        lamb = np.concatenate(([self.lambda_(J=Jl, lavda_max=self.lavda_max, alpha=self.alpha, blending=nullspace_motion)], [self.lambda_(J=Jr, lavda_max=self.lavda_max, alpha=self.alpha, blending=nullspace_motion)]))
        tbfr = np.array([[0,1,0,0],
                                 [-1,0,0,0],
                                 [0,0,1,0],
                                 [0,0,0,1]
                                 ])
        tbfl = np.array([[0,-1,0,0],
                            [-1,0,0,0],
                            [0,0,-1,0],
                            [0,0,0,1]
                            ])
        AJJL = Jl.T@self.Adjoint(tbfl) 
        AJJR = Jr.T@self.Adjoint(tbfr) 
        return np.vstack((beta, omega.reshape(2,1), lamb.reshape(2,1))), AJJL, AJJR
    def kp_kd_tunning(self):
        set_t = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1,   0.01, 0.009, 0.008, 0.007, 0.006, 0.005, 0.004])
        omega = 4.0/set_t
        kp = pow(omega,2)
        zeta = 1
        kd = 2*zeta*omega
        return kp, kd
    
    def admittance_control(self, fts_data,x_cmd, T_actual, T_instant, posedot, B=100*np.diag([1, 1, 1, 1, 1, 1]), K=50*np.diag([1, 1, 1, 1, 1, 1]), M=np.diag([5, 5, 5.0])):
        # Rot_ee_fts = np.array([[0,-1,0],[1,0,0],[0,0,1]])
        # fts_data_ee = np.concatenate((Rot_ee_fts@fts_data[0:3], Rot_ee_fts@fts_data[3:6]))
        #fts_data_ee = np.concatenate((fts_data[0:3], fts_data[3:6]))
        
        #X_dot_cmd = np.linalg.inv(B)@(fts_data.reshape(6,1))
        X_dot_cmd = np.linalg.inv(B)@(fts_data.reshape(6,1) - K@x_cmd.reshape(6,1))
        #X_dot_cmd = np.linalg.inv(B)@(fts_data.reshape(6,1) - K@(x_cmd-np.array(self.se3ToVec(self.MatrixLog6(self.TransInv(T_actual)@T_instant)))).reshape(6,1))
        
        #X_dot_cmd = np.linalg.inv(B)@(fts_data.reshape(6,1))+self.k_ @ ((np.array(self.se3ToVec(self.MatrixLog6(self.TransInv(T_actual)@T_instant)))).reshape(6,1)) + np.array(posedot).reshape(6,1) # - K@x_cmd)
        #X_dot_cmd = np.linalg.inv(B)@(fts_data.reshape(6,1)+self.k_ @ (np.concatenate((np.array([0,0,0]), T_instant[0:3, 3])).reshape(6,1)-x_cmd.reshape(6,1))) + np.array(posedot).reshape(6,1) 
        #print(f"==============admittance:{np.linalg.inv(B)@(fts_data.reshape(6,1)+K @ (np.array(self.se3ToVec(self.MatrixLog6(self.TransInv(T_actual)@T_instant)))).reshape(6,1))}")
        return X_dot_cmd

    def get_tau(self, theta, thetadot):
        g = np.array([0, 0, -9.8])
        Glist_l = np.array([self.G1_l, self.G2_l, self.G3_l, self.G4_l, self.G5_l, self.G6_l, self.G7_l])
        Mlist_l = np.array([self.M01_l, self.M12_l, self.M23_l, self.M34_l, self.M45_l, self.M56_l, self.M67_l, self.M78_l])

        Glist_r = np.array([self.G1_r, self.G2_r, self.G3_r, self.G4_r, self.G5_r, self.G6_r, self.G7_r])
        Mlist_r = np.array([self.M01_r, self.M12_r, self.M23_r, self.M34_r, self.M45_r, self.M56_r, self.M67_r, self.M78_r])
        tau = np.concatenate((self.GravityForces(theta[0:7], g, Mlist_l, Glist_l, self.screwlist_l),self.GravityForces(theta[7:14], g, Mlist_r, Glist_r, self.screwlist_r)))

        ### params tunning
        kp = np.array([[10,0,0,0,0,0,0],
                            [0,3000,0,0,0,0,0],
                            [0,0,300,0,0,0,0],
                            [0,0,0,4000,0,0,0],
                            [0,0,0,0,200,0,0],
                            [0,0,0,0,0,4000,0],
                            [0,0,0,0,0,0,100]])
        KP = np.vstack((np.hstack((kp, np.zeros((7,7)))), np.hstack((np.zeros((7,7)),kp))))
        #print(KP)
        kd = np.array([[2,0,0,0,0,0,0],
                            [0,40,0,0,0,0,0],
                            [0,0,10,0,0,0,0],
                            [0,0,0,40,0,0,0],
                            [0,0,0,0,4,0,0],
                            [0,0,0,0,0,40,0],
                            [0,0,0,0,0,0,0.10]])
        KD = np.vstack((np.hstack((kd, np.zeros((7,7)))), np.hstack((np.zeros((7,7)),kd))))
        #tau + KP@(np.array([0.0 for _ in range(14)])-np.array(theta[0:14])) + KD@(-np.array(thetadot[0:14]))
        """kp, kd = self.kp_kd_tunning()
        KP = kp@np.eye(14)
        KD = kd@np.eye(14)"""
        return tau + KP@(np.array([0.0 for _ in range(14)])-np.array(theta[0:14])) + KD@(-np.array(thetadot[0:14])) #tau + 1*(-np.array(thetadot[0:14]))
        
  
if __name__== "__main__":
    sampling_frequency = 100.0
    traj_type = "screw"
    ref_frame = "body"
    controller_switch = '0'
    planner_obj = TrajectoryGenerator(sampling_frequency=sampling_frequency, ref_frame=ref_frame, controller_switch=controller_switch, admittance=True)
    #print(f"tau:{planner_obj.get_tau([0.0 for _ in range(14)], [0.0 for _ in range(14)])}")
    #print(f"left:{planner_obj.screwlist_l},'\n' right: {planner_obj.screwlist_r}")
    fts_data = np.array([0.0 for _ in range(12)])
 
    
    l1,l2,l3,l4,l5=0.10555,0.176,0.3,0.32,0.2251
    T_init_r = np.array([[0, -1, 0, 0], 
                                 [0, 0, -1, -l1-l2-l3-l4-l5], 
                                 [1, 0, 0, 0], 
                                 [0, 0, 0, 1]])
    T_final_r = np.array([[0, -1, 0, 0], 
                                [-1, 0, 0, -l1-l2], 
                                [0, 0, -1, -l3-l4-l5], 
                                [0, 0, 0, 1]])
    # q = planner_obj.joints_trajectory(t=1, traj_time=1, theta = [0.0 for _ in range(16)], T_init_l=T_init_r, T_final_l = T_init_r, T_init_r= T_init_r, T_final_r= T_init_r, controller_switch=controller_switch, nullspace_motion="fullbody", traj_type="screw", fts_data=fts_data)
    # print(f"q:{q}")
    #a = planner_obj.admittance_control
    """Jl = np.eye(6,7)
    Jr = np.eye(6,7)
    t=0.1
    traj_time = 5.0

    #print(planner_obj.jacobian([0.0 for _ in range(14)]))
    ql, qmi, b = planner_obj.cal_q_dot_constraints(t=t, traj_time=traj_time, Jl_=Jl, Jr_=Jr, theta=[0.0 for _ in range(14)],f='blending')
    #print(f"ql:{ql}, qmi:{qmi}, b:{b}:, {b[0]}, {b[1]}")"""
   
