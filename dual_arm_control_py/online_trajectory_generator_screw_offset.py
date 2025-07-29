import numpy as np
from scipy.linalg import logm, expm
import time
import sys
from scipy.spatial.transform import Rotation as R
#from python_pkg.jacobian import compute_jacobian
import logging
logging.basicConfig(level=logging.WARNING)
import pandas as pd



class TrajectoryGenerator():
    def __init__(self, sampling_frequency=100, dh_l=[0.10555,0.176,0.3,0.32,0.2251+0.106], controller = True, null_space = True, traj_type = "screw", ref_frame = "body",
                max_joints_limit=np.array([3.14,1.56,3.141,2.446,3.141,1.306,6.28,3.14,1.56,3.141,2.446,3.141,1.306,6.28]), 
                min_joints_limit = np.array([-3.141,-1.56,-3.141,-1.365,-3.141,-1.306,-6.28,-3.141,-1.56,-3.141,-1.365,-3.141,-1.306,-6.28])):
        #------------------------------------------------------------
        #--------------------- DO NOT MODIFY ------------------------
        self.dh_l = dh_l
        l1,l2,l3,l4,l5 = self.dh_l
        self.traj_type = traj_type
        self.ref_frame = ref_frame
        #-------- null space constraints----------
        self.max_joints_limit = max_joints_limit
        self.min_joints_limit = min_joints_limit
        self.mean_joints_limit = (self.max_joints_limit + self.min_joints_limit)/2
        self.max_min_dif_sq = (self.max_joints_limit-self.min_joints_limit)**2
        #------- trajectory execution flags -------
        self.grip_reach_f = False
        self.put_reach_f = False
        self.completion_f = False
        #-------- click ----------
        self.joint_states = None #[3.14, -1.5699755717780695, 1.57,-1.569931101434043, -1.57, 1.57]
        self.posedot = None
        self.pose = None
        self.pose_a = None
        self.joint_states_prev = None #[3.14,-1.5699755717780695, 1.57,-1.569931101434043, -1.57, 1.57]
        self.joint_angles_both = None
        self.T_prev = None
        self.prev_position = None
        self.prev_euler = None
        # -------screw parameters---------
        self.constructor_init(l1,l2,l3,l4,l5,ref_frame=self.ref_frame)
        #-----------------------------------------------------------------------
        #-----------------------------------------------------------------------
        # ------modify accordingly-------
        self.k_ = np.array([[2.56e-4,0,0,0,0,0],
                            [0,0.0004,0,0,0,0],
                            [0,0,7.11e-4,0,0,0],
                            [0,0,0,64e-4,0,0],
                            [0,0,0,0,64e-4,0],
                            [0,0,0,0,0,64e-4]])
        """self.k_ = np.array([[0.002,0,0,0,0,0],
                            [0,0.004,0,0,0,0],
                            [0,0,0.0178,0,0,0],
                            [0,0,0,1.777,0,0],
                            [0,0,0,0,1.777,0],
                            [0,0,0,0,0,1.777]])"""
        self.null_space = null_space
        self.controller = controller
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
    
    def cart_traj(self, t, traj_time, T_init_l, T_final_l, T_init_r, T_final_r):
            s = 10*(t/traj_time)**3-15*(t/traj_time)**4+6*(t/traj_time)**5
            if self.traj_type == "screw":
                T_instant_l = T_init_l @ self.MatrixExp6(self.MatrixLog6(self.TransInv(T_init_l) @ T_final_l) * s)
                T_instant_r = T_init_r @ self.MatrixExp6(self.MatrixLog6(self.TransInv(T_init_r) @ T_final_r) * s)
            else:
                R_init_l = T_init_l[:3, :3]
                R_final_l = T_final_l[:3, :3]
                position_init_l = T_init_l[:3, 3]
                position_final_l = T_final_l[:3, 3]
                position_instant_l = position_init_l + s * (position_final_l - position_init_l)
                R_instant_l = R_init_l @ self.MatrixExp3(self.MatrixLog3(R_init_l.T @ R_final_l) * s)
                T_instant_l = self.RpToTrans(R_instant_l, position_instant_l)

                R_init_r = T_init_r[:3, :3]
                R_final_r = T_final_r[:3, :3]
                position_init_r = T_init_r[:3, 3]
                position_final_r = T_final_r[:3, 3]
                position_instant_r = position_init_r + s * (position_final_r - position_init_r)
                R_instant_r = R_init_r @ self.MatrixExp3(self.MatrixLog3(R_init_r.T @ R_final_r) * s)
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
                twist_l = self.TransInv(T_instant_l)@T_instant_dot_l
            else:
                twist = T_instant_dot@self.TransInv(T_instant)
            posedot = self.se3ToVec(twist)
            return position_instant, T_instant, posedot
    ### ======================== main generator ======================
    def joints_trajectory(self, t, traj_time, theta, T_init_l, T_final_l, T_init_r, T_final_r):
        if t>traj_time:
            t = traj_time
            if not self.completion_f:
                #print(f"---- left:{leftarm_f}, right:{rightarm_f} arm trajectory execution complete in {traj_time}.----")
                self.completion_f = True
            return self.joint_states_prev
        
        _, T_instant_l, posedot_l = self.cart_traj(t, traj_time, T_init_l, T_final_l)
        _, T_instant_r, posedot_r = self.cart_traj(t, traj_time, T_init_r, T_final_r)
        
         
        #---------- Null space condition----------
        q_dot_constraints = (self.mean_joints_limit.reshape(14,1)-np.array(theta).reshape(14,1))/self.max_min_dif_sq.reshape(14,1)

        if leftarm_f:
            q_dot_constraints=q_dot_constraints[0:7]
            theta = theta[0:7]
            if self.ref_frame == "body":
                J = self.JacobianBody(self.screwlist_l, theta) # 6x7
                T_actual = self.FKinBody(self.M_el, self.screwlist_l, theta)  # [position, orientation]
            else:
                J = self.JacobianSpace(self.screwlist_l, theta)
                T_actual = self.FKinSpace(self.M_el, self.screwlist_l, theta)  # [position, orientation]
            if T_actual is None:
                logging.warning("Either didn't receive joint states or error in FK calculation->pose_actual:None")
                return
        elif rightarm_f:
            theta = theta[7:14]
            q_dot_constraints=q_dot_constraints[7:14]
            if self.ref_frame == "body":
                J = self.JacobianBody(self.screwlist_r, theta) # 6x7
                T_actual = self.FKinBody(self.M_er, self.screwlist_r, theta)  # [position, orientation]
            else:
                J = self.JacobianSpace(self.screwlist_r, theta)
                T_actual = self.FKinSpace(self.M_er, self.screwlist_r, theta)  # [position, orientation]
            
            if T_actual is None:
                logging.warning("Either didn't receive joint states or error in FK calculation->pose_actual:None")
                return
        else:
            logging.warning("Please mention leftarm_f or rightarm_f->rightarm_f:False/True")
            return
        JJT = J.T @ J    ## 7x7
        JJT_ = JJT + 0.001*np.eye(7)
        if np.linalg.det(JJT_) != 0:
            JJT_inv = np.linalg.inv(JJT_) @ J.T
        else:
            JJT_inv = np.linalg.pinv(JJT_) @ J.T 

        if self.ref_frame == "body":
            if self.controller and self.null_space:
                joint_states_dot_inst = JJT_inv @ (self.Adjoint(self.TransInv(T_actual)@T_instant)@np.array(posedot).reshape(6,1)+ self.k_ @ (np.array(self.se3ToVec(self.MatrixLog6(self.TransInv(T_actual)@T_instant)))).reshape(6,1)) + (np.eye(7)-JJT_inv@J)@ q_dot_constraints
            elif self.null_space:
                joint_states_dot_inst = JJT_inv @ (self.Adjoint(self.TransInv(T_actual)@T_instant)@np.array(posedot).reshape(6,1))+ (np.eye(7)-JJT_inv@J)@ q_dot_constraints
            elif self.controller:
                joint_states_dot_inst = JJT_inv @ (self.Adjoint(self.TransInv(T_actual)@T_instant)@np.array(posedot).reshape(6,1)+ self.k_ @ (self.se3ToVec(self.MatrixLog6(self.TransInv(T_actual)@T_instant))))
            else:
                joint_states_dot_inst = JJT_inv @ (self.Adjoint(self.TransInv(T_actual)@T_instant)@np.array(posedot).reshape(6,1))
        else:
            if self.controller and self.null_space:
                joint_states_dot_inst = JJT_inv @ (np.array(posedot).reshape(6,1)+ self.k_ @ (np.array(self.se3ToVec(self.MatrixLog6(self.TransInv(T_actual)@T_instant)))).reshape(6,1)) + (np.eye(7)-JJT_inv@J)@ q_dot_constraints
            elif self.null_space:
                joint_states_dot_inst = JJT_inv @ (np.array(posedot).reshape(6,1))+ (np.eye(7)-JJT_inv@J)@ q_dot_constraints
            elif self.controller:
                joint_states_dot_inst = JJT_inv @ (np.array(posedot).reshape(6,1)+ self.k_ @ (self.se3ToVec(self.MatrixLog6(self.TransInv(T_actual)@T_instant))))
            else:
                joint_states_dot_inst = JJT_inv @ (np.array(posedot).reshape(6,1))
        
        if self.joint_states_prev is None:
            self.joint_states_prev = theta
        joint_states_desired = self.integrate_joint_positions(np.array(joint_states_dot_inst).flatten(), self.joint_states_prev, 1/self.sampling_frequency)
        self.joint_states_prev = joint_states_desired
        if t==0:
            print(f"-------------Executing trajectory-------------------")
            print(f"left:{leftarm_f}, right:{rightarm_f} arm final transformation:=> {T_final}")
        if not leftarm_f and not rightarm_f:
            joint_states_desired=np.array([0.0 for _ in range(7)])
        return joint_states_desired
        
    def get_joints(self, t, traj_time, theta, T_init, T_final, leftarm_f, rightarm_f):
        return self.joints_trajectory(t, traj_time, theta, T_init, T_final, leftarm_f, rightarm_f)
    
    def get_fk_ee_pose(self, M, screwlist, theta):
        T = self.FKinSpace(M, screwlist, theta)
        angles = self.rot2eul(T[:3,:3])
        position = T[:3,3]
        return np.concatenate((position, angles))
    def get_desired_ee_pose(self, t, traj_time, T_init, T_final):
        if t>=traj_time:
            t = traj_time
        R_init = T_init[:3, :3]
        R_final = T_final[:3, :3]
        position_init = T_init[:3, 3]
        position_final = T_final[:3, 3]
        s = 10*(t/traj_time)**3-15*(t/traj_time)**4+6*(t/traj_time)**5
        position_instant = position_init + s * (position_final - position_init)
        R_instant = R_init @ self.MatrixExp3(self.MatrixLog3(R_init.T @ R_final) * s)
        eulur = self.rot2eul(R_instant)
        return np.concatenate((position_instant, eulur))

    
if __name__== "__main__":
    obj = TrajectoryGenerator()
    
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
    print(f"main output: {np.concatenate((obj.get_joints(0.01, 10, [0,0,0,0,0,0,0,np.pi, np.pi/2, np.pi/3, np.pi/4, np.pi/5, np.pi/6, np.pi/7], obj.dh_l, T_init_r, T_final_r,leftarm_f=True, rightarm_f=False), obj.get_joints(0.01, 10, [0,0,0,0,0,0,0,np.pi, np.pi/2, np.pi/3, np.pi/4, np.pi/5, np.pi/6, np.pi/7], obj.dh_l, T_init_r, T_final_r,leftarm_f=False, rightarm_f=True)))}")
   
