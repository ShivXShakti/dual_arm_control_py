import numpy as np
from scipy.spatial.transform import Rotation as R
import csv
import os

def pose_to_htm(pose, seq='XYZ', degrees = True):
    """
    Convert 6-DOF pose to 4x4 homogeneous transformation matrix.
    :param x, y, z: translation in meters
    :param alpha, beta, gamma: rotation in radians (Euler XYZ)
    :return: 4x4 numpy array (homogeneous transformation matrix)
    """
    x, y, z, alpha, beta, gamma = pose
    
    rotation_matrix = R.from_euler(seq, [alpha, beta, gamma], degrees=degrees).as_matrix()
    T = np.eye(4)
    T[:3, :3] = rotation_matrix
    T[:3, 3] = [x, y, z]
    return T

def eul2rot(euler_angles, seq='XYZ', degrees = False):
    alpha, beta, gamma = euler_angles
    
    rotation_matrix = R.from_euler(seq, [alpha, beta, gamma], degrees=degrees).as_matrix()
    return rotation_matrix
def rot2eul(rot_matrix, seq='XYZ', degrees = False):
        """
        Convert rotation matrix to Euler angles.
        Uses scipy's spatial transform for high efficiency.
        """
        rotation = R.from_matrix(rot_matrix)
        eul = rotation.as_euler(seq, degrees=degrees)
        return eul 


def htm_difference(T1, T2, pos_tol=1e-3, rot_tol_deg=1.0):
    """
    Compare two homogeneous transformation matrices.
    
    Args:
        T1, T2: 4x4 numpy arrays (HTMs)
        pos_tol: allowable position difference (meters)
        rot_tol_deg: allowable orientation difference (degrees)
    
    Returns:
        changed (bool): True if difference exceeds tolerance
        position_error (float): Euclidean distance
        rotation_error_deg (float): Angle difference in degrees
    """
    # Extract translations
    p1 = T1[:3, 3]
    p2 = T2[:3, 3]
    position_error = np.linalg.norm(p1 - p2)

    # Extract rotations
    R1 = T1[:3, :3]
    R2 = T2[:3, :3]

    # Relative rotation matrix
    R_diff = R1.T @ R2
    angle_error_rad = np.arccos(np.clip((np.trace(R_diff) - 1) / 2, -1.0, 1.0))
    rotation_error_deg = np.rad2deg(angle_error_rad)

    # Decision
    changed = position_error > pos_tol or rotation_error_deg > rot_tol_deg

    return changed, position_error, rotation_error_deg
from datetime import datetime
import time
def create_csv(folder_path, data):
    os.makedirs(folder_path, exist_ok=True)
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    file_name = f"{data}_{timestamp}.csv"
    full_path = os.path.join(folder_path, file_name)
    if not os.path.exists(full_path):
            with open(full_path, mode='w', newline='') as file:
                writer = csv.writer(file)
                #writer.writerow(['{data}_{}'.format(i) for i in range(14)])
    else:
         print(f"File already exists:{full_path}")
    return full_path

"""T1 = pose_to_htm([0.1, 0.2, 0.3, 30, 45, 60])
T2 = pose_to_htm([0.101, 0.199, 0.301, 30.5, 45.5, 60.2])

changed, pos_err, rot_err = htm_difference(T1, T2, pos_tol=1e-3, rot_tol_deg=1.0)

if changed:
    print(f"Target has changed! Position error: {pos_err:.4f} m, Rotation error: {rot_err:.2f}°")
else:
    print("Target unchanged within tolerance.")"""


