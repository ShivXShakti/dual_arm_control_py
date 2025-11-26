import numpy as np
from scipy.spatial.transform import Rotation as R

l1, l2, l3 = 0.5, 0.3, 0.2  # example values
T = np.array([[0, 0.7071, 0.7071, 0.4],
              [0, -0.7071, 0.7071, -l1-l2],
              [1, 0, 0, -l3],
              [0, 0, 0, 1]])

R_mat = T[:3,:3]
r = R.from_matrix(R_mat)
quat = r.as_quat()  # returns [x, y, z, w]
print(quat)
