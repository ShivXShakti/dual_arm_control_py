from utilities import rot2eul, eul2rot, pose_to_htm

import numpy as np

l1,l2,l3,l4,l5=0.10555,0.176,0.3,0.32,0.2251   # 1.12665
T_1r = np.array([[0, 0.866, 0.5, l4+l5], 
                                 [0, -0.5, 0.866, -0.3], 
                                 [1, 0, 0, -l3], 
                                 [0, 0, 0, 1]])

#T = pose_to_htm()
eul = rot2eul(T_1r[:3,:3], degrees=True)
rot = eul2rot(eul, degrees=True)
htm = pose_to_htm([1,2,3,90,0,90])
print(f"euler: {eul} \n {htm}")