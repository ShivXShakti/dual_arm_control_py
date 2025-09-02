# dual_arm_control_py
##  Elbow Null motion example 
```bash
ros2 launch dual_arm_control_py null_motion.launch.py
```
## Assembly operation example 
```bash
ros2 launch dual_arm_control_py assembly.launch.py
```
## Pick and place operation example 
```bash
ros2 launch dual_arm_control_py pick_place.launch.py
```
## Pause and play current operation example 
```bash
ros2 launch dual_arm_control_py pause_play.launch.py pause:=False
```
## Trajectory Planner
- `traj_type`:  
  `"screw"`  
  `"linear"`

- `ref_frame`:  
  `"body"`  
  `"space"`

- `controller_switch`:  
  `'0'`: Open loop controller  
  `'1'`: Open loop controller with joint limit constraints  
  `'2'`: Closed loop controller  
  `'3'`: Closed loop controller with joint limit constraints  
  `'4'`: Closed loop controller with offset error correction  

```bash
    sampling_frequency=100
    dh_l=[0.10555,0.176,0.3,0.32,0.2251+0.106]
    traj_type = "screw"
    ref_frame = "body"
    controller_switch='3'
    max_joints_limit=np.array([3.14,1.56,3.141,2.446,3.141,1.306,6.28,3.14,1.56,3.141,2.446,3.141,1.306,6.28]), 
    min_joints_limit = np.array([-3.141,-1.56,-3.141,-1.365,-3.141,-1.306,-6.28,-3.141,-1.56,-3.141,-1.365,-3.141,-1.306,-6.28])
    
    obj = TrajectoryGenerator(sampling_frequency=sampling_frequency, dh_l=dh_l, traj_type=traj_type, ref_frame=ref_frame, controller_switch=controller_switch)
    
    l1,l2,l3,l4,l5=0.10555,0.176,0.3,0.32,0.2251
    T_init_r = np.array([[0, -1, 0, 0], 
                                 [0, 0, -1, -l1-l2-l3-l4-l5], 
                                 [1, 0, 0, 0], 
                                 [0, 0, 0, 1]])
    T_final_r = np.array([[0, -1, 0, 0], 
                                [-1, 0, 0, -l1-l2], 
                                [0, 0, -1, -l3-l4-l5], 
                                [0, 0, 0, 1]])
    T_init_l=T_init_r
    T_final_l = T_final_r
    t = 0.01
    traj_time = 1.2 
    theta = [0.0 for _ in range(14)]

    joints = obj.get_joints(t, traj_time, theta, T_init_l, T_final_l, T_init_r, T_final_r, controller_switch='3')
```
## Config params
planner_config.yaml
```bash
position_commander:
  ros__parameters:
    sampling_frequency: 100.0
    traj_typ: "screw"
    ref_frame: "body"
    controller_switch: '3'
    use_fake_hardware: true
    desired_js_save_path: "/home/cstar/Documents/dual_arm_ws/src/dual_arm_control_py/data/"
    desired_js_save_f: false
    desired_js_file: 'exp0'
```
-`use_fake_hardware`:  
  `True`: Initializes planning param for gazebo simulation  
  `False`: Initializes planning params for real hardware  
- `desired_js_save_f`:
  `True`: Saves csv file of desired joint values  
  `False`: Doesn't save
- `desired_js_save_path`: Path to directory  
- `desired_js_file`: File name
## Basic usage
```bash
ros2 launch dual_arm_control_py bottle_insert_offset.launch.py
```
