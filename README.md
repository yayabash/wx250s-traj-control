# wx250s_traj_control

MuJoCo-based trajectory control for the Interbotix WX250s arm. It combines quintic position interpolation, SLERP orientation interpolation, inverse kinematics, and model-based torque control.

## Contents

- `mj_wx250s_traj_control_cart.py`: main simulation and controller entry point
- `scene_mocap.xml` and `wx250s_mocap.xml`: MuJoCo model and scene definitions
- `forward_kinematics.py`, `inverse_kinematics.py`, `TMT.py`, `RNEA.py`, `jac_com.py`: kinematics and dynamics helpers
- `lerp.py`, `lerp_scaling.py`, `slerp.py`, `slerp_scaling.py`, `quintic_interp.py`: interpolation utilities
- `utility.py`: rotation and quaternion helpers
- `assets/`: robot meshes and textures
- `results/`: generated plots and outputs

<img src="results/demo.gif" alt="" />

## Requirements

- Python 3
- `mujoco`
- `glfw`
- `numpy`
- `scipy`
- `matplotlib`
