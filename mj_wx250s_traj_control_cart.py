import mujoco as mj
from mujoco.glfw import glfw
import numpy as np
import os
import matplotlib.pyplot as plt
import utility as ram
from scipy.optimize import fsolve
from quintic_interp import quintic_interp
from slerp import slerp
from inverse_kinematics import inverse_kinematics
from TMT import TMT
from RNEA import RNEA


xml_path = '/scene_mocap.xml' #xml file (assumes this is in the same folder as this file)
#xml_path = '../../mj_models/trossen_wx250s/scene_mocap.xml' #xml file (assumes this is in the same folder as this file)

simend = 100 #simulation time
print_camera_config = 0 #set to 1 to print camera config
                        #this is useful for initializing view of the model)

# For callback functions
button_left = False
button_middle = False
button_right = False
lastx = 0
lasty = 0

flag_inset_cam = 1;
class InsetCamera:
    def __init__(self, size=300,azimuth=0, elevation=90, distance=1, lookat=None):
        self.size = size
        self.azimuth = azimuth
        self.elevation = elevation
        self.distance = distance
        self.lookat = np.array(lookat if lookat is not None else [0, 0, 0])

def init_controller(model,data):
    #initialize the controller here. This function is called once, in the beginning
    pass
# --- BLOCK 1: Global Reference Tracking Registers ---
q_ref = np.zeros(6)
qvel_ref = np.zeros(6)
qddot_ref = np.zeros(6)

# --- BLOCK 2: Logged Histories for Final Plots ---
time_hist = []
q_act_hist = []
q_ref_hist = []
qvel_act_hist = []
qvel_ref_hist = []


def controller(model, data):
    global q_ref, qvel_ref, qddot_ref
    global key_ctrl
    
    # 0) Get current state feedback (First 6 joints of the arm)
    q_act = data.qpos[:6].copy()
    qv_act = data.qvel[:6].copy()

    # 1) Compute Rigidbody Dynamics Matrices
    M_py = TMT(q_act) 
    # RNEA returns a combined Coriolis and Gravity vector
    _, _, CG_py, _ = RNEA(q_act, qv_act, 0) 
    
    # Ensure it's treated as a flat 1D vector for matrix addition
    CG_py = CG_py.flatten()

    # 2) Feedforward Torque Component (Based on reference curves)
    tau_ff = M_py @ qddot_ref + CG_py

    # 3) Feedback Torque Component (PD law correcting deviations)
    # Using element-wise multiplication on the isolated 6-DOF arm arrays
    tau_fb = 600 * (q_ref - q_act) + 10 * (qvel_ref - qv_act)

    # 4) Combine Control Signals (Feedforward + Feedback)
    ctrl_arm = tau_ff + tau_fb
    
    # 5) Map precisely onto Actuator Lines
    data.ctrl[:6] = ctrl_arm.flatten()  # Actuate the arm joints
    data.ctrl[6] = key_ctrl[6]          # Keep the gripper at its default target

def keyboard(window, key, scancode, act, mods):
    if act == glfw.PRESS and key == glfw.KEY_BACKSPACE:
        mj.mj_resetData(model, data)
        mj.mj_forward(model, data)

def mouse_button(window, button, act, mods):
    # update button state
    global button_left
    global button_middle
    global button_right

    button_left = (glfw.get_mouse_button(
        window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS)
    button_middle = (glfw.get_mouse_button(
        window, glfw.MOUSE_BUTTON_MIDDLE) == glfw.PRESS)
    button_right = (glfw.get_mouse_button(
        window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS)

    # update mouse position
    glfw.get_cursor_pos(window)

def mouse_move(window, xpos, ypos):
    # compute mouse displacement, save
    global lastx
    global lasty
    global button_left
    global button_middle
    global button_right

    dx = xpos - lastx
    dy = ypos - lasty
    lastx = xpos
    lasty = ypos

    # no buttons down: nothing to do
    if (not button_left) and (not button_middle) and (not button_right):
        return

    # get current window size
    width, height = glfw.get_window_size(window)

    # get shift key state
    PRESS_LEFT_SHIFT = glfw.get_key(
        window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
    PRESS_RIGHT_SHIFT = glfw.get_key(
        window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
    mod_shift = (PRESS_LEFT_SHIFT or PRESS_RIGHT_SHIFT)

    # determine action based on mouse button
    if button_right:
        if mod_shift:
            action = mj.mjtMouse.mjMOUSE_MOVE_H
        else:
            action = mj.mjtMouse.mjMOUSE_MOVE_V
    elif button_left:
        if mod_shift:
            action = mj.mjtMouse.mjMOUSE_ROTATE_H
        else:
            action = mj.mjtMouse.mjMOUSE_ROTATE_V
    else:
        action = mj.mjtMouse.mjMOUSE_ZOOM

    mj.mjv_moveCamera(model, action, dx/height,
                      dy/height, scene, cam)

def scroll(window, xoffset, yoffset):
    action = mj.mjtMouse.mjMOUSE_ZOOM
    mj.mjv_moveCamera(model, action, 0.0, -0.05 *
                      yoffset, scene, cam)

#get the full path
dirname = os.path.dirname(__file__)
abspath = os.path.join(dirname + "/" + xml_path)
xml_path = abspath

# MuJoCo data structures
model = mj.MjModel.from_xml_path(xml_path)  # MuJoCo model
data = mj.MjData(model)                # MuJoCo data
cam = mj.MjvCamera()                        # Abstract camera
opt = mj.MjvOption()                        # visualization options

# Init GLFW, create window, make OpenGL context current, request v-sync
glfw.init()
window = glfw.create_window(1200, 900, "Demo", None, None)
glfw.make_context_current(window)
glfw.swap_interval(1)

# initialize visualization data structures
mj.mjv_defaultCamera(cam)
mj.mjv_defaultOption(opt)
scene = mj.MjvScene(model, maxgeom=10000)
context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150.value)

# install GLFW mouse and keyboard callbacks
glfw.set_key_callback(window, keyboard)
glfw.set_cursor_pos_callback(window, mouse_move)
glfw.set_mouse_button_callback(window, mouse_button)
glfw.set_scroll_callback(window, scroll)

# Example on how to set camera configuration
# cam.azimuth = 90
# cam.elevation = -45
# cam.distance = 2
# cam.lookat = np.array([0.0, 0.0, 0])
##cam.azimuth = -177.53169145640405 ; cam.elevation = -27.265917875071533 ; cam.distance =  1.2369838995651359
#cam.lookat =np.array([ 0.0 , 0.1 , 0.1 ])
cam.azimuth = 171.04537153187712 ; cam.elevation = -22.225781156321535 ; cam.distance =  1.2369838995651359
cam.lookat =np.array([ 0.0 , 0.1 , 0.1 ])

#a) initialize inset_cameras
inset_cameras = []
#inset_cameras.append(InsetCamera())  # Default values (side view) az=0, el=+/-90, top view
inset_cameras.append(InsetCamera(azimuth=0, elevation=-90, distance=1.25,lookat=[0.25,-0.1, 0]))  # side view (looking at -y) has el=0
#inset_cameras.append(InsetCamera(azimuth=-90, elevation=0, distance=1.25, lookat=[0.3, 0, 0.3]))  # side view (looking at -x) has el=0
#inset_cameras.append(InsetCamera(azimuth=225, elevation=45, distance=1.5, lookat=[0, 0, 0]))  # perspective

inset_cameras[0].size = 400
#inset_cameras[1].size = 300
# inset_cameras[2].size = 400
# inset_cameras[3].size = 300

if (flag_inset_cam==1):
    # Create MjvCamera instances for each inset camera
    inset_mjv_cams = [mj.MjvCamera() for _ in range(len(inset_cameras))]

    # Initialize and configure each inset camera using values from `InsetCamera` instances
    for i, (mjv_cam, inset_cam) in enumerate(zip(inset_mjv_cams, inset_cameras)):
        mj.mjv_defaultCamera(mjv_cam)
        mjv_cam.azimuth = inset_cam.azimuth
        mjv_cam.elevation = inset_cam.elevation
        mjv_cam.distance = inset_cam.distance
        mjv_cam.lookat = inset_cam.lookat


#initialize the controller
init_controller(model,data)

#set the controller
mj.set_mjcb_control(controller)

# # 1) End-effector site
site_id = model.site("attachment_site").id
#
# # 2) Name of bodies we wish to apply gravity compensation to.
# #we have not included the body called "base"
body_names = [
"wx250s/shoulder_link",
"wx250s/upper_arm_link",
"wx250s/upper_forearm_link",
"wx250s/lower_forearm_link",
"wx250s/wrist_link",
"wx250s/gripper_link",
"wx250s/left_finger_link",
"wx250s/right_finger_link"
]
body_ids = [model.body(name).id for name in body_names]
# #print(body_ids)
#model.body_gravcomp[body_ids] = 1.0
#
# # 3) Joint / actuators have the same names
joint_names = [
"waist" ,
"shoulder",
"elbow",
"forearm_roll",
"wrist_angle",
"wrist_rotate",
"left_finger",
"right_finger"
]
#
# #4) Joint ids
joint_ids = np.array([model.joint(name).id for name in joint_names])
#

actuator_names = [
"waist" ,
"shoulder",
"elbow",
"forearm_roll",
"wrist_angle",
"wrist_rotate",
"gripper",
]
# # 5) Note that actuator names are the same as joint names in this case.
actuator_ids = np.array([model.actuator(name).id for name in actuator_names])
#
# # 6) Initial joint configuration saved as a keyframe in the XML file.
key_id = model.key("home").id
key_qpos = model.key_qpos[key_id]  #Access qpos
key_ctrl = model.key_ctrl[key_id] #Access ctrl

#7) mocap id
#get the mocap id of reference
mocap_id = model.body("reference").mocapid[0]
# #mocap_pos = data.mocap_pos[mocap_id]


#guess for IK (feel free to change)
q = np.array([0, 0, 0, 0, 0, 0]);

#reference (start)
x0_ref = 0.4; y0_ref = 0.25; z0_ref = 0.02;
X0_ref = np.array([x0_ref,y0_ref,z0_ref])
# euler0 = np.array([0,0,0])
# # quat0 = ram.euler2quat(euler0)

#HINT1: You need to specifiy final and intermediate (if needed) points for the interpolation
#e.g Xf_ref, quatf etc.

# x0_ref = 0.2; y0_ref = 0.25; z0_ref = 0.02;
# X0_ref = np.array([x0_ref,y0_ref,z0_ref])

xvia_ref = 0.3; yvia_ref = 0; zvia_ref = 0.4;
Xvia_ref = np.array([xvia_ref, yvia_ref, zvia_ref]) 

xf_ref = 0.4; yf_ref = -0.2; zf_ref = 0.325;
Xf_ref = np.array([xf_ref, yf_ref, zf_ref])  

quat0 = np.array([1.0, 0.0, 0.0, 0.0])
quat_via = np.array([1.0, 0.0, 0.0, 0.0])

# Final orientation waypoint.
# Keep quaternions normalized. If the numbers change, use a valid unit
# quaternion in [w, x, y, z] order.
quat_f = np.array([1.0, 0.0, 0.0, -1.0])
quat_f = quat_f / np.linalg.norm(quat_f)

t0, t_via, tf = 2, 5, 8

# Initialize solver variables from the home keyframe so IK starts from a
# valid nearby joint configuration.
q = key_qpos[:6].copy() 
q_ref_prev = q.copy()
qvel_ref_prev = np.zeros(6)
first_ref_update = True

# Start from the saved home pose so the dynamic controller begins from the
# same physical state as the kinematic reference.
data.qpos[:len(key_qpos)] = key_qpos.copy()
data.qvel[:] = 0
data.ctrl[:len(key_ctrl)] = key_ctrl.copy()
mj.mj_forward(model, data)



while not glfw.window_should_close(window):
    time_prev = data.time

    while (data.time - time_prev < 1.0/60.0):
        # 1) Trajectory Generation Logic
        if data.time < t0:
            pos, vel, acc = X0_ref, np.zeros(3), np.zeros(3)
            quat = quat0
        if data.time < t_via:
            pos, vel, acc = quintic_interp(data.time, t0, t_via, X0_ref, Xvia_ref)
            quat, _, _ = slerp(data.time, t0, t_via, quat0, quat_via)
        elif data.time < tf:
            pos, vel, acc = quintic_interp(data.time, t_via, tf, Xvia_ref, Xf_ref)
            quat, _, _ = slerp(data.time, t_via, tf, quat_via, quat_f)
        else:
            pos, vel, acc = Xf_ref, np.zeros(3), np.zeros(3)
            quat = quat_f

        # 2) Apply to Mocap
        data.mocap_pos[0] = pos
        data.mocap_quat[0] = quat

        for i in range(0,4):
            data.mocap_quat[mocap_id,i] = quat[i];
            if (i<3):
                data.mocap_pos[mocap_id,i] = pos[i];

        #HINT3: Set the joint position (q) using inverse_kinematics
        #euler = ram.quat2euler(quat)
        #X_ref = np.array([pos[0],pos[1],pos[2],euler[0],euler[1],euler[2]])
        #q,info,ier,msg = fsolve(inverse_kinematics,q,args=(X_ref),full_output=True)
        X_ref_ik = np.concatenate((pos, quat))
        q_candidate, info, ier, msg = fsolve(inverse_kinematics, q, args=(X_ref_ik,), full_output=True)

        if ier == 1 and np.all(np.isfinite(q_candidate)):
            # Update the reference for the controller
            if first_ref_update:
                q_ref = q_candidate.copy()
                q = q_candidate.copy()
                qvel_ref = np.zeros(6)
                qddot_ref = np.zeros(6)
                first_ref_update = False
            else:
                q_ref_prev = q_ref.copy()
                qvel_ref_prev = qvel_ref.copy()

                q_ref = q_candidate.copy() # THIS is what the controller uses
                q = q_candidate.copy()     # Guess for next fsolve

                # Calculate numerical derivatives for the Feedforward part of HW10
                qvel_ref = (q_ref - q_ref_prev) / model.opt.timestep
                qddot_ref = (qvel_ref - qvel_ref_prev) / model.opt.timestep

        # MuJoCo calls the registered control callback during mj_step.
        mj.mj_step(model, data)

        # Log the states after the step so the plots align with simulation time.
        time_hist.append(data.time)
        q_act_hist.append(data.qpos[:6].copy())
        q_ref_hist.append(q_ref.copy())
        qvel_act_hist.append(data.qvel[:6].copy())
        qvel_ref_hist.append(qvel_ref.copy())


    if (data.time>=simend):
        break;

    # get framebuffer viewport
    viewport_width, viewport_height = glfw.get_framebuffer_size(
        window)
    viewport = mj.MjrRect(0, 0, viewport_width, viewport_height)

    #print camera configuration (help to initialize the view)
    if (print_camera_config==1):
        print('cam.azimuth =',cam.azimuth,';','cam.elevation =',cam.elevation,';','cam.distance = ',cam.distance)
        print('cam.lookat =np.array([',cam.lookat[0],',',cam.lookat[1],',',cam.lookat[2],'])')
        print('inset_cameras.append(InsetCamera(azimuth=',cam.azimuth,',elevation=',cam.elevation,\
               ',distance=',cam.distance,',lookat=[',cam.lookat[0],',',cam.lookat[1],',',cam.lookat[2],'])')

    # Update scene and render
    mj.mjv_updateScene(model, data, opt, None, cam,
                       mj.mjtCatBit.mjCAT_ALL.value, scene)
    mj.mjr_render(viewport, scene, context)

    #b) show the cameras in the display
    if (flag_inset_cam==1):
        for i, mjv_cam in enumerate(inset_mjv_cams):

            if i == 3:  # Top Left
                inset_x = 10
                inset_y = viewport_height - inset_cameras[i].size - 10
            elif i == 2:  # Bottom Left
                inset_x = 10
                inset_y = 10
            elif i == 1:  # Bottom Right
                inset_x = viewport_width - inset_cameras[i].size - 10
                inset_y = 10
            else:  # Default to Top Right
                inset_x = viewport_width - inset_cameras[i].size - 10
                inset_y = viewport_height - inset_cameras[i].size - 10

            # Define inset viewport
            inset_viewport = mj.MjrRect(inset_x, inset_y, inset_cameras[i].size, inset_cameras[i].size)

            # Update scene for the inset camera
            mj.mjv_updateScene(model, data, opt, None, mjv_cam, mj.mjtCatBit.mjCAT_ALL.value, scene)

            # Render each inset
            mj.mjr_render(inset_viewport, scene, context)


    # swap OpenGL buffers (blocking call due to v-sync)
    glfw.swap_buffers(window)

    # process pending GUI events, call GLFW callbacks
    glfw.poll_events()

glfw.terminate()

time_hist = np.asarray(time_hist)
q_act_hist = np.asarray(q_act_hist)
q_ref_hist = np.asarray(q_ref_hist)
qvel_act_hist = np.asarray(qvel_act_hist)
qvel_ref_hist = np.asarray(qvel_ref_hist)

joint_labels = [
    'Joint 1',
    'Joint 2',
    'Joint 3',
    'Joint 4',
    'Joint 5',
    'Joint 6',
]

fig_q, axes_q = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
axes_q = axes_q.flatten()
for i, ax in enumerate(axes_q):
    ax.plot(time_hist, q_act_hist[:, i], label='actual')
    ax.plot(time_hist, q_ref_hist[:, i], '--', label='reference')
    ax.set_ylabel(f'{joint_labels[i]} angle [rad]')
    ax.grid(True, alpha=0.3)
    ax.legend()
axes_q[4].set_xlabel('Time [s]')
axes_q[5].set_xlabel('Time [s]')
fig_q.suptitle('Joint Angles vs Reference')
fig_q.tight_layout()
fig_q.savefig(os.path.join(dirname, 'joint_angles_vs_reference.png'), dpi=150, bbox_inches='tight')

fig_qd, axes_qd = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
axes_qd = axes_qd.flatten()
for i, ax in enumerate(axes_qd):
    ax.plot(time_hist, qvel_act_hist[:, i], label='actual')
    ax.plot(time_hist, qvel_ref_hist[:, i], '--', label='reference')
    ax.set_ylabel(f'{joint_labels[i]} velocity [rad/s]')
    ax.grid(True, alpha=0.3)
    ax.legend()
axes_qd[4].set_xlabel('Time [s]')
axes_qd[5].set_xlabel('Time [s]')
fig_qd.suptitle('Joint Angular Velocity vs Reference')
fig_qd.tight_layout()
fig_qd.savefig(os.path.join(dirname, 'joint_velocities_vs_reference.png'), dpi=150, bbox_inches='tight')

plt.show()
