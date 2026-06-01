import numpy as np
import utility as ram
from robot_data import robot
from forward_kinematics import forward_kinematics
import math


def print_matrix(Mat, decimals=6, name="Mat"):
    """
    Prints an m x n matrix in Octave/Matlab style with configurable decimal accuracy and an optional name.

    Args:
        Mat (numpy.ndarray): The matrix to display.
        decimals (int): The number of decimal places to display.
        name (str): The name of the matrix to display. Defaults to "Mat".
    """
    if not isinstance(Mat, np.ndarray):
        raise ValueError("Input must be a numpy.ndarray.")

    if Mat.ndim != 2:
        raise ValueError("Input must be a 2D numpy.ndarray (matrix).")

    format_string = f"{{:.{decimals}f}}"  # Dynamic formatting for specified decimals
    print(f"{name} = [ ...")
    for row in Mat:
        formatted_row = " ".join(format_string.format(elem) for elem in row)
        print(f"  {formatted_row};")
    print("];\n")


def forward_backward_recursion(q,qdot,qddot,robot,g):

    sol,robot = forward_kinematics(q)

    for i in range(1,len(robot.body)+1):
        iquat = robot.body[i].iquat
        R_inertia = ram.quat2rotation(iquat);
        robot.body[i].I_body = R_inertia@np.diag(robot.body[i].inertia)@R_inertia.T

    #velocities
    w00 = np.array([ 0, 0, 0])
    v00 = np.array([ 0, 0, 0])
    wdot00 = np.array([ 0, 0, 0])
    vdot00 = np.array([ 0, 0, 0])

    for i in range(1,len(robot.body)+1):
        joint_axis = robot.body[i].joint_axis;
        ipos = robot.body[i].ipos;
        o = robot.body[i].o_local;
        R = robot.body[i].R_local.T

        robot.body[i].w = R@w00 + qdot[i-1]*joint_axis;
        robot.body[i].v = R@(v00 + ram.vec2skew(w00)@o);
        robot.body[i].wdot = R@wdot00 + ram.vec2skew( (R@w00))@(qdot[i-1]*joint_axis) + qddot[i-1]*joint_axis;
        robot.body[i].vdot = R@(vdot00 + ram.vec2skew(wdot00)@o + ram.vec2skew(w00)@(ram.vec2skew(w00)@o));
        robot.body[i].vdotC = robot.body[i].vdot + ram.vec2skew(robot.body[i].wdot)@ipos + ram.vec2skew(robot.body[i].w)@(ram.vec2skew(robot.body[i].w)@ipos);

        w00 = robot.body[i].w;
        v00 = robot.body[i].v;
        wdot00 = robot.body[i].wdot;
        vdot00 = robot.body[i].vdot;
        vdotC = robot.body[i].vdotC;

    fn = np.array([ 0, 0, 0])
    nn = np.array([ 0, 0, 0])
    Rn = np.eye(3);
    o = robot.params.end_eff_pos_local;

    grav = np.array([0,0,g])

    #for i, body in reversed(sorted(robot.body.items())):
    for i in range(len(robot.body), 0, -1):
        m = robot.body[i].mass
        I = robot.body[i].I_body
        w = robot.body[i].w;
        ipos = robot.body[i].ipos;

        R_world = robot.body[i].H_global[0:3,0:3]
        g_body = R_world.T@grav
        F = m*robot.body[i].vdotC

        N = I@robot.body[i].wdot + ram.vec2skew(w)@(I@robot.body[i].w)
        robot.body[i].f = Rn@fn + F - m*g_body;
        robot.body[i].n = N+Rn@nn+ram.vec2skew(ipos)@robot.body[i].f+ram.vec2skew( (o-ipos))@(Rn@fn)

        fn = robot.body[i].f;
        nn = robot.body[i].n;
        Rn = robot.body[i].R_local;
        o = robot.body[i].o_local;


    tau = np.zeros(len(robot.body))
    count = 0
    for i in range(1,len(robot.body)+1):
        joint_axis = robot.body[i].joint_axis;
        j = np.dot(joint_axis,np.array([1,2,3]))
        tau[count] = robot.body[i].n[j-1]
        count +=1

    return tau


def RNEA(q,qdot,flag):
    nv = len(qdot);
    g = robot.params.gravity[2]

    #Compute C
    qddot = np.zeros(nv)  # Initialize qdd as a 1D array with zeros
    tau_C = forward_backward_recursion(q,qdot,qddot,robot,g=0)
    C = np.zeros((nv, 1))
    C[:,0] = tau_C

    # Compute CG
    qddot = np.zeros(nv)  # Initialize qdd as a 1D array with zeros
    tau_CG = forward_backward_recursion(q,qdot,qddot,robot,g)
    CG = np.zeros((nv, 1))
    CG[:,0] = tau_CG

    #Compute G
    G = np.zeros((nv, 1))
    G[:,0] = CG[:,0]-C[:,0]

    # Initialize the mass matrix M
    M = np.zeros((nv, nv))  # M is a 2D array with dimensions nv x nv

    if (flag==1):
        # Loop to compute columns of M
        for i in range(nv):
            qddot[i] = 1  # Set one element of qdd to 1
            tau = forward_backward_recursion(q,qdot,qddot,robot,g)  # Call RNEA with the updated qdd
            M[:, i] = tau - tau_CG  # Compute the i-th column of M
            qddot[i] = 0  # Reset qdd to zeros

    return C,G,CG,M

#testing
q = np.array([0.5123, -1.6532, 0.5439, -0.3432, -0.1125, 0.2342])
qdot = np.array([0.2291, -0.8602, -0.8068, -0.7110, 0.0689, 0.457029])
#qddot = np.array([0,0,0,0,0,0])
flag = 1  # Compute mass matrix
C, G, CG, M = RNEA(q, qdot, flag)
#
print_matrix(M,6,"M_py")
print_matrix(CG,6,"CG_py")
