import numpy as np
from jac_com import jac_com
import utility as ram
from scipy.linalg import block_diag
from forward_kinematics import forward_kinematics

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


def TMT(q):

    _, robot = forward_kinematics(q)
    J_g1,J_g2,J_g3,J_g4,J_g5,J_g6 = jac_com(q)

    # Initialize the overall matrix M
    M_ = np.zeros((0, 0))  # Start with an empty ndarray

    j = 0;
    for i in range(1,len(robot.body)+1):
        quat = robot.body[i].quat
        iquat = robot.body[i].iquat
        joint_axis = robot.body[i].joint_axis

        m = robot.body[i].mass
        mass = m * np.eye(3)  # Create a 3x3 mass matrix as an ndarray



        #R_inertia = orientation of body frame with respect to local inertial frame
        #I_inertial_frame = R_inertia*I_diag*R_inertia_transpose
        R_inertia = ram.quat2rotation(iquat);
        robot.body[i].I_body = R_inertia@np.matrix(np.diag(robot.body[i].inertia))@R_inertia.T

        #I = R^{i-1}_i * I_inertial_frame * R^{i-1}_i_transpose
        R_local = robot.body[i].R_local
        inertia = R_local @ robot.body[i].I_body @R_local.T  # Inertia is assumed to be a 3x3 ndarray

        # Create M_local by combining mass and inertia
        M_local = block_diag(mass, inertia)

        # Append M_local to M
        if M_.size == 0:  # If M_ is empty, initialize it directly
            M_ = M_local
        else:
            M_ = block_diag(M_, M_local)


    J = np.vstack([J_g1, J_g2, J_g3, J_g4, J_g5, J_g6])


    # Compute the TMT matrix
    M_TMT = J.T @ M_ @ J  # Use @ for matrix multiplication

    # Ensure M_TMT is a standard ndarray
    M_TMT = np.asarray(M_TMT)

    return M_TMT


# Test code
M_TMT = TMT(np.zeros(6))
print_matrix(M_TMT, decimals=7, name="M_TMT")
