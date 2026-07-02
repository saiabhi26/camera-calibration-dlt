import torch
from typing import Tuple


# --------------------------------------------------- task1 ----------------------------------------------------------

def findRot_xyz2XYZ(alpha: float, beta: float, gamma: float) -> torch.Tensor:
    '''
    Args:
        alpha, beta, gamma: They are the rotation angles along x, y and z axis respectly.
            Note that they are angles, not radians.
    Return:
        A 3x3 tensor represents the rotation matrix from xyz to XYZ.
    '''
    #rot_xyz2XYZ = torch.eye(3, dtype=torch.float32)
    # Your implementation start here
    alpha_radians = torch.deg2rad(torch.tensor(alpha, dtype=torch.float32))
    beta_radians = torch.deg2rad(torch.tensor(beta, dtype=torch.float32))
    gamma_radians = torch.deg2rad(torch.tensor(gamma, dtype=torch.float32))

    xRot = torch.tensor([[1, 0, 0], [0, torch.cos(alpha_radians), -torch.sin(alpha_radians)],
        [0, torch.sin(alpha_radians), torch.cos(alpha_radians)]
    ], dtype=torch.float32)

    yRot = torch.tensor([[torch.cos(beta_radians), 0, torch.sin(beta_radians)], [0, 1, 0],
        [-torch.sin(beta_radians), 0, torch.cos(beta_radians)]
    ], dtype=torch.float32)

    zRot = torch.tensor([[torch.cos(gamma_radians), -torch.sin(gamma_radians), 0], 
        [torch.sin(gamma_radians), torch.cos(gamma_radians), 0],
        [0, 0, 1]
    ], dtype=torch.float32)

    rot_xyz2XYZ = xRot @ yRot @ zRot

    return rot_xyz2XYZ


def findRot_XYZ2xyz(alpha: float, beta: float, gamma: float) -> torch.Tensor:
    '''
    Args:
        alpha, beta, gamma: They are the rotation angles of the 3 step respectly.
            Note that they are angles, not radians.
    Return:
        A 3x3 tensor represents the rotation matrix from XYZ to xyz.
    '''
    #rot_XYZ2xyz = torch.eye(3, dtype=torch.float32)
    # Your implementation start here:

    rot_xyz2XYZ = findRot_xyz2XYZ(alpha, beta, gamma)
    rot_XYZ2xyz = rot_xyz2XYZ.t()

    return rot_XYZ2xyz



import numpy as np
from cv2 import TERM_CRITERIA_EPS, TERM_CRITERIA_MAX_ITER,findChessboardCorners, cornerSubPix, drawChessboardCorners

def find_corner_img_coord(image: torch.Tensor) -> torch.Tensor:
    '''
    Args: 
        image: Input image of size 3xMxN.
        M is the height of the image.
        N is the width of the image.
        3 is the channel of the image.

    Return:
        A tensor of size 18x2 that represents the 18 checkerboard corners' pixel coordinates. 
        The pixel coordinate is as usually defined such that the top-left corner is (0, 0)
        and the bottom-right corner of the image is (N, M). 
    '''
    #img_coord = torch.zeros(18, 2, dtype=torch.float32)
    # You are able to use opencv to detect corners in this function, resulting in numpy arrays,
    # but you have to convert numpy arrays back to torch.Tensor form.

    # Your implementation starts here:
    import cv2
    img_np = image.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
    height, width, _ = img_np.shape
    mid = width // 2

    left_img = img_np[:, :mid, :]
    right_img = img_np[:, mid:, :]

    pattern_size = (3, 3)  

    def find_corners(gray_img, pattern_size):
        if hasattr(cv2, 'findChessboardCornersSB'):
            flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
            found, corners = cv2.findChessboardCornersSB(gray_img, pattern_size, flags=flags)
            return found, corners
        else:
            flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
            found, corners = cv2.findChessboardCorners(gray_img, pattern_size, flags)
            if found:
                criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
                cv2.cornerSubPix(gray_img, corners, (11, 11), (-1, -1), criteria)
            return found, corners


    left_ok, left_corners = find_corners(left_img, pattern_size)
    right_ok, right_corners = find_corners(right_img, pattern_size)

    if not (left_ok and right_ok):
        raise RuntimeError("Could not detect both left and right board corners.")

    def to_full_coords(corners, x_offset):
        pts = corners.reshape(-1, 2)
        pts[:, 0] += x_offset  
        return pts

    left_pts_full = to_full_coords(left_corners, 0)
    right_pts_full = to_full_coords(right_corners, mid)

    img_coord_np = np.vstack([left_pts_full, right_pts_full])

    img_coord = torch.from_numpy(img_coord_np).float()

    assert img_coord.shape == (18, 2), f"Expected (18,2); got {img_coord.shape}"
    return img_coord


def find_corner_world_coord(img_coord: torch.Tensor) -> torch.Tensor:
    '''
    Args: 
        img_coord: The image coordinate of the corners.
        Note that you do not required to use this as input, 
        as long as your output is in the same order with img_coord.

    Return:
        A torch.Tensor of size 18x3 that represents the 18
        (21 detected points minus 3 points on the z axis look at the figure in the documentation carefully)... 
        ...checkerboard corners' pixel coordinates. 
        The world coordinate or each point should be in form of (x, y, z). 
        The axis of the world coordinate system are given in the image.
        The output results should be in milimeters.
    '''
    #world_coord = torch.zeros(18, 3, dtype=torch.float32)

    # You can only use torch in this function
    # Your implementation start here:
   
    world_coord = torch.tensor([
        [0.0, 30.0, 30.0],
        [0.0, 20.0, 30.0],
        [0.0, 10.0, 30.0],
        [0.0, 30.0, 20.0],
        [0.0, 20.0, 20.0],
        [0.0, 10.0, 20.0],
        [0.0, 30.0, 10.0],
        [0.0, 20.0, 10.0],
        [0.0, 10.0, 10.0],

        [30.0, 0.0, 30.0],
        [30.0, 0.0, 20.0],
        [30.0, 0.0, 10.0],
        [20.0, 0.0, 30.0],
        [20.0, 0.0, 20.0],
        [20.0, 0.0, 10.0],
        [10.0, 0.0, 30.0],
        [10.0, 0.0, 20.0],
        [10.0, 0.0, 10.0],
    ], dtype=torch.float32)
    
    return world_coord


def find_intrinsic(img_coord: torch.Tensor, world_coord: torch.Tensor) -> Tuple[float, float, float, float]:
    '''
    Args: 
        img_coord: The image coordinate of the 18 corners. This is alpha_radians 18x2 tensor.
        world_coord: The world coordinate of the 18 corners. This is alpha_radians 18x3 tensor.

    Returns:
        fx, fy: Focal length. 
        (cx, cy): Principal point of the camera (in pixel coordinate).
    '''

    fx: float = 0
    fy: float = 0
    cx: float = 0
    cy: float = 0

    # You can only use torch in this function
    # Your implementation starts here:

    n_points = img_coord.shape[0]
    
    A = torch.zeros(2 * n_points, 12, dtype=torch.float32)
    
    for i in range(n_points):
        X, Y, Z = world_coord[i]
        u, v = img_coord[i]
        
        A[2*i, 0] = X
        A[2*i, 1] = Y
        A[2*i, 2] = Z
        A[2*i, 3] = 1
        A[2*i, 8] = -u * X
        A[2*i, 9] = -u * Y
        A[2*i, 10] = -u * Z
        A[2*i, 11] = -u
        
        A[2*i+1, 4] = X
        A[2*i+1, 5] = Y
        A[2*i+1, 6] = Z
        A[2*i+1, 7] = 1
        A[2*i+1, 8] = -v * X
        A[2*i+1, 9] = -v * Y
        A[2*i+1, 10] = -v * Z
        A[2*i+1, 11] = -v
    
    U, S, Vt = torch.linalg.svd(A)
    
    M = Vt[-1, :].reshape(3, 4)
    
    
    M = M / torch.norm(M[2, :3])
    
    
    M3 = M[:, :3]
    m4 = M[:, 3]
    
    m1 = M[0, :3]  
    m2 = M[1, :3]    
    m3 = M[2, :3]  
    
    cx = torch.dot(m1, m3).item()
    cy = torch.dot(m2, m3).item()
    
    fx = torch.sqrt(torch.dot(m1, m1) - cx**2).item()
    fy = torch.sqrt(torch.dot(m2, m2) - cy**2).item()


    return fx, fy, cx, cy

def find_extrinsic(img_coord: torch.Tensor, world_coord: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    '''
    Use the image coordinates, world coordinates of the 18 point and the intrinsic
    parameters to calculate the extrinsic parameters.

    Args: 
        img_coord: The image coordinate of the 18 corners. This is alpha_radians 18x2 tensor.
        world_coord: The world coordinate of the 18 corners. This is alpha_radians 18x3 tensor.
    Returns:
        R: The rotation matrix of the extrinsic parameters.
            It is alpha_radians 3x3 tensor.
        T: The translation matrix of the extrinsic parameters.
            It is alpha_radians 1-dimensional tensor with length of 3.
    '''
    R = torch.eye(3, dtype=torch.float32)
    T = torch.zeros(3, dtype=torch.float32)

    # You can only use torch in this function
    # Your implementation start here:

    n_points = img_coord.shape[0]
    
    A = torch.zeros(2 * n_points, 12, dtype=torch.float32)
    
    for i in range(n_points):
        X, Y, Z = world_coord[i]
        u, v = img_coord[i]
        
        A[2*i, 0] = X
        A[2*i, 1] = Y
        A[2*i, 2] = Z
        A[2*i, 3] = 1
        A[2*i, 8] = -u * X
        A[2*i, 9] = -u * Y
        A[2*i, 10] = -u * Z
        A[2*i, 11] = -u
        
        A[2*i+1, 4] = X
        A[2*i+1, 5] = Y
        A[2*i+1, 6] = Z
        A[2*i+1, 7] = 1
        A[2*i+1, 8] = -v * X
        A[2*i+1, 9] = -v * Y
        A[2*i+1, 10] = -v * Z
        A[2*i+1, 11] = -v
    
    U, S, Vt = torch.linalg.svd(A)
    
    M = Vt[-1, :].reshape(3, 4)
    
    M = M / torch.norm(M[2, :3])
    
    A = M[:, :3]  
    b = M[:, 3]   
    
    m1 = M[0, :3]
    m2 = M[1, :3]  
    m3 = M[2, :3]
    
    cx = torch.dot(m1, m3)
    cy = torch.dot(m2, m3)
    fx = torch.sqrt(torch.dot(m1, m1) - cx**2)
    fy = torch.sqrt(torch.dot(m2, m2) - cy**2)
    
    K = torch.tensor([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ], dtype=torch.float32)
    
    K_inv = torch.linalg.inv(K)
    
    RT = K_inv @ M
    
    R = RT[:, :3]
    
    T = RT[:, 3]
    
    U_r, S_r, Vt_r = torch.linalg.svd(R)
    R = U_r @ Vt_r
    
    if torch.det(R) < 0:
        R = -R

    return R, T

