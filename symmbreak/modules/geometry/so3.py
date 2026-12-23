# Adapted from Vision3D (MIT), copyright 2023 Zheng Qin.
from typing import Optional, Tuple, Union

import torch
from torch import Tensor

from symmbreak.modules.geometry.numeric import safe_divide


def apply_rotation(
    points: Tensor, rotation: Tensor, normals: Optional[Tensor] = None
) -> Union[Tensor, Tuple[Tensor, Tensor]]:
    """Rotate points and normals (optional) along the origin.

    Given a point cloud P(3, N), normals V(3, N) and a rotation matrix R, the output point cloud Q = RP, V' = RV.

    In the implementation, P and V are (N, 3), so R should be transposed: Q = PR^T, V' = VR^T.

    There are three cases supported:
    1. points and normals are (*, 3), rotation is (3, 3), the output points are (*, 3).
       In this case, the rotation is applied to all points.
    2. points and normals are (B, N, 3), rotation is (B, 3, 3), the output points are (B, N, 3).
       In this case, the rotation is applied batch-wise. The points can be broadcast if B=1.
    3. points and normals are (B, 3), rotation is (B, 3, 3), the output points are (B, 3).
       In this case, the points are automatically broadcast to (B, 1, 3) and the rotation is applied batch-wise. The
       first dim of points/normals and rotation must be the same.

    Args:
        points (Tensor): (*, 3) or (B, N, 3), or (B, 3)
        normals (Tensor=None): same shape as points.
        rotation (Tensor): (3, 3) or (B, 3, 3)

    Returns:
        points (Tensor): same shape as points.
        normals (Tensor): same shape as points.
    """
    assert rotation.dim() == 2 or (rotation.dim() == 3 and points.dim() in (2, 3)), (
        f"Incompatible shapes between points {tuple(points.shape)} and rotation {tuple(rotation.shape)}."
    )

    if normals is not None:
        assert points.shape == normals.shape, (
            f"The shapes of points {tuple(points.shape)} and normals {tuple(normals.shape)} must be the same."
        )

    if rotation.dim() == 2:
        input_shape = points.shape
        points = points.reshape(-1, 3)
        points = torch.matmul(points, rotation.transpose(-1, -2))
        points = points.reshape(*input_shape)
        if normals is not None:
            normals = normals.reshape(-1, 3)
            normals = torch.matmul(normals, rotation.transpose(-1, -2))
            normals = normals.reshape(*input_shape)
    elif rotation.dim() == 3 and points.dim() == 3:
        points = torch.matmul(points, rotation.transpose(-1, -2))
        if normals is not None:
            normals = torch.matmul(normals, rotation.transpose(-1, -2))
    elif rotation.dim() == 3 and points.dim() == 2:
        points = points.unsqueeze(1)
        points = torch.matmul(points, rotation.transpose(-1, -2))
        points = points.squeeze(1)
        if normals is not None:
            normals = normals.unsqueeze(1)
            normals = torch.matmul(normals, rotation.transpose(-1, -2))
            normals = normals.squeeze(1)

    if normals is not None:
        return points, normals

    return points


def skew_symmetric_matrix(vector: Tensor) -> Tensor:
    """Compute Skew-symmetric Matrix.

    [v]_{\times} =  0 -z  y
                    z  0 -x
                   -y  x  0

    Note: Use matrix multiplication to make the computation differentiable.

    Args:
        vector (Tensor): input vectors (*, 3)

    Returns:
        skew (Tensor): output skew-symmetric matrix (*, 3, 3)
    """
    vector_shape = vector.shape
    matrix_shape = vector_shape[:-1] + (9, 3)
    vector_to_skew = vector.new_zeros(matrix_shape)  # (*, 9, 3)
    vector_to_skew[..., 1, 2] = -1.0
    vector_to_skew[..., 2, 1] = 1.0
    vector_to_skew[..., 3, 2] = 1.0
    vector_to_skew[..., 5, 0] = -1.0
    vector_to_skew[..., 6, 1] = -1.0
    vector_to_skew[..., 7, 0] = 1.0
    skew_shape = vector_shape[:-1] + (3, 3)
    skew = torch.matmul(vector_to_skew, vector.unsqueeze(-1)).view(*skew_shape)
    return skew


def rodrigues_rotation_formula(omega: Tensor, theta: Tensor) -> Tensor:
    r"""Compute rotation matrix from axis-angle with Rodrigues' Rotation Formula.

    R = I + \sin{\theta} K + (1 - \cos{\theta}) K^2,
    where K is the skew-symmetric matrix of the axis vector.

    Note:
        If omega is a zero vector, the rotation matrix is always an identity matrix.

    Args:
        omega (Tensor): The unit rotation axis vector in the shape of (*, 3).
        theta (Tensor): The rotation angles (rad) in right-hand direction in the shape of (*).

    Returns:
        rotations (Tensor): The SO(3) rotation matrix in the shape of (*, 3, 3).
    """
    input_shape = omega.shape
    omega = omega.view(-1, 3)
    theta = theta.view(-1)
    skew = skew_symmetric_matrix(omega)  # (B, 3, 3)
    sin_value = torch.sin(theta).view(-1, 1, 1)  # (B, 1, 1)
    cos_value = torch.cos(theta).view(-1, 1, 1)  # (B, 1, 1)
    eye = (
        torch.eye(3, device=omega.device, dtype=omega.dtype).unsqueeze(0).expand_as(skew)
    )  # (B, 3, 3)
    rotation = eye + sin_value * skew + (1.0 - cos_value) * torch.matmul(skew, skew)
    output_shape = input_shape[:-1] + (3, 3)
    rotation = rotation.view(*output_shape)
    return rotation


def axis_angle_to_rotation_matrix(phi: Tensor) -> Tensor:
    """Convert axis angle to rotation matrix.

    A.k.a., exponential map on Lie group, which is implemented with Rodrigues' rotation formula.

    Note:
        If phi is a zero vector, the rotation matrix is an identity matrix.

    Args:
        phi (Tensor): The so(3) exponential coordinates in the shape of (*, 3).

    Returns:
        rotation (Tensor): The SO(3) rotation matrix in the shape of (*, 3, 3).
    """
    theta = torch.linalg.norm(phi, dim=-1)
    omega = safe_divide(phi, theta.unsqueeze(-1))
    rotation = rodrigues_rotation_formula(omega, theta)
    return rotation
