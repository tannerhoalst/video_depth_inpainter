import numpy as np
import pytest
import torch
from temporal_depth.rigid_flow import TrainingCamera, rigid_correspondence


def camera(pose):
    k = [[8, 0, 3.5], [0, 8, 3.5], [0, 0, 1]]
    return TrainingCamera((8, 8), k, [np.eye(4).tolist(), pose.tolist()])


def test_translation_direction_depth_and_occlusion_footprint():
    pose = np.eye(4)
    pose[0, 3] = 0.25
    trajectory = camera(pose)
    source = torch.full((8, 8), 4.0)
    destination = source.clone()
    destination[:, 3] = 2.0
    flow, confidence, valid = rigid_correspondence(source, destination, trajectory, 0, 1)
    assert valid[:, 5:].all()
    assert not valid[:, (0, 3, 4)].any()
    assert torch.all(flow[0, valid] == -0.5)
    assert torch.all(flow[1, valid] == 0)
    assert torch.equal(confidence, valid.float())
    reverse, _, rv = rigid_correspondence(source, source, trajectory, 1, 0)
    assert torch.all(reverse[0, rv] == 0.5)


def test_forward_motion_checks_transformed_z_and_crop_origin():
    pose = np.eye(4)
    pose[2, 3] = 1
    trajectory = camera(pose)
    source = torch.full((8, 8), 4.0)
    dest = torch.full((8, 8), 3.0)
    full, _, visible = rigid_correspondence(source, dest, trajectory, 0, 1)
    torch.testing.assert_close(full[:, 4, 4], torch.tensor([1 / 6, 1 / 6]))
    crop, _, keep = rigid_correspondence(
        source[1:7, 2:7], dest[1:7, 2:7], trajectory, 0, 1, top=1, left=2
    )
    assert keep.any() and visible[1:7, 2:7][keep].all()
    torch.testing.assert_close(crop[:, keep], full[:, 1:7, 2:7][:, keep])
    pose[2, 3] = 5
    assert not rigid_correspondence(source, dest, camera(pose), 0, 1)[2].any()


def test_camera_pose_convention_and_invalid_sources():
    pose = np.eye(4)
    pose[:2, :2] = [[0, -1], [1, 0]]
    depth = torch.full((8, 8), 4.0)
    depth[1, 1] = torch.nan
    flow, _, valid = rigid_correspondence(depth, depth, camera(pose), 0, 1)
    assert not valid[1, 1]
    assert torch.isfinite(flow).all()
    torch.testing.assert_close(flow[:, 3, 4], torch.tensor([-1.0, 0.0]))
    pose[0, 0] = 3
    with pytest.raises(ValueError, match="rotation"):
        camera(pose)
