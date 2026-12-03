# Simulator correspondence for training

The temporal loss follows a visible point between the two center frames of overlapping RGB-D
windows. TartanAir supplies metric optical-axis depth, integer-center pinhole intrinsics, and a
camera-to-world pose for each frame. To map a pixel from frame A to B, back-project it using
A’s depth, transform the 3D point by the inverse of B’s pose times A’s pose, and project with
B’s intrinsics. Subtracting the original pixel gives displacement in pixels. Cropping shifts
the principal point by the crop origin.

A match must project in front of the camera, land inside the crop, and agree with each
contributing destination depth within 2 cm plus 1% of projected depth. This rejects many
occlusions and newly revealed surfaces. Independently moving objects can violate the rigid-scene
assumption even when their depth agrees. The loss compares predicted and labeled changes in log
depth along accepted matches. The converter evaluates the trained CNN directly on RGB and
metric depth. See the [projection code](../src/temporal_depth/rigid_flow.py) and the
[RGB-D smoother and benchmark results](temporal_depth_stabilizer.md).
