
the datasets im using are virtual simulated enviorments. meaning the camera poses and the depth ground truth are basically perfect. 

for the flicker loss idea we are developing, i think we should do two things:

since we have the camera's pose for every frame (position and direction), we should matmatically be able the which pixels mathematically cannot be seen in one image frame, and not its next frame, im specifically talking about the edge here. so for example if you move the camera to the left between frames, there should be some pixels in the left side of the next frame that exist, but couldnt be seen in the previous frame. likewise if you were to keep the camera in the same position, but tilt it upwards between frames, that means there should be some pixels in the top of the next frame that exist, but cannot be seen in the previous frame. so i think in preprocessing we can use linear algebra and computer graphics techniques to determine which pixels can be seen in one frame but not the next.

likewise there may be some pixels that can be seen in one frame but not the next because of camera movement and the difference between objects in the foreground/background. for example if there is an object in the foreground and the camera moves, there may be some pixels that were behind that foreground object that can be seen in one frame, but not the frame before/after it. to solve this, we can also run another test in preprocessing: 

we reproject the geometry from one view into the other. we take every pixel in the source frame (Frame A) and converting it into a 3D point in space using its depth ground truthvalue and the camera's intrinsic parameters. Once these 3D points are established, you apply a rigid body transformation—consisting of the rotation and translation matrices—to move them from the first camera's coordinate system into the second camera's (Frame B) coordinate system.

After transforming the points, you project them onto the image plane of the second camera to calculate their new 2D pixel coordinates. The final step is a depth comparison: you check the "projected depth" of the point from Frame A against the actual ground truth depth value stored at those specific coordinates in Frame B. If the projected depth is significantly greater than the ground truth depth, it indicates that the point lies behind the visible surface in the second frame and is therefore occluded by a foreground object.

So in pre-processing, we can basically make a dense map to determine which pixels correspond to the previous frame and which ones cannot be seen. For all frames after the first frame, we can calculate this mapping because every frame is the same resolution, every frame has the same simulated camera with the same camera intrinsics, and we have the camera poses for every frame.

So for every frame after the first, we can basically create a 3-channel tensor map for each pixel. Instead of using NaNs or null objects, we simply use the third channel as a "validity flag." The first two channels will always store the mathematically calculated coordinates of where that point was in the previous frame (even if it was technically behind something), and the third channel tells us if that history is actually valid to use.

For example, if a pixel is occluded (or went off-screen), the vector at that location would look like this:

pixel(width, height) = (calculated_prev_w, calculated_prev_h, 0) (0 = Invalid)

And if it is not occluded (visible), the vector would look like this:

pixel(width, height) = (prev_w, prev_h, 1) (1 = Valid)





need to ensure that we are predicting covis, and then feeding that to the ssm...

would it be better to train the ssm on true covis, or the ground truth covis?


Need to ensure that we are not "inversing" a depth that is already inverse. confirm if depth pro already outputs depth in inverse or not: 
- ρ_pro(x,t) = 1 / (D_pro(x,t) + ε)
