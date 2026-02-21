it just calvulates covisable masks. 

meaning it can use the depth maps to determeine when a mew object is being shown (foreground vs background, which depth gradient (object) the depth value is apart of)

from there this can be used to determine which object is moving, and which is stationary. 



from here you try to rotate the camera pose between frames, to where the rgb and the depth values are align with each other. 

then from here, we can refine the depth values so that there is no flicker between the frames. 