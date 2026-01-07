from typing import Optional, Tuple, cast

import torch
from torch.autograd import Function
from torch.nn import Module

# Import compiled CUDA extension
from . import forward_warp_cuda

class ForwardWarpFunction(Function):
    @staticmethod
    def forward(ctx, im0, flow, confidence=None, depth=None):
        """
        Forward warp with confidence and depth-aware z-buffering.
        
        Args:
            im0: [B, C, H, W] - Source image
            flow: [B, H, W, 2] - Flow field (pixel displacements)
            confidence: [B, H, W] - Confidence map (optional)
            depth: [B, H, W] - Depth map for z-buffering (optional)
        
        Returns:
            im1: [B, C, H, W] - Warped image
            conf1: [B, H, W] - Warped confidence map
        """
        # Validate inputs
        if im0.ndim != 4 or flow.ndim != 4:
            raise ValueError("im0 and flow must be 4D tensors")
        if im0.shape[0] != flow.shape[0]:
            raise ValueError("im0 and flow batch size must match")
        if im0.shape[-2:] != tuple(flow.shape[1:3]):
            raise ValueError("im0 spatial dims must match flow H/W")
        if flow.shape[3] != 2:
            raise ValueError("flow must have shape [B, H, W, 2]")
        if not im0.is_cuda or not flow.is_cuda:
            raise ValueError("im0 and flow must be CUDA tensors")
        if im0.dtype != flow.dtype:
            raise TypeError("im0 and flow must have the same dtype")

        im0 = im0.contiguous()
        flow = flow.contiguous()

        if torch.isnan(flow).any().item():
            raise ValueError("Flow contains NaN values")
        if torch.isinf(flow).any().item():
            raise ValueError("Flow contains Inf values")
        
        # Validate optional inputs
        if confidence is not None:
            if confidence.ndim != 3:
                raise ValueError("confidence must be a 3D tensor")
            if confidence.shape != (im0.shape[0], im0.shape[2], im0.shape[3]):
                raise ValueError("confidence must have shape [B, H, W]")
            if confidence.device != im0.device:
                raise ValueError("confidence must be on the same device as im0")
            if confidence.dtype != im0.dtype:
                raise TypeError("confidence must have the same dtype as im0")
            confidence = confidence.contiguous()
            if (confidence < 0).any().item() or (confidence > 1).any().item():
                raise ValueError("Confidence must be in [0, 1]")
        
        if depth is not None:
            if depth.ndim != 3:
                raise ValueError("depth must be a 3D tensor")
            if depth.shape != (im0.shape[0], im0.shape[2], im0.shape[3]):
                raise ValueError("depth must have shape [B, H, W]")
            if depth.device != im0.device:
                raise ValueError("depth must be on the same device as im0")
            if depth.dtype != im0.dtype:
                raise TypeError("depth must have the same dtype as im0")
            depth = depth.contiguous()
            if (depth <= 0).any().item():
                raise ValueError("Depth must be positive")
        
        ctx.save_for_backward(im0, flow)
        
        # Call CUDA implementation
        outputs = forward_warp_cuda.forward(im0, flow, confidence, depth)

        # Unpack outputs based on what was requested
        im1 = outputs[0]
        conf1 = outputs[1] if confidence is not None else None

        return im1, conf1

    @staticmethod
    def backward(ctx, *grad_outputs):
        if not grad_outputs:
            raise RuntimeError("forward_warp_cuda.backward requires grad outputs")
        grad_im1 = grad_outputs[0]
        im0, flow = ctx.saved_tensors

        grad_im1 = grad_im1.contiguous()
        
        grads = forward_warp_cuda.backward(
            grad_im1, im0, flow
        )
        
        im0_grad = grads[0]
        flow_grad = grads[1]
        conf_grad = None
        depth_grad = None
        
        return im0_grad, flow_grad, conf_grad, depth_grad


class ForwardWarp(Module):
    """
    Forward warping module with confidence and depth support.
    
    Args:
        use_confidence: Whether to use confidence maps
        use_depth: Whether to use depth for z-buffering
    """
    def __init__(self, use_confidence=True, use_depth=True):
        super().__init__()
        self.use_confidence = use_confidence
        self.use_depth = use_depth

    def forward(self, im0: torch.Tensor, flow: torch.Tensor, 
                confidence: Optional[torch.Tensor] = None, 
                depth: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Apply forward warping.
        
        Args:
            im0: [B, C, H, W] - Source image
            flow: [B, H, W, 2] - Flow field
            confidence: [B, H, W] - Confidence map (optional)
            depth: [B, H, W] - Depth map (optional)
        
        Returns:
            tuple: (warped_image, warped_confidence)
        """
        if not self.use_confidence:
            confidence = None
        elif confidence is None:
            # Create default confidence map
            confidence = torch.ones(
                im0.shape[0], im0.shape[2], im0.shape[3],
                device=im0.device, dtype=im0.dtype
            )
        
        if not self.use_depth:
            depth = None
        elif depth is None:
            # Create default depth map (all at same depth)
            depth = torch.ones(
                im0.shape[0], im0.shape[2], im0.shape[3],
                device=im0.device, dtype=im0.dtype
            )
        
        outputs = ForwardWarpFunction.apply(im0, flow, confidence, depth)
        return cast(Tuple[torch.Tensor, Optional[torch.Tensor]], outputs)


class StereoWarp(Module):
    """
    Forward-only stereo warping module with depth-aware z-buffering.
    """
    def __init__(self, baseline=0.065, focal_length=525.0):
        super().__init__()
        self.baseline = baseline  # Stereo baseline in meters
        self.focal_length = focal_length  # Focal length in pixels
        self.forward_warp = ForwardWarp(use_confidence=True, use_depth=True)
    
    def depth_to_disparity(self, depth):
        """Convert depth map to disparity map."""
        disparity = self.baseline * self.focal_length / (depth + 1e-8)
        return disparity
    
    def compute_flow_from_depth(self, depth):
        """
        Compute optical flow from depth for stereo warping.
        
        Args:
            depth: [B, H, W] - Depth map in meters
        
        Returns:
            flow: [B, H, W, 2] - Flow field for forward warping
        """
        B, H, W = depth.shape
        disparity = self.depth_to_disparity(depth)
        
        # Create flow field (only horizontal displacement for rectified stereo)
        flow = torch.zeros(B, H, W, 2, device=depth.device, dtype=depth.dtype)
        flow[..., 0] = -disparity  # Negative for left-to-right warping
        
        return flow
    
    def forward(self, left_image, depth, confidence=None):
        """
        Warp left eye image to create right eye view.
        
        Args:
            left_image: [B, C, H, W] - Left eye image
            depth: [B, H, W] - Depth map
            confidence: [B, H, W] - Confidence map (optional)
        
        Returns:
            right_image: [B, C, H, W] - Generated right eye image
            right_confidence: [B, H, W] - Confidence map for right eye
            occlusion_mask: [B, H, W] - Binary mask of occluded regions
        """
        # Compute flow from depth
        flow_forward = self.compute_flow_from_depth(depth)
        
        # Forward warp to create initial right view
        right_forward, conf_forward = self.forward_warp(
            left_image, flow_forward, confidence, depth
        )
        
        # Identify occlusion regions (where confidence is 0)
        occlusion_mask = (conf_forward < 0.1).float()

        return right_forward, conf_forward, occlusion_mask
