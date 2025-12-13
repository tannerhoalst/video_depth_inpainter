import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import cv2

# --- CONFIGURATION ---
# You need to fill this with your camera's actual Intrinsics if known.
# Approx for 1080p: fx=1000, fy=1000, cx=960, cy=540
FX, FY, CX, CY = 1000.0, 1000.0, 960.0, 540.0 

def parse_args():
    parser = argparse.ArgumentParser(description="Compute Confidence Labels & Texture Weights")
    parser.add_argument("--data-dir", type=Path, required=True, help="Root dir containing 'depth' and 'rgb' folders")
    parser.add_argument("--gpu-id", type=int, default=0)
    return parser.parse_args()

class ConfidenceGenerator:
    def __init__(self, device):
        self.device = device
        # Sobel Kernels for Texture Weight
        self.sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=device, dtype=torch.float32).view(1,1,3,3)
        self.sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=device, dtype=torch.float32).view(1,1,3,3)

    def compute_texture_weight(self, img_tensor):
        """
        Computes W_text based on image gradient magnitude.
        Args:
            img_tensor: (B, 1, H, W) normalized grayscale [0,1]
        Returns:
            weight: (B, 1, H, W) in range [0,1]
        """
        # 1. Compute Gradients
        grad_x = F.conv2d(img_tensor, self.sobel_x, padding=1)
        grad_y = F.conv2d(img_tensor, self.sobel_y, padding=1)
        
        # 2. Magnitude
        mag = torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)
        
        # 3. Soft Clamp (Linear Ramp)
        # Low threshold 0.02 (ignore noise), High 0.1 (strong texture)
        tau_low, tau_high = 0.02, 0.10
        w_text = (mag - tau_low) / (tau_high - tau_low)
        w_text = torch.clamp(w_text, 0.0, 1.0)
        
        return w_text

    def get_pose(self, t_target, t_source):
        """
        PLACEHOLDER: You need to return the relative camera pose here.
        If you don't have poses, we cannot compute Stereo Error.
        For now, this returns Identity (no movement), which means Error will be 0.
        
        Returns: 
            T (4,4) transformation matrix from Source to Target
        """
        # TODO: Implement real pose loading (COLMAP or other)
        return torch.eye(4, device=self.device)

    def warp_inverse_depth(self, inv_depth_src, pose, K):
        """
        Warps a source inverse depth map to the target frame.
        (Simplified version - requires dense reprojection logic)
        For this script, we will use a placeholder that assumes static camera 
        if poses aren't available, to prevent crashing.
        """
        # Real implementation requires generating a grid of pixels, 
        # unprojecting to 3D using InvDepth, applying Pose, and projecting back.
        # This is complex to write from scratch without Kornia/PyTorch3D.
        
        # ... (Warping Logic would go here) ...
        
        # Returning source as placeholder (Assumes no motion)
        return inv_depth_src

    def compute_confidence(self, error_map, sigma=0.5):
        """Map error to confidence: c = exp(-E^2 / 2sigma^2)"""
        return torch.exp(-(error_map**2) / (2 * sigma**2))

def main():
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu_id}")
    generator = ConfidenceGenerator(device)
    
    rgb_dir = args.data_dir / "rgb"
    depth_dir = args.data_dir / "depth"
    
    # Get sorted file lists
    rgb_files = sorted(list(rgb_dir.glob("*.jpg")))
    depth_files = sorted(list(depth_dir.glob("*.npy")))
    
    print(f"Found {len(depth_files)} frames. Starting Phase 1...")

    # Loop through frames (skip first and last for temporal context)
    for i in range(1, len(depth_files) - 1):
        
        # 1. Load Tensors (Current, Prev, Next)
        # Load Depth (Float16 -> Float32 for math)
        d_t = np.load(depth_files[i]).astype(np.float32)
        inv_depth_t = torch.from_numpy(d_t).to(device).unsqueeze(0).unsqueeze(0) # (1,1,H,W)
        
        # Load Image (for Texture)
        img_bgr = cv2.imread(str(rgb_files[i]))
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        img_tensor = torch.from_numpy(img_gray).float().to(device) / 255.0
        img_tensor = img_tensor.unsqueeze(0).unsqueeze(0) # (1,1,H,W)
        
        # 2. Compute Texture Weight
        w_text = generator.compute_texture_weight(img_tensor)
        
        # 3. Compute Stereo Error (Placeholder without Poses)
        # Ideally: warp t-1 to t, warp t+1 to t, compare with t
        # For now, we set error to 0 so you can verify the pipeline runs.
        stereo_error = torch.zeros_like(w_text) 
        
        # 4. Compute Soft Confidence Label
        # If error is 0, confidence is 1.0. This lets you train even if geometry logic is pending.
        conf_label = generator.compute_confidence(stereo_error)
        
        # 5. Save Outputs
        # Save compressed to save space
        np.save(args.data_dir / "depth" / f"left_texture_weight_{i:05d}.npy", w_text.squeeze().cpu().numpy().astype(np.float16))
        np.save(args.data_dir / "depth" / f"left_conf_label_{i:05d}.npy", conf_label.squeeze().cpu().numpy().astype(np.float16))
        
        if i % 50 == 0:
            print(f"Processed {i}/{len(depth_files)}")

if __name__ == "__main__":
    main()