(Video frames, masks, depth, depth confidence (ĉ_depth, ĉ_covis))
        ↓
Temporal SSM (Video Mamba)
        ↓
Latent conditioning (Ct)
        ↓
Diffusion UNet (inpainting)


_____________________________________________________________________________

Mamba as a "Feature Extractor"
In this setup, you use a pre-trained Video Mamba model specifically to "analyze" the valid parts of your RGB and Depth frames.

    Encoder: You pass the masked RGB+Depth video through the Video Mamba network. It extracts a compact, temporally consistent representation (embedding) of the scene structure and motion.
    Decoder: You pass this representation to your Diffusion Model (e.g., via Cross-Attention or a ControlNet-style adapter). The diffusion model then generates the missing pixels/depth values based on Mamba's understanding of the scene.

    Benefit: You get the "brains" of Mamba's temporal understanding combined with the high-quality generation of established diffusion models.


Feasibility on the RTX 5090
 
This is 100% possible on a single RTX 5090

    VRAM Headroom: A Video Mamba model typically requires 40x less GPU memory for long sequences compared to equivalent Transformers.
    Batch Size: The 32GB VRAM on the 5090
    allows you to load the heavy Diffusion model and the lightweight Mamba encoder simultaneously.
    Performance: You can likely train on video clips of 64–128 frames at reasonable resolutions (e.g., 512x512 or 720p) on a single card. With standard Transformers, you would likely be capped at 16–24 frames before hitting memory limits. 


_____________________________________________________________________________

Weak-to-Strong" Training Strategy
The most effective way to ensure high-resolution performance on your 5090
is a staged approach: 

    Phase 1 (Low-Res): Train on 256x256 or 512x512. This allows for larger batch sizes and faster convergence.
    Phase 2 (High-Res Fine-tuning): Briefly fine-tune the model on a smaller, high-quality dataset at 720p or 1080p. The model uses the low-res knowledge as a "prior" and only needs to learn to add high-frequency details (textures and sharp edges). 


Inference-Time Upscaling (Training-Free)
If you do not want to fine-tune at high resolutions, you can use these common 2026 techniques during inference:

    Progressive Generation (DiffuseHigh): Use your low-res model to generate a "guide" image/video, upsample it using standard interpolation, and then run a "refinement" pass with the same diffusion model to inject high-frequency details.
    Hierarchical Diffusion: Generate a low-resolution base video first and then use a lightweight, specialized Video Super-Resolution (VSR) model to scale it to your target resolution.
    FreeU & Upsample Guidance: These are specialized techniques that adjust the low-frequency and high-frequency components of the diffusion process to ensure that structural integrity is maintained at scales the model never saw during training. 