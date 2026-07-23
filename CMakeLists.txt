cmake_minimum_required(VERSION 3.24)

# The production rectilinear renderer is implemented with native PyTorch operations and does not
# require a repository-local extension. Keep a minimal CMake project because scikit-build-core owns
# Python packaging for this repository.
project(video_depth_inpainter LANGUAGES NONE)
