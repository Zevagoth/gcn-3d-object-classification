# Computer Vision - Assignment 01: Perspective Projection
# This script projects a 3D pyramid onto a 2D plane based on the pinhole camera model.
# It shows how the pyramid looks from 3 different camera positions on the Z-axis.

import numpy as np
import matplotlib.pyplot as plt

# 1. Defining the 3D Pyramid points
# Base is a 2x2 square at Z = 0, and the top (apex) is at Z = 2
vertices = np.array([
    [-1, -1, 0],   # V1 (base)
    [ 1, -1, 0],   # V2 (base)
    [ 1,  1, 0],   # V3 (base)
    [-1,  1, 0],   # V4 (base)
    [ 0,  0, 2],   # V5 (apex)
], dtype=float)

# Names for the points so we can show them on the plot
vertex_labels = ['V1', 'V2', 'V3', 'V4', 'V5']

# Lines connecting the points to draw the pyramid shape
edges = [
    (0, 1), (1, 2), (2, 3), (3, 0),   # base edges
    (0, 4), (1, 4), (2, 4), (3, 4),   # edges from base to the top
]

# 2. Camera settings
focal_length = 1  # given f = 1

# The 3 positions required in the assignment
camera_positions = {
    'Position A': np.array([0, 2, 10]),
    'Position B': np.array([0, 2,  5]),
    'Position C': np.array([0, 2,  3]),
}

# 3. Projection functions

# Function to move the points relative to the camera
def world_to_camera(vertices, camera_pos):
    return vertices - camera_pos

# Function to apply the perspective projection math
def perspective_project(cam_coords, f):
    X = cam_coords[:, 0]
    Y = cam_coords[:, 1]
    Z = cam_coords[:, 2]

    # Since the camera is looking at the object, the depth is -Z
    depth = -Z

    # Perspective projection formula: u = f * X / depth, v = f * Y / depth
    u = f * X / depth
    v = f * Y / depth

    return np.column_stack([u, v])

# 4. Plotting the results
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Perspective Projection of a 3D Pyramid', fontsize=15, fontweight='bold', y=1.02)

# Loop through each camera position and plot it
for ax, (label, cam_pos) in zip(axes, camera_positions.items()):
    
    # Transform the points to camera coordinates
    cam_coords = world_to_camera(vertices, cam_pos)
    
    # Apply projection
    projected = perspective_project(cam_coords, focal_length)

    u = projected[:, 0]
    v = projected[:, 1]

    # Draw the lines between points
    for i, j in edges:
        ax.plot([u[i], u[j]], [v[i], v[j]], color='royalblue', linewidth=1.5, zorder=1)

    # Draw the points themselves
    ax.scatter(u, v, color='crimson', s=80, zorder=2, edgecolors='black')

    # Add the V1, V2... labels
    for k, lbl in enumerate(vertex_labels):
        ax.annotate(lbl, (u[k], v[k]), textcoords='offset points', xytext=(8, 8),
                    fontsize=10, fontweight='bold', color='darkblue')

    # Format the subplot
    ax.set_title(f'{label}: Camera at {cam_pos.tolist()}', fontsize=12)
    ax.set_xlabel('u (image x)')
    ax.set_ylabel('v (image y)')
    ax.set_aspect('equal')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.axhline(0, color='gray', linewidth=0.5)
    ax.axvline(0, color='gray', linewidth=0.5)

plt.tight_layout()
plt.savefig('perspective_projection_result.png', dpi=150, bbox_inches='tight')
plt.show()

print("Saved plot as perspective_projection_result.png")