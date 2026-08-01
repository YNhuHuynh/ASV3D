import os
import math
import numpy as np
import torch
import torch.nn.functional as F

def load_fixed_poses(view_names, pose_dir):
    poses = {}
    for face in set(view_names):
        RT = np.loadtxt(os.path.join(pose_dir, f"000_{face}_RT.txt"))
        poses[face] = RT
    return poses

def get_azimuth_weights(anchor_view, candidate_views, pose_dict):
    def cam2world(RT):
        R, T = RT[:3, :3], RT[:, -1]
        return -R.T @ T

    def cartesian_to_spherical(xyz):
        xy = xyz[:, 0]**2 + xyz[:, 1]**2
        z = np.sqrt(xy + xyz[:, 2]**2)
        theta = np.arctan2(np.sqrt(xy), xyz[:, 2])
        azimuth = np.arctan2(xyz[:, 1], xyz[:, 0])
        return np.array([theta, azimuth, z])

    anchor_RT = pose_dict[anchor_view]
    anchor_pos = cam2world(anchor_RT)
    _, az_anchor, _ = cartesian_to_spherical(anchor_pos[None, :])

    weights = []
    for view in candidate_views:
        tgt_RT = pose_dict[view]
        tgt_pos = cam2world(tgt_RT)
        _, az_tgt, _ = cartesian_to_spherical(tgt_pos[None, :])

        d_az = (az_tgt - az_anchor) % (2 * math.pi)
        d_az = np.minimum(d_az, 2 * math.pi - d_az)
        weights.append(d_az)

    return np.array(weights)

def compute_weights(anchor_idx, latents_2, cond_vae_embeddings, pose_dict, fixed_views, real_views):
    candidate_latents = torch.cat([latents_2, cond_vae_embeddings], dim=0)
    anchor_latent = latents_2[anchor_idx]
    anchor_name = fixed_views[anchor_idx % 6]

    final_weights = []
    for k in range(len(candidate_latents)):
        is_real = 1.0 if k >= len(latents_2) else 0.3
        is_rgb = 1.0 if k >= 6 else 0.3
        view_name = fixed_views[k % 6] if k < len(latents_2) else real_views[k - len(latents_2)]
        az_w = get_azimuth_weights(anchor_name, [view_name], pose_dict)[0]
        geom = np.exp(-az_w / 0.5)
        final_weights.append(is_real * is_rgb * geom)

    weights = torch.tensor(final_weights)
    weights = weights / weights.sum()
    return weights, candidate_latents
