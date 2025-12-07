import os
import glob
import numpy as np
import torch
import matplotlib.pyplot as plt

from maddpg.utils import make_env, gen_n_actions, gen_action_range
from maddpg.simple_ddpg import DDPG


def rotation_matrix(angle_deg):
    theta = np.radians(angle_deg)
    return np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta),  np.cos(theta)]
    ], dtype=np.float32)


def rotate_obs(obs_n, R):
    obs_n = obs_n.copy()
    for agent in range(3):
        for vec in range(7):
            idx = vec * 2
            obs_n[agent, idx:idx+2] = R @ obs_n[agent, idx:idx+2]
    return obs_n


def test_equivariance_egnn(agent, obs_n, angle_deg=90):
    R = rotation_matrix(angle_deg)
    obs_n = np.array(obs_n, dtype=np.float32)
    
    obs_batch = obs_n[np.newaxis, ...]
    h, x, v, edges, edge_attr = agent.build_graph_from_obs_batch(obs_batch)
    
    with torch.no_grad():
        h_out, x_out, v_out = agent.actor(h, x, v, edges, edge_attr)
    action_original = x_out[:3].cpu().numpy()
    
    obs_rotated = rotate_obs(obs_n, R)
    obs_rotated_batch = obs_rotated[np.newaxis, ...]
    h_rot, x_rot, v_rot, edges_rot, edge_attr_rot = agent.build_graph_from_obs_batch(obs_rotated_batch)
    
    with torch.no_grad():
        h_out_rot, x_out_rot, v_out_rot = agent.actor(h_rot, x_rot, v_rot, edges_rot, edge_attr_rot)
    action_from_rotated = x_out_rot[:3].cpu().numpy()
    
    action_original_rotated = action_original @ R.T
    max_error = np.max(np.abs(action_original_rotated - action_from_rotated))
    
    return max_error


def test_equivariance_mlp(agent, obs_n, angle_deg=90):
    R = rotation_matrix(angle_deg)
    obs_n = np.array(obs_n, dtype=np.float32)
    
    obs_tensor = torch.tensor(obs_n, dtype=torch.float32)
    with torch.no_grad():
        action_original = agent.actor(obs_tensor).cpu().numpy()
    
    obs_rotated = rotate_obs(obs_n, R)
    obs_rotated_tensor = torch.tensor(obs_rotated, dtype=torch.float32)
    with torch.no_grad():
        action_from_rotated = agent.actor(obs_rotated_tensor).cpu().numpy()
    
    action_original_rotated = action_original @ R.T
    max_error = np.max(np.abs(action_original_rotated - action_from_rotated))
    
    return max_error


def test_multiple_obs(agent, env, actor_type, n_samples=50, angle_deg=90):
    errors = []
    for _ in range(n_samples):
        obs_n, _ = env.reset()
        obs_n = np.array(obs_n, dtype=np.float32)
        
        if actor_type == 'egnn':
            error = test_equivariance_egnn(agent, obs_n, angle_deg)
        else:
            error = test_equivariance_mlp(agent, obs_n, angle_deg)
        errors.append(error)
    
    return np.mean(errors), np.std(errors)


def get_checkpoints(exp_dir):
    ckpt_files = sorted(glob.glob(os.path.join(exp_dir, 'agents_ep*.ckpt')))
    episodes = []
    for f in ckpt_files:
        ep = int(f.split('_ep')[-1].split('.ckpt')[0])
        episodes.append(ep)
    return ckpt_files, episodes


def plot_comparison(egnn_exp_dir, mlp_exp_dir, angles=[30, 45, 90, 180], n_samples=50):
    env = make_env('simple_spread_n3', True, arglist=None)
    
    egnn_ckpts, egnn_episodes = get_checkpoints(egnn_exp_dir)
    mlp_ckpts, mlp_episodes = get_checkpoints(mlp_exp_dir)
    
    egnn_results = {angle: {'mean': [], 'std': []} for angle in angles}
    mlp_results = {angle: {'mean': [], 'std': []} for angle in angles}
    
    print("Testing EGNN checkpoints...")
    for ckpt_path, ep in zip(egnn_ckpts, egnn_episodes):
        print(f"  Episode {ep}")
        agent = torch.load(ckpt_path, map_location="cpu", weights_only=False)['agents']
        for angle in angles:
            mean_err, std_err = test_multiple_obs(agent, env, 'egnn', n_samples, angle)
            egnn_results[angle]['mean'].append(mean_err)
            egnn_results[angle]['std'].append(std_err)
    
    print("Testing MLP checkpoints...")
    for ckpt_path, ep in zip(mlp_ckpts, mlp_episodes):
        print(f"  Episode {ep}")
        agent = torch.load(ckpt_path, map_location="cpu", weights_only=False)['agents']
        for angle in angles:
            mean_err, std_err = test_multiple_obs(agent, env, 'mlp', n_samples, angle)
            mlp_results[angle]['mean'].append(mean_err)
            mlp_results[angle]['std'].append(std_err)
    
    env.close()
    
    # Pastel colors for each angle
    pastel_colors = ['#F08787', '#96A78D', '#BAE1FF', '#696FC7']  # pink, green, blue, yellow
    
    # Create figure with pastel background
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#FFF5F5')  # Light pastel pink background
    

  # EGNN plot
    ax = axes[0]
    ax.set_facecolor('#FFFAF0')
    
    markers = ['o', 's', '^', 'D']  # Different marker shapes
    
    for angle, color, marker in zip(angles, pastel_colors, markers):
        means = np.array(egnn_results[angle]['mean'])
        stds = np.array(egnn_results[angle]['std'])
        
        # Add small floor to avoid log(0)
        means_plot = np.maximum(means, 1e-10)
        
        ax.plot(egnn_episodes, means_plot, '-', marker=marker, label=f'{angle}°', 
                markersize=5, color=color, linewidth=2.5, 
                markeredgecolor='black', markeredgewidth=0.5)
        ax.fill_between(egnn_episodes, 
                        np.maximum(means_plot - stds, 1e-10), 
                        means_plot + stds, 
                        alpha=0.3, color=color)

    ax.set_xlabel('Episode', fontsize=12, fontweight='bold')
    ax.set_ylabel('Max Equivariance Error', fontsize=12, fontweight='bold')
    ax.set_title('EGNN Rotational Equivariance', fontsize=14, fontweight='bold', color='#555555')
    ax.set_yscale('log')
    ax.set_ylim(1e-11, 1e-5)  # Extend lower limit to show floor values
    ax.legend(fontsize=10, facecolor='white', edgecolor='#CCCCCC', framealpha=0.9)
    ax.grid(True, alpha=0.4, linestyle='--', color='#CCCCCC')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    

    ax = axes[1]
    ax.set_facecolor('#FFFAF0')
    
    for angle, color, marker in zip(angles, pastel_colors, markers):

        means = np.array(mlp_results[angle]['mean'])
        stds = np.array(mlp_results[angle]['std'])
        
        ax.plot(mlp_episodes, means, '-o', label=f'{angle}°', color=color,
                marker=marker,markersize=5, linewidth=2.5, markeredgecolor='black', markeredgewidth=1)
        ax.fill_between(mlp_episodes, 
                        np.maximum(means - stds, 1e-10), 
                        means + stds, 
                        alpha=0.3, color=color)
    
    ax.set_xlabel('Episode', fontsize=12, fontweight='bold')
    ax.set_ylabel('Max Equivariance Error', fontsize=12, fontweight='bold')
    ax.set_title('MLP Rotational Equivariance', fontsize=14, fontweight='bold', color='#555555')
    ax.set_yscale('log')
    ax.legend(fontsize=10, facecolor='white', edgecolor='#CCCCCC', framealpha=0.9)
    ax.grid(True, alpha=0.4, linestyle='--', color='#CCCCCC')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig('equivariance_over_training.png', dpi=150, facecolor=fig.get_facecolor())
    plt.show()
    
    # Print Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Angle':<10} {'EGNN Error':<15} {'MLP Error':<15} {'Ratio':<10}")
    print("-" * 50)
    for angle in angles:
        egnn_err = np.mean(egnn_results[angle]['mean'])
        mlp_err = np.mean(mlp_results[angle]['mean'])
        ratio = mlp_err / egnn_err if egnn_err > 0 else float('inf')
        print(f"{angle}°{'':<8} {egnn_err:<15.2e} {mlp_err:<15.2e} {ratio:<10.0f}x")
    
    overall_egnn = np.mean([np.mean(egnn_results[a]['mean']) for a in angles])
    overall_mlp = np.mean([np.mean(mlp_results[a]['mean']) for a in angles])
    print("-" * 50)
    print(f"{'Overall':<10} {overall_egnn:<15.2e} {overall_mlp:<15.2e} {overall_mlp/overall_egnn:<10.0f}x")
    
    return egnn_results, mlp_results


if __name__ == '__main__':
    egnn_exp_dir = "ckpt_plot2/simple_spread_n3_continuous_actor_egnn_lr_0.0001_critic_mlp_lr_0.001_fixed_lr_batch_size_1024_actor_clip_grad_norm_0.5_seed1"
    mlp_exp_dir = "ckpt_plot2/simple_spread_n3_continuous_actor_mlp_lr_0.0001_critic_mlp_lr_0.001_fixed_lr_batch_size_1024_actor_clip_grad_norm_0.5_seed1"
    
    egnn_results, mlp_results = plot_comparison(
        egnn_exp_dir,
        mlp_exp_dir,
        angles=[30, 45, 90, 180],
        n_samples=50
    )