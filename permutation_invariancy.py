import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from itertools import permutations
from maddpg.utils import make_env

def permute_obs_action(obs_n, actions, perm):
    """
    Permute agents in observations and actions.
    obs_n: (n_agents, obs_dim)
    actions: (n_agents, action_dim)
    perm: tuple of agent indices
    """
    perm = list(perm)
    permuted_obs = obs_n[perm]
    permuted_actions = actions[perm]
    return permuted_obs, permuted_actions

def test_critic_permutation_invariance(agent, env, n_samples=100):
    """
    Test permutation invariance of critic.
    Returns mean variance across permutations.
    """
    n_agents = env.n
    obs_dim = env.observation_space[0].shape[0]
    
    variances = []
    max_deviations = []
    
    agent.actor.eval()
    agent.critic.eval()
    
    obs_n, info = env.reset()
    
    with torch.no_grad():
        for _ in range(n_samples):
            obs_n_arr = np.array(obs_n)  # (n_agents, obs_dim)
            
            # Get actions
            action_n = agent.select_action(
                obs_n_arr, action_noise=False, param_noise=False
            ).squeeze().cpu().numpy()  # (n_agents, action_dim)
            
            # Get all permutations (or sample if too many agents)
            all_perms = list(permutations(range(n_agents)))
            if len(all_perms) > 24:
                indices = np.random.choice(len(all_perms), 24, replace=False)
                all_perms = [all_perms[i] for i in indices]
            
            q_values = []
            for perm in all_perms:
                perm_obs, perm_actions = permute_obs_action(obs_n_arr, action_n, perm)
                
                # Flatten for critic input
                # critic expects: (batch, obs_dim * n_agents) and (batch, action_dim * n_agents)
                obs_flat = torch.FloatTensor(perm_obs.flatten()).unsqueeze(0)
                action_flat = torch.FloatTensor(perm_actions.flatten()).unsqueeze(0)
                
                q = agent.critic(obs_flat, action_flat).cpu().numpy().squeeze()
                q_values.append(q)
            
            q_values = np.array(q_values)
            variances.append(np.var(q_values))
            max_deviations.append(np.max(q_values) - np.min(q_values))
            
            # Step environment
            next_obs_n, _, done_n, info = env.step(action_n)
            obs_n = next_obs_n
            if done_n[0]:
                obs_n, info = env.reset()
    
    return {
        'mean_variance': np.mean(variances),
        'std_variance': np.std(variances),
        'mean_max_dev': np.mean(max_deviations),
        'std_max_dev': np.std(max_deviations)
    }

def load_agent(ckpt_path):
    """Load agent from checkpoint"""
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    return checkpoint['agents']

def get_checkpoint_episodes(exp_dir):
    """Find all checkpoint episodes in directory"""
    episodes = []
    for f in os.listdir(exp_dir):
        if f.startswith('agents_ep') and f.endswith('.ckpt'):
            ep = int(f.replace('agents_ep', '').replace('.ckpt', ''))
            episodes.append(ep)
    return sorted(episodes)

def run_invariance_test(exp_dirs, scenario, continuous, seed=0, n_samples=100):
    """
    Test permutation invariance across checkpoints for multiple experiments.
    
    exp_dirs: dict like {'MLP-MLP': 'path/to/mlp_mlp', 'MLP-GCN': 'path/to/mlp_gcn'}
    """
    results = {name: {'episodes': [], 'variance': [], 'max_dev': []} 
               for name in exp_dirs}
    
    # Setup env once
    env = make_env(scenario, continuous, arglist=None)
    env.seed(seed)
    
    for name, exp_dir in exp_dirs.items():
        print(f"\n{'='*50}")
        print(f"Testing: {name}")
        print('='*50)
        
        episodes = get_checkpoint_episodes(exp_dir)
        print(f"Found checkpoints at episodes: {episodes}")
        
        for ep in episodes:
            ckpt_path = os.path.join(exp_dir, f'agents_ep{ep}.ckpt')
            print(f"  Episode {ep}...", end=' ')
            
            agent = load_agent(ckpt_path)
            
            metrics = test_critic_permutation_invariance(agent, env, n_samples)
            
            results[name]['episodes'].append(ep)
            results[name]['variance'].append(metrics['mean_variance'])
            results[name]['max_dev'].append(metrics['mean_max_dev'])
            
            print(f"Var: {metrics['mean_variance']:.6f}, MaxDev: {metrics['mean_max_dev']:.6f}")
    
    env.close()
    return results

def plot_invariance_results(results, save_path='perm_invariance'):
    """Plot permutation invariance over training"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    colors = {'MLP-MLP': 'tab:blue', 'MLP-GCN': 'tab:orange'}
    
    # Plot variance
    ax1 = axes[0]
    for name, data in results.items():
        ax1.plot(data['episodes'], data['variance'], 'o-', 
                label=name, color=colors.get(name, None), markersize=4, linewidth=1)
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Mean Variance Across Permutations')
    ax1.set_title('Critic Permutation Invariance (Variance)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # Plot max deviation
    ax2 = axes[1]
    for name, data in results.items():
        ax2.plot(data['episodes'], data['max_dev'], 'o-',
                label=name, color=colors.get(name, None), markersize=4, linewidth=1)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Mean Max Deviation Across Permutations')
    ax2.set_title('Critic Permutation Invariance (Max Deviation)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(f'{save_path}.pdf')
    plt.savefig(f'{save_path}.png')
    print(f'\nSaved plots to {save_path}.pdf and {save_path}.png')

if __name__ == '__main__':
    # Configure these paths to match your setup
    exp_dirs = {
        'MLP-MLP': 'ckpt_plot/simple_spread_n3_continuous_actor_mlp_lr_0.0001_critic_mlp_lr_0.001_fixed_lr_batch_size_1024_actor_clip_grad_norm_0.5_seed1',  # Change to your actual paths
        'MLP-GCN': 'ckpt_plot/simple_spread_n3_continuous_actor_mlp_lr_0.0001_critic_gcn_max_lr_0.001_fixed_lr_batch_size_1024_actor_clip_grad_norm_0.5_seed1',
    }
    
    scenario = 'simple_spread_n3'  # Change to your scenario
    continuous = True  # Change if needed
    
    results = run_invariance_test(
        exp_dirs=exp_dirs,
        scenario=scenario,
        continuous=continuous,
        seed=42,
        n_samples=100
    )
    
    plot_invariance_results(results, save_path='perm_invariance_comparison')