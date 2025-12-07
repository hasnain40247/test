
import random
import numpy as np
import torch
import os
import time
import torch.multiprocessing as mp
from multiprocessing import Queue
from multiprocessing.sharedctypes import Value

from maddpg.utils import make_env, sample_action_n, gen_n_actions, gen_action_range
from maddpg.utils import copy_actor_policy
from maddpg.eval import eval_model_q
from maddpg.ddpg_vec import hard_update
from maddpg.replay_memory import MAReplayMemory
from maddpg.simple_ddpg import DDPG

from dataclasses import dataclass, field, asdict

from tqdm import tqdm

APPENDIX_REF = "refer appendix"

# Allowed configurations
SCENARIOS = [
    "simple_spread_n3", "simple_spread_n6",
    "simple_coop_push_n3", "simple_coop_push_n6",
    "simple_tag_n3", "simple_tag_n6"
]

ACTOR_TYPES = ["mlp", "gcn_max", "segnn"]
CRITIC_TYPES = ["mlp", "segnn"]


@dataclass
class Config:
    # Environment
    scenario: str = "simple_spread_n3"
    continuous: bool = True
    gamma: float = 0.95
    num_steps: int = 25
    seed: int = 1

    # Actor
    actor_type: str = "egnn"
    actor_hidden_size: int = 128

    # Critic
    critic_type: str = "mlp"
    critic_hidden_size: int = 128
    lmax_attr: int = 3
    node_input_type: str = ''

    # Optimization
    train_noise: bool = False
    target_update_mode: str = 'soft'
    tau: float = 0.01
    num_episodes: int = 52000
    replay_size: int = 1000000
    batch_size: int = 1024
    steps_per_actor_update: int = 100
    steps_per_critic_update: int = 100
    actor_updates_per_step: int = 8
    critic_updates_per_step: int = 8
    actor_lr: float = 1e-4
    actor_clip_grad_norm: float = 0.5
    critic_lr: float =  1e-3
    fixed_lr: bool = True

    # Exploration noise
    n_exploration_eps: int = 25000
    init_noise_scale: float = 0.3
    final_noise_scale: float = 0.0

    # Eval
    eval_freq: int = 1000
    num_eval_runs: int = 200

    # Logging
    save_dir: str = "./ckpt_plot2"

    # Compute
    cuda: bool = True

    # Auto-generated
    exp_name: str = field(init=False)

    def __post_init__(self):
        # Validate scenario
        if self.scenario not in SCENARIOS:
            raise ValueError(f"Invalid scenario: {self.scenario}")

        # # Enforce special rule for simple_spread_n3
        # if self.scenario == "simple_spread_n3":
        #     self.actor_type = "mlp"
        #     self.critic_type = "mlp"

        # Build experiment name (same as CLI version)
        self.exp_name = (
            f"{self.scenario}_"
            f"{'continuous' if self.continuous else 'discrete'}"
            f"_actor_{self.actor_type}_lr_{self.actor_lr}"
            f"_critic_{self.critic_type}_lr_{self.critic_lr}"
            f"{'_fixed_lr' if self.fixed_lr else ''}"
            f"_batch_size_{self.batch_size}"
            f"_actor_clip_grad_norm_{self.actor_clip_grad_norm}"
            f"_seed{self.seed}"
        )

    def print(self):
        print("=================Arguments==================")
        for k, v in asdict(self).items():
            print(f"{k}: {v}")
        print("========================================")


if __name__ == '__main__':
    args = Config()
    print(args)

    torch.set_num_threads(1)
    device = torch.device("cuda:0" if torch.cuda.is_available() and args.cuda else "cpu")

    # env
    env = make_env(args.scenario, args.continuous, arglist=None)
    scenario, world = env.scenario, env.world
    env.n_agent = n_agent = env.n
    env.n_actions = n_actions = gen_n_actions(env.action_space)
    n_action = n_actions[0]
    env.action_range = action_range = gen_action_range(env.action_space)
    obs_dims = [env.observation_space[i].shape[0] for i in range(n_agent)]
    obs_dim = obs_dims[0]
    obs_dims.insert(0, 0)
    obs_n, info = env.reset()
    sample_action_n = sample_action_n(env.action_space)
 
    env.seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # E3DDPG agent, eval_agent
    agent = DDPG(
        gamma=args.gamma,
        continuous=args.continuous,
        obs_dim=obs_dim,
        n_action=n_action,
        n_agent=n_agent,
        obs_dims=obs_dims,
        action_range=action_range,
        actor_type=args.actor_type, critic_type=args.critic_type,
        actor_hidden_size=args.actor_hidden_size,
        critic_hidden_size=args.critic_hidden_size,
        actor_lr=args.actor_lr, critic_lr=args.critic_lr,
        fixed_lr=args.fixed_lr, num_episodes=args.num_episodes,
        train_noise=args.train_noise,
        target_update_mode=args.target_update_mode, tau=args.tau,
        device=device,
    )
    if args.actor_type != 'emlp':
        eval_agent = DDPG(
            gamma=args.gamma,
            continuous=args.continuous,
            obs_dim=obs_dim,
            n_action=n_action,
            n_agent=n_agent,
            obs_dims=obs_dims,
            action_range=action_range,
            actor_type=args.actor_type, critic_type=args.critic_type,
            actor_hidden_size=args.actor_hidden_size,
            critic_hidden_size=args.critic_hidden_size,
            actor_lr=args.actor_lr, critic_lr=args.critic_lr,
            fixed_lr=args.fixed_lr, num_episodes=args.num_episodes,
            train_noise=args.train_noise,
            target_update_mode=args.target_update_mode, tau=args.tau,
            device='cpu'
        )
    else:
        eval_agent = None  # Will be created in eval process
    # eval_agent = DDPG(
    #     gamma=args.gamma,
    #     continuous=args.continuous,
    #     obs_dim=obs_dim,
    #     n_action=n_action,
    #     n_agent=n_agent,
    #     obs_dims=obs_dims,
    #     action_range=action_range,
    #     actor_type=args.actor_type, critic_type=args.critic_type,
    #     actor_hidden_size=args.actor_hidden_size,
    #     critic_hidden_size=args.critic_hidden_size,
    #     actor_lr=args.actor_lr, critic_lr=args.critic_lr,
    #     fixed_lr=args.fixed_lr, num_episodes=args.num_episodes,
    #     train_noise=args.train_noise,
    #     target_update_mode=args.target_update_mode, tau=args.tau,
    #     device='cpu'
    # )

    # replay
    memory = MAReplayMemory(args.replay_size)

    rewards = []
    total_numsteps = 0
    updates = 0
    exp_save_dir = os.path.join(args.save_dir, args.exp_name)
    os.makedirs(exp_save_dir, exist_ok=True)

    test_q = Queue()
    done_training = Value('i', False)
    p = mp.Process(target=eval_model_q, args=(test_q, done_training, args))
    p.start()

    start_time = time.time()

    if args.actor_type != 'emlp':
        copy_actor_policy(agent, eval_agent)
        tr_log = {
            'exp_save_dir': exp_save_dir,
            'total_numsteps': total_numsteps,
            'i_episode': 0, 'start_time': start_time,
            'value_loss': None, 'policy_loss': None,
        }
        test_q.put([eval_agent, tr_log])
    else:
        # For EMLP, save state dict and send None
        tr_log = {
            'exp_save_dir': exp_save_dir,
            'total_numsteps': total_numsteps,
            'i_episode': 0, 'start_time': start_time,
            'value_loss': None, 'policy_loss': None,
        }
        actor_path = os.path.join(exp_save_dir+"/temps/", f'temp_actor_ep{0}.pt')

        torch.save(agent.actor.state_dict(), actor_path)
        tr_log['actor_path'] = actor_path  # Pass the path in tr_log
        test_q.put([None, tr_log])
 


    for i_episode in tqdm(range(args.num_episodes)):
        obs_n, info = env.reset()

        episode_reward = 0
        episode_step = 0
        agents_rew = [[] for _ in range(n_agent)]

        if env.continuous:
            explr_pct_remaining = max(0, args.n_exploration_eps - i_episode) / args.n_exploration_eps
            agent.scale_noise(args.final_noise_scale + (args.init_noise_scale - args.final_noise_scale) * explr_pct_remaining)
            agent.reset_noise()

        while True:
            action_n = agent.select_action(
                np.array(obs_n),
                action_noise=True, param_noise=False
            ).squeeze().cpu().numpy()
         
            state = info['state']
            next_obs_n, reward_n, done_n, info = env.step(action_n)
            next_state = info['state']
            total_numsteps += 1
            episode_step += 1
            terminal = (episode_step >= args.num_steps)

            memory.push(
                state,
                np.array(obs_n),
                action_n,
                np.array([not done for done in done_n]),
                next_state,
                np.array(next_obs_n),
                np.array(reward_n),
            )

            for i, r in enumerate(reward_n):
                agents_rew[i].append(r)
            episode_reward += np.sum(reward_n)
            obs_n = next_obs_n

            if len(memory) > args.batch_size:
                if total_numsteps % args.steps_per_actor_update == 0:
                    for _ in range(args.actor_updates_per_step):
                        batch = memory.sample(args.batch_size)
                        policy_loss = agent.update_actor_parameters(batch)
                    # print(f'episode {i_episode}, p loss {policy_loss}, p_lr {agent.actor_optim.param_groups[0]["lr"]}')
                if total_numsteps % args.steps_per_critic_update == 0:
                    value_losses = []
                    for _ in range(args.critic_updates_per_step):
                        batch = memory.sample(args.batch_size)
                        value_losses.append(agent.update_critic_parameters(batch, i))
                    value_loss = np.mean(value_losses)
                    # print(f'episode {i_episode}, q loss {value_loss}, q_lr {agent.critic_optim.param_groups[0]["lr"]}')
                    if args.target_update_mode == 'episodic':
                        hard_update(agent.critic_target, agent.critic)

            if done_n[0] or terminal:
                episode_step = 0
                break

        if not args.fixed_lr:
            agent.adjust_lr(i_episode)

        rewards.append(episode_reward)

        if (i_episode + 1) % args.eval_freq == 0:
            
            tr_log = {
                'exp_save_dir': exp_save_dir,
                'total_numsteps': total_numsteps,
                'i_episode': i_episode, 'start_time': start_time,
                'value_loss': value_loss, 'policy_loss': policy_loss
            }
            # test_q.put([eval_agent, tr_log])
            if args.actor_type == 'emlp':
                actor_path = os.path.join(exp_save_dir+"/temps/", f'temp_actor_ep{i_episode}.pt')
                torch.save(agent.actor.state_dict(), actor_path)
                tr_log['actor_path'] = actor_path  # Pass the path in tr_log
                test_q.put([None, tr_log])
            else:
                copy_actor_policy(agent, eval_agent)
                test_q.put([eval_agent, tr_log])
            

    env.close()
    time.sleep(5)
    done_training.value = True