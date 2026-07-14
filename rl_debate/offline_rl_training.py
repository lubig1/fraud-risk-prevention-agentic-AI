"""
Offline RL Training for Debate Analysis
Implements both Behavior Cloning (BC) and Conservative Q-Learning (CQL)
for learning optimal stopping policies from debate trajectories.
"""

import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pickle
import os
from tqdm import tqdm
from typing import List, Tuple, Dict

# Neural Network Models
class PolicyNet(nn.Module):
    """
    Policy Network for Behavior Cloning
    Maps states to action logits
    """
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Forward pass to get action logits"""
        return self.net(obs)

class QNet(nn.Module):
    """
    Q-Network for Conservative Q-Learning
    Maps states to Q-values for each action
    """
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Forward pass to get Q-values"""
        return self.net(obs)

def prepare_data(trajectory_file: str, train_ratio: float = 0.8):
    """
    Load and prepare data for training.
    
    Args:
        trajectory_file: Path to trajectory pickle file
        train_ratio: Fraction of data to use for training
        
    Returns:
        training_samples: List of (state, action, reward, next_state, done) tuples
        validation_samples: List of validation samples
        eval_trajectories: List of complete trajectories for evaluation
    """
    # Load trajectories
    print(f"Loading trajectories from {trajectory_file}")
    with open(trajectory_file, 'rb') as f:
        loaded_trajectories = pickle.load(f)
    
    num_training_trajs = int(train_ratio * len(loaded_trajectories))
    print(f"Total trajectories: {len(loaded_trajectories)}")
    print(f"Training trajectories: {num_training_trajs}")
    
    # Prepare training samples
    training_samples = []
    for i in range(num_training_trajs):
        trajectory = loaded_trajectories[i]
        # Process each state in trajectory except last
        for j in range(len(trajectory)-1):
            # Add terminal transition for stop action
            training_samples.append((
                trajectory[j][0],    # state
                0,                   # stop action
                trajectory[j][2],    # reward
                trajectory[j][0],    # next state (same as current for terminal)
                True                 # done
            ))
            # Add non-terminal transition for continue action
            training_samples.append((
                trajectory[j][0],      # state
                1,                     # continue action
                0,                     # immediate reward
                trajectory[j+1][0],    # next state
                False                  # not done
            ))
        # Add final state
        training_samples.append((
            trajectory[-1][0],     # final state
            0,                     # stop action
            trajectory[-1][2],     # final reward
            trajectory[-1][0],     # next state (same as current)
            True                   # done
        ))
    
    # Prepare validation samples and evaluation trajectories
    validation_samples = []
    eval_trajectories = []
    for i in range(num_training_trajs, len(loaded_trajectories)):
        trajectory = loaded_trajectories[i]
        eval_trajectories.append(trajectory)
        # Same process as training samples
        for j in range(len(trajectory)-1):
            validation_samples.append((
                trajectory[j][0], 0, trajectory[j][2], 
                trajectory[j][0], True
            ))
            validation_samples.append((
                trajectory[j][0], 1, 0, 
                trajectory[j+1][0], False
            ))
        validation_samples.append((
            trajectory[-1][0], 0, trajectory[-1][2], 
            trajectory[-1][0], True
        ))
    
    print(f"Created {len(training_samples)} training samples")
    print(f"Created {len(validation_samples)} validation samples")
    print(f"Reserved {len(eval_trajectories)} trajectories for evaluation")
    
    return training_samples, validation_samples, eval_trajectories


def sample_minibatch(training_samples: list, batch_size: int, device: torch.device):
    """
    Sample a minibatch of transitions from training data.
    
    Args:
        training_samples: List of (state, action, reward, next_state, done) tuples
        batch_size: Number of samples in batch
        device: torch device for tensors
    
    Returns:
        Tuple of (obs, actions, rewards, next_obs, dones) as tensors
    """
    N = len(training_samples)
    idx = np.random.randint(0, N, size=batch_size)
    
    # Convert samples to tensors
    obs = torch.from_numpy(
        np.array([training_samples[i][0] for i in idx])
    ).to(device)
    actions = torch.from_numpy(
        np.array([training_samples[i][1] for i in idx])
    ).to(device)
    rewards = torch.from_numpy(
        np.array([training_samples[i][2] for i in idx])
    ).to(device)
    next_obs = torch.from_numpy(
        np.array([training_samples[i][3] for i in idx])
    ).to(device)
    dones = torch.from_numpy(
        np.array([int(training_samples[i][4]) for i in idx])
    ).to(device)
    
    return obs, actions, rewards, next_obs, dones

def evaluate_policy(policy_net: nn.Module, eval_trajectories: list, 
                   stop_action_id: int, device: torch.device) -> float:
    """
    Evaluate policy network on trajectories.
    
    Args:
        policy_net: Policy network to evaluate
        eval_trajectories: List of evaluation trajectories
        stop_action_id: ID of the stop action
        device: torch device
    
    Returns:
        float: Accuracy of stopping at optimal points
    """
    policy_net.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for traj in eval_trajectories:
            # Find ground truth optimal stopping point
            rewards = [r for (_, _, r) in traj]
            max_r = max(rewards)
            gt_stop_idx = rewards.index(max_r)
            
            # Find policy's stopping point
            pred_stop_idx = None
            for t, (s, _, _) in enumerate(traj):
                state_tensor = torch.tensor(
                    s, dtype=torch.float32, device=device
                ).unsqueeze(0)
                
                if isinstance(policy_net, PolicyNet):
                    # For BC policy
                    logits = policy_net(state_tensor)
                    action = torch.argmax(logits, dim=1).item()
                else:
                    # For CQL Q-network
                    q_values = policy_net(state_tensor)
                    action = torch.argmax(q_values, dim=1).item()
                
                if action == stop_action_id:
                    pred_stop_idx = t
                    break
            
            # If never stopped, consider last state as stopping point
            if pred_stop_idx is None:
                pred_stop_idx = len(traj) - 1
                
            if pred_stop_idx == gt_stop_idx:
                correct += 1
            total += 1
    
    accuracy = correct / total if total > 0 else 0.0
    print(f"Evaluation accuracy: {accuracy*100:.2f}% ({correct}/{total})")
    policy_net.train()
    return accuracy

def soft_update(source: nn.Module, target: nn.Module, tau: float):
    """
    Soft update target network parameters using polyak averaging.
    
    Args:
        source: Source network
        target: Target network
        tau: Update factor
    """
    with torch.no_grad():
        for p_src, p_tgt in zip(source.parameters(), target.parameters()):
            p_tgt.data.mul_(1.0 - tau).add_(p_src.data, alpha=tau)

def train_bc(config: dict):
    """
    Train using Behavior Cloning.
    
    Args:
        config: Dictionary containing training configuration
    
    Returns:
        PolicyNet: Trained policy network
    """
    print("\nStarting Behavior Cloning Training...")
    
    # Set random seeds
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    random.seed(config['seed'])
    
    # Prepare data
    training_samples, validation_samples, eval_trajectories = prepare_data(
        config['data_path'], 
        config['train_ratio']
    )
    
    # Initialize model and optimizer
    policy_net = PolicyNet(config['obs_dim'], config['n_actions']).to(config['device'])
    optimizer = optim.Adam(policy_net.parameters(), lr=config['lr'])
    criterion = nn.CrossEntropyLoss()
    
    best_accuracy = 0.0
    
    # Training loop
    for it in range(config['n_updates']):
        # Sample batch
        obs, actions, _, _, _ = sample_minibatch(
            training_samples, 
            config['batch_size'], 
            config['device']
        )
        
        # Forward pass
        logits = policy_net(obs)
        loss = criterion(logits, actions)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Periodic evaluation
        if it % config['print_every'] == 0 or it == config['n_updates'] - 1:
            print(f"\nIteration {it}/{config['n_updates']}")
            print(f"BC Loss: {loss.item():.6f}")
            
            accuracy = evaluate_policy(
                policy_net, 
                eval_trajectories, 
                config['stop_action_id'], 
                config['device']
            )
            
            # Save best model
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                os.makedirs(config['out_dir'], exist_ok=True)
                torch.save(
                    policy_net.state_dict(),
                    os.path.join(config['out_dir'], "bc_best.pth")
                )
                print(f"New best model saved with accuracy: {best_accuracy*100:.2f}%")
    
    print("\nBC Training completed!")
    return policy_net


def train_cql(config: dict):
    """
    Train using Conservative Q-Learning.
    
    Args:
        config: Dictionary containing training configuration
    
    Returns:
        QNet: Trained Q-network
    """
    print("\nStarting Conservative Q-Learning Training...")
    
    # Set random seeds
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    random.seed(config['seed'])
    
    # Prepare data
    training_samples, validation_samples, eval_trajectories = prepare_data(
        config['data_path'], 
        config['train_ratio']
    )
    
    # Initialize Q-networks and target network
    q_net = QNet(config['obs_dim'], config['n_actions']).to(config['device'])
    target_q = QNet(config['obs_dim'], config['n_actions']).to(config['device'])
    target_q.load_state_dict(q_net.state_dict())
    
    optimizer = optim.Adam(q_net.parameters(), lr=config['lr'])
    best_accuracy = 0.0
    
    # Training loop
    for it in range(config['n_updates']):
        # Sample batch
        obs, actions, rewards, next_obs, dones = sample_minibatch(
            training_samples, 
            config['batch_size'], 
            config['device']
        )
        
        # Compute current Q-values
        q_values = q_net(obs)
        q_values_for_actions = q_values.gather(1, actions.view(-1, 1)).squeeze(1)
        
        # Compute target Q-values
        with torch.no_grad():
            next_q_values = target_q(next_obs)
            max_next_q_values, _ = torch.max(next_q_values, dim=1)
            target_q_values = rewards + config['gamma'] * (1.0 - dones) * max_next_q_values
        
        # Compute TD loss
        td_loss = torch.nn.functional.mse_loss(q_values_for_actions, target_q_values)
        
        # Compute CQL loss (conservative regularization)
        logsumexp = torch.logsumexp(q_values, dim=1)
        cql_loss = (logsumexp - q_values_for_actions).mean()
        cql_regularized_loss = config['min_q_weight'] * cql_loss
        
        # Total loss
        total_loss = td_loss + cql_regularized_loss
        
        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        # Soft update target network
        soft_update(q_net, target_q, config['tau'])
        
        # Periodic evaluation
        if it % config['print_every'] == 0 or it == config['n_updates'] - 1:
            print(f"\nIteration {it}/{config['n_updates']}")
            print(f"TD Loss: {td_loss.item():.6f}")
            print(f"CQL Loss: {cql_regularized_loss.item():.6f}")
            print(f"Total Loss: {total_loss.item():.6f}")
            
            accuracy = evaluate_policy(
                q_net, 
                eval_trajectories, 
                config['stop_action_id'], 
                config['device']
            )
            
            # Save best model
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                os.makedirs(config['out_dir'], exist_ok=True)
                torch.save(
                    {
                        "q_net": q_net.state_dict(),
                        "target_q": target_q.state_dict(),
                        "optimizer": optimizer.state_dict(),
                    },
                    os.path.join(config['out_dir'], "cql_best.pth")
                )
                print(f"New best model saved with accuracy: {best_accuracy*100:.2f}%")
    
    print("\nCQL Training completed!")
    return q_net

def main():
    """
    Main execution function.
    Sets up configuration and runs either BC or CQL training based on arguments.
    """
    # Basic configuration
    base_config = {
        'data_path': 'rl_debate_trajectories.pkl',
        'out_dir': './ckpts',
        'device': torch.device("cuda:1" if torch.cuda.is_available() else "cpu"),
        'obs_dim': 768 * 2,  # BERT embedding dimension * 2
        'n_actions': 2,      # continue (0) or stop (1)
        'train_ratio': 0.8,
        'print_every': 200,
        'stop_action_id': 1,
    }
    
    # BC-specific configuration
    bc_config = {
        **base_config,
        'n_updates': 100000,
        'batch_size': 1024,
        'lr': 3e-5,
        'seed': 0,
    }
    
    # CQL-specific configuration
    cql_config = {
        **base_config,
        'n_updates': 50000,
        'batch_size': 512,
        'lr': 3e-5,
        'min_q_weight': 5.0,
        'tau': 0.005,
        'gamma': 0.99,
        'seed': 0,
    }
    
    # Parse command line argument for algorithm choice
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--algo', type=str, choices=['bc', 'cql'], required=True,
                      help='Choose algorithm: bc (Behavior Cloning) or cql (Conservative Q-Learning)')
    args = parser.parse_args()
    
    # Run selected algorithm
    if args.algo == 'bc':
        print("Running Behavior Cloning...")
        model = train_bc(bc_config)
    else:
        print("Running Conservative Q-Learning...")
        model = train_cql(cql_config)

if __name__ == "__main__":
    main()

    #Usage: python debate_rl.py --algo bc [OR] python debate_rl.py --algo cql