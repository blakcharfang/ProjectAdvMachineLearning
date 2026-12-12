import copy
import random
import sys
import time
from typing import List
import numpy as np
import gym
import gym_chess 
import torch
import torch.nn as nn
import torch.nn.functional as F
from chess.variant import AtomicBoard

from models.dqn import DQN
from training.epsilon_decay.linear_epsilon_decay import LinearEpsilonDecay
from training.experience_replay.experience_batch import ExperienceBatch
from training.experience_replay.experience_buffer import ExperienceBuffer
from training.experience_replay import *
from utils.environment import ENV_NAME, get_env_action_space, get_legal_actions, get_legal_mask

class DQN_Trainer:
    
    def __init__(
        self, 
        dqn: DQN,
        device: torch.device | str,
        n_episodes: int = 20_000, # 20_000
        experience_buffer_capacity: int = 30_000, # 30_000
        warmup: int = 5_000, # 2_000
        target_sync: int = 100, # 100
        batch_size: int = 64, 
        gamma: float = 0.999,
        epsilon_decay: LinearEpsilonDecay = LinearEpsilonDecay(0.9, 0.05, 18_000), # 18_000
        lr: float = 3e-4, # 3e-3, 5e-3, 1e-2
        max_plies: int = 150
    ) -> None:
        """
        DQN_Trainer constructor

        Parameters
        ----------
        dqn: DQN
            The DQN model to train
        device: torch.device | str
            The computation device
        n_episodes: int
            The number of episodes
        experience_buffer_capacity: int
            The experience buffer capacity
        warmup: int
            The number of experiences that must be in the experience buffer before training
        target_sync: int 
            Episodes interval between each target q-network synchronization with the main DQN model
        gamma: float
            The gamma / discount
        epsilon_decay: LinearEpsilonDecay
            Epsilon decay configuration
        lr: float 
            The learning rate
        max_plies: int
            Maximum number of plies (half-moves) that can be played in a game
        """
        self.dqn = dqn
        self.tqn = copy.deepcopy(self.dqn).eval() # Target Q-Network
        self.optimizer = torch.optim.Adam(params=self.dqn.parameters(), lr=lr)
        self.device = device
        self.n_episodes = n_episodes
        self.experience_buffer = ExperienceBuffer(experience_buffer_capacity)
        self.warmup = warmup
        self.target_sync = target_sync
        self.batch_size = batch_size
        self.gamma = gamma
        self.epsilon_decay = epsilon_decay
        self.max_plies = max_plies
        print(self.gamma)

    @torch.no_grad()
    def select_action(self, current_state: np.ndarray, eps: float, env) -> int:
        """
        Epsilon-greedy action selection 

        Parameters
        ----------
        current_state: np.ndarray
            The current state in the AlphaZero encoding format
        eps: float 
            Epsilon
        env
            The chess environment

        Returns
        -------
        action: int 
            The epsilon-greedy action selection result
        """
        legal_actions = get_legal_actions(env)
        if random.random() < eps:
            return random.choice(legal_actions)
        return self.dqn.get_action(current_state, env)

    def update_tqn(self) -> None:
        """Updates the Target Q-Network"""
        self.tqn.load_state_dict(self.dqn.state_dict())

    def compute_target_q_values(self, next_states: torch.Tensor, next_masks: torch.BoolTensor) -> torch.Tensor:
        """
        Computes the target q-values from the batch's current_states

        Parameters
        ----------
        current_states: torch.Tensor
            The current states
        next_masks: torch.BoolTensor
            The legal actions masks for the next state

        Returns
        -------
        target_q_values: torch.Tensor 
            The target q-values
        """

        target_q_values = self.tqn(next_states).masked_fill(~next_masks, -1e9).max(dim=1).values
        return target_q_values

    def train_step(self) -> float:
        """
        The train step used in self-play training. Uses negamax.

        Returns
        -------
        loss: float
            The loss of the train step
        """
        current_states, actions, rewards, next_states, end_flags, next_masks = self.experience_buffer.sample(self.batch_size, self.device)
        with torch.no_grad():
            target_q_values = self.compute_target_q_values(next_states, next_masks)
            y = rewards - self.gamma * target_q_values * (~end_flags)
        q_values = self.dqn(current_states).gather(1, actions[:, None].long()).squeeze(1)
        loss = F.l1_loss(q_values, y)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.dqn.parameters(), 10.0)
        self.optimizer.step()
        return loss.item()

    def log(self, ep: int, plies: int, losses: List[float], eps: float, t0: float, log_file="logs.txt") -> None:
        """Logger"""
        ml = np.mean(losses) if losses else float("nan")
        log = (
            f"ep {ep:<5}: {plies:<3} plies, eps {eps:>6.2f}, loss {ml:.4f}, "
            f"buffer {len(self.experience_buffer):>5}, t {time.time() - t0:.0f}s"
        )
        with open(log_file, 'a') as f:
            f.write(log + "\n")
        sys.stdout.write('\r'+log)

    def train(self) -> None:
        """Trains the model using self-play"""
        env = gym.make(ENV_NAME)
        t0 = time.time()
        self.dqn.to(self.device)
        self.tqn.to(self.device)

        for ep in range(1, self.n_episodes + 1):
            atomic_board = AtomicBoard()
            current_state = env.reset(board=atomic_board)
            losses = []
            eps = self.epsilon_decay.update_eps(ep)

            for ply in range(self.max_plies):
                white_to_move = env.unwrapped._board.turn

                action = self.select_action(current_state, eps, env)

                next_state, raw_reward, done, _ = env.step(action)
                reward = raw_reward if white_to_move else -raw_reward

                truncated = (not done) and (ply == self.max_plies - 1)
                if truncated:
                    done, reward = True, 0.0 # draw 

                next_mask = get_legal_mask(env).numpy() if not done else\
                            np.zeros(get_env_action_space(), dtype=bool)
                self.experience_buffer.add(current_state, action, reward, next_state, done, next_mask)
                current_state = next_state

                if len(self.experience_buffer) >= self.warmup:
                    loss = self.train_step()
                    losses.append(loss)
                if done:
                    break

            self.log(ep, ply, losses, eps, t0)

            if ep % self.target_sync == 0:
                self.update_tqn()


    def save_model(self, save_path: str = "dqn.pth") -> None:
        """
        Saves the model at the desired path

        Parameters
        ----------
        save_path: str 
            The path where the model will be saved
        """
        torch.save(self.dqn.state_dict(), save_path)

