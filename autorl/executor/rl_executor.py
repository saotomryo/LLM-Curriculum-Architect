"""
Layer 4: Body Layer - RL Executor

強化学習の実行を管理するモジュール。
Stable Baselines 3を使用して学習を実行する。
"""

import os
from typing import Dict, Any, Optional
from pathlib import Path
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
import numpy as np

from autorl.adapter.base import SemanticAdapter
from autorl.executor.dynamic_wrapper import DynamicRewardWrapper


class TrainingCallback(BaseCallback):
    """学習中の統計情報を収集するコールバック。"""
    
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_episode_reward = 0
        self.current_episode_length = 0
    
    def _on_step(self) -> bool:
        """各ステップで呼ばれる。"""
        # 報酬を累積
        self.current_episode_reward += self.locals['rewards'][0]
        self.current_episode_length += 1
        
        # エピソード終了時
        if self.locals['dones'][0]:
            self.episode_rewards.append(self.current_episode_reward)
            self.episode_lengths.append(self.current_episode_length)
            self.current_episode_reward = 0
            self.current_episode_length = 0
        
        return True
    
    def get_statistics(self) -> Dict[str, float]:
        """統計情報を取得。"""
        if not self.episode_rewards:
            return {
                "mean_reward": 0.0,
                "std_reward": 0.0,
                "mean_length": 0.0,
                "num_episodes": 0
            }
        
        return {
            "mean_reward": np.mean(self.episode_rewards),
            "std_reward": np.std(self.episode_rewards),
            "mean_length": np.mean(self.episode_lengths),
            "num_episodes": len(self.episode_rewards)
        }


class RLExecutor:
    """
    強化学習の実行を管理するクラス。
    
    Stable Baselines 3のPPOアルゴリズムを使用して学習を実行する。
    """
    
    def __init__(
        self,
        env: gym.Env,
        output_dir: str = "./output",
        algorithm: str = "PPO"
    ):
        """
        Args:
            env: 学習環境
            output_dir: モデルとログの保存先ディレクトリ
            algorithm: 使用する強化学習アルゴリズム（現在はPPOのみサポート）
        """
        self.base_env = env
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.algorithm = algorithm
        self.model: Optional[PPO] = None
        self.current_checkpoint = None
    
    def train(
        self,
        reward_code: str,
        adapter: SemanticAdapter,
        total_timesteps: int = 10000,
        hyperparameters: Optional[Dict[str, Any]] = None,
        network_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        カスタム報酬関数を使用して学習を実行する。
        
        Args:
            reward_code: LLMが生成した報酬関数のコード
            adapter: 観測値を変換するアダプター
            total_timesteps: 学習ステップ数
            hyperparameters: PPOのハイパーパラメータ（オプション）
            network_config: LLMが生成したネットワーク構成（オプション）
            
        Returns:
            学習結果の統計情報
        """
        # デフォルトのハイパーパラメータ
        default_params = {
            "learning_rate": 3e-4,
            "n_steps": 2048,
            "batch_size": 64,
            "n_epochs": 10,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": 0.0,
            "verbose": 1
        }
        
        if hyperparameters:
            default_params.update(hyperparameters)
        
        # 環境をラップ
        wrapped_env = DynamicRewardWrapper(
            self.base_env,
            reward_code,
            adapter,
            safe_mode=True
        )
        
        # Monitorでラップ（統計情報の収集用）
        monitored_env = Monitor(wrapped_env)
        
        # VecEnvに変換（SB3の要件）
        vec_env = DummyVecEnv([lambda: monitored_env])
        
        # モデルの作成または読み込み
        if self.model is None or self.current_checkpoint is None:
            if network_config:
                # LLMが提案したネットワーク構成を使用
                print(f"動的ネットワーク構成を適用します: {network_config}")
                
                # 活性化関数の取得
                activation_fn = self._get_activation_fn(network_config.get("activation_fn", "tanh"))
                
                # ポリシー引数の構築
                policy_kwargs = {
                    "net_arch": network_config.get("net_arch", [64, 64]),
                    "activation_fn": activation_fn,
                }
                
                # 学習率の上書き（network_configにある場合）
                if "learning_rate" in network_config:
                    default_params["learning_rate"] = network_config["learning_rate"]
                
                # モデルの作成
                policy_type = network_config.get("policy_type", "MlpPolicy")
                self.model = PPO(policy_type, vec_env, policy_kwargs=policy_kwargs, **default_params)
            else:
                # デフォルト構成を使用
                self.model = PPO("MlpPolicy", vec_env, **default_params)
        else:
            # 既存のモデルを読み込んで継続学習
            self.model.set_env(vec_env)
            
        # コールバックの設定
        training_callback = TrainingCallback()
        
        # 学習実行
        print(f"学習を開始します（{total_timesteps}ステップ）...")
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=training_callback,
            reset_num_timesteps=False  # 継続学習の場合はFalse
        )
        
        # 統計情報を収集
        training_stats = training_callback.get_statistics()
        reward_stats = wrapped_env.get_reward_statistics()
        
        results = {
            "training_stats": training_stats,
            "reward_stats": reward_stats,
            "total_timesteps": total_timesteps,
        }
        
        print(f"学習完了: 平均報酬={training_stats['mean_reward']:.2f}, "
              f"エピソード数={training_stats['num_episodes']}")
        
        return results
            
    def _get_activation_fn(self, name: str):
        """活性化関数の名前からPyTorchのクラスを取得"""
        import torch.nn as nn
        
        mapping = {
            "tanh": nn.Tanh,
            "relu": nn.ReLU,
            "elu": nn.ELU,
            "leaky_relu": nn.LeakyReLU,
            "sigmoid": nn.Sigmoid
        }
        return mapping.get(name.lower(), nn.Tanh)
    
    def save_checkpoint(self, name: str = "best_model") -> str:
        """
        現在のモデルをチェックポイントとして保存する。
        
        Args:
            name: チェックポイント名
            
        Returns:
            保存先のパス
        """
        if self.model is None:
            raise ValueError("保存するモデルがありません。先に学習を実行してください。")
        
        checkpoint_path = self.output_dir / f"{name}.zip"
        self.model.save(checkpoint_path)
        self.current_checkpoint = str(checkpoint_path)
        
        print(f"モデルを保存しました: {checkpoint_path}")
        return str(checkpoint_path)
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        保存されたモデルを読み込む。
        
        Args:
            checkpoint_path: チェックポイントのパス
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"チェックポイントが見つかりません: {checkpoint_path}")
        
        self.model = PPO.load(checkpoint_path)
        self.current_checkpoint = checkpoint_path
        
        print(f"モデルを読み込みました: {checkpoint_path}")
    
    def evaluate(
        self,
        n_episodes: int = 10,
        render: bool = False
    ) -> Dict[str, float]:
        """
        現在のモデルを評価する。
        
        Args:
            n_episodes: 評価エピソード数
            render: 描画するかどうか
            
        Returns:
            評価結果の統計情報
        """
        if self.model is None:
            raise ValueError("評価するモデルがありません。")
        
        episode_rewards = []
        episode_lengths = []
        
        for episode in range(n_episodes):
            obs, info = self.base_env.reset()
            done = False
            episode_reward = 0
            episode_length = 0
            
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = self.base_env.step(action)
                done = terminated or truncated
                episode_reward += reward
                episode_length += 1
                
                if render:
                    self.base_env.render()
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
        
        return {
            "mean_reward": np.mean(episode_rewards),
            "std_reward": np.std(episode_rewards),
            "mean_length": np.mean(episode_lengths),
            "num_episodes": n_episodes
        }
