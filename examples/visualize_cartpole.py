"""
CartPole環境での学習済みモデルの可視化

学習済みモデルを読み込んで、CartPoleエージェントの動作を可視化します。
"""

import os
import sys
import time
import gymnasium as gym
import numpy as np
from pathlib import Path

# プロジェクトのルートディレクトリをパスに追加
sys.path.insert(0, str(Path(__file__).parent.parent))

from autorl.adapter.cartpole_adapter import CartPoleAdapter
from autorl.executor.dynamic_wrapper import DynamicRewardWrapper
from stable_baselines3 import PPO


def visualize_trained_model(model_path: str, n_episodes: int = 5, render_mode: str = "human"):
    """
    学習済みモデルを可視化する。
    
    Args:
        model_path: 学習済みモデルのパス
        n_episodes: 実行するエピソード数
        render_mode: レンダリングモード ("human" or "rgb_array")
    """
    print("=" * 80)
    print("CartPole 学習済みモデルの可視化")
    print("=" * 80)
    print(f"モデル: {model_path}")
    print(f"エピソード数: {n_episodes}\n")
    
    # モデルの存在確認
    if not os.path.exists(model_path):
        print(f"エラー: モデルファイルが見つかりません: {model_path}")
        return
    
    # 環境の作成（可視化モード）
    env = gym.make("CartPole-v1", render_mode=render_mode)
    
    # モデルの読み込み
    print("モデルを読み込んでいます...")
    model = PPO.load(model_path)
    print("モデルの読み込みが完了しました。\n")
    
    # 統計情報を記録
    episode_rewards = []
    episode_lengths = []
    
    try:
        for episode in range(n_episodes):
            obs, info = env.reset()
            done = False
            episode_reward = 0
            episode_length = 0
            
            print(f"--- エピソード {episode + 1}/{n_episodes} ---")
            
            while not done:
                # モデルで行動を予測
                action, _states = model.predict(obs, deterministic=True)
                
                # 環境でステップを実行
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                episode_length += 1
                
                # 可視化のために少し待つ
                if render_mode == "human":
                    time.sleep(0.02)  # 50 FPS
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            
            print(f"  報酬: {episode_reward:.2f}")
            print(f"  ステップ数: {episode_length}")
            print()
    
    except KeyboardInterrupt:
        print("\n\n中断されました。")
    
    finally:
        env.close()
    
    # 統計情報を表示
    if episode_rewards:
        print("=" * 80)
        print("統計情報")
        print("=" * 80)
        print(f"平均報酬: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
        print(f"最大報酬: {np.max(episode_rewards):.2f}")
        print(f"最小報酬: {np.min(episode_rewards):.2f}")
        print(f"平均ステップ数: {np.mean(episode_lengths):.2f}")
        print("=" * 80)


def visualize_with_custom_reward(n_episodes: int = 5, render_mode: str = "human"):
    """
    カスタム報酬関数を使用して、ランダムエージェントを可視化する（比較用）。
    
    Args:
        n_episodes: 実行するエピソード数
        render_mode: レンダリングモード
    """
    print("=" * 80)
    print("CartPole ランダムエージェント（比較用）")
    print("=" * 80)
    print(f"エピソード数: {n_episodes}\n")
    
    # 環境の作成
    env = gym.make("CartPole-v1", render_mode=render_mode)
    
    # 統計情報を記録
    episode_rewards = []
    episode_lengths = []
    
    try:
        for episode in range(n_episodes):
            obs, info = env.reset()
            done = False
            episode_reward = 0
            episode_length = 0
            
            print(f"--- エピソード {episode + 1}/{n_episodes} ---")
            
            while not done:
                # ランダムな行動を選択
                action = env.action_space.sample()
                
                # 環境でステップを実行
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                episode_length += 1
                
                # 可視化のために少し待つ
                if render_mode == "human":
                    time.sleep(0.02)
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            
            print(f"  報酬: {episode_reward:.2f}")
            print(f"  ステップ数: {episode_length}")
            print()
    
    except KeyboardInterrupt:
        print("\n\n中断されました。")
    
    finally:
        env.close()
    
    # 統計情報を表示
    if episode_rewards:
        print("=" * 80)
        print("統計情報（ランダムエージェント）")
        print("=" * 80)
        print(f"平均報酬: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
        print(f"最大報酬: {np.max(episode_rewards):.2f}")
        print(f"最小報酬: {np.min(episode_rewards):.2f}")
        print(f"平均ステップ数: {np.mean(episode_lengths):.2f}")
        print("=" * 80)


def main():
    """メイン関数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="CartPole学習済みモデルの可視化")
    parser.add_argument(
        "--model",
        type=str,
        default="output/demo/demo_model.zip",
        help="学習済みモデルのパス（デフォルト: output/demo/demo_model.zip）"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="実行するエピソード数（デフォルト: 5）"
    )
    parser.add_argument(
        "--random",
        action="store_true",
        help="ランダムエージェントを実行（比較用）"
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="レンダリングを無効化（統計情報のみ表示）"
    )
    
    args = parser.parse_args()
    
    render_mode = None if args.no_render else "human"
    
    if args.random:
        # ランダムエージェントを実行
        visualize_with_custom_reward(args.episodes, render_mode)
    else:
        # 学習済みモデルを実行
        visualize_trained_model(args.model, args.episodes, render_mode)


if __name__ == "__main__":
    main()
