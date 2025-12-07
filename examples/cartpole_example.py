"""
CartPole環境でのAutoRL-Agentの使用例

このスクリプトは、AutoRL-Agentを使用してCartPole環境で
自律的に学習を行う方法を示します。
"""

import os
import gymnasium as gym
from autorl.orchestrator.manager import AutoRLManager
from autorl.adapter.cartpole_adapter import CartPoleAdapter
from autorl.brain.llm_client import GeminiClient


def main():
    """メイン関数"""
    
    # APIキーの確認
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("警告: GOOGLE_API_KEY環境変数が設定されていません。")
        print("以下のコマンドで設定してください:")
        print("  export GOOGLE_API_KEY='your-api-key'")
        print("\nデモモードで実行します（LLMを使用しない簡易版）")
        run_demo_mode()
        return
    
    # 環境の作成
    print("CartPole環境を作成しています...")
    env = gym.make("CartPole-v1")
    
    # アダプターの作成
    print("CartPoleAdapterを初期化しています...")
    adapter = CartPoleAdapter()
    
    # LLMクライアントの作成
    print("Gemini APIクライアントを初期化しています...")
    llm_client = GeminiClient(api_key=api_key, model_name="gemini-pro")
    
    # AutoRLマネージャーの作成
    print("AutoRLManagerを初期化しています...")
    manager = AutoRLManager(
        env=env,
        adapter=adapter,
        llm_client=llm_client,
        output_dir="./output/cartpole_example",
        total_timesteps_per_task=10000
    )
    
    # 大きな目標を設定して実行
    grand_goal = "カートポールを200ステップ以上バランスさせる"
    print(f"\n目標: {grand_goal}")
    print("学習を開始します...\n")
    
    try:
        manager.run(grand_goal)
        print("\n学習が完了しました！")
    except KeyboardInterrupt:
        print("\n\n学習が中断されました。")
    except Exception as e:
        print(f"\nエラーが発生しました: {e}")
        import traceback
        traceback.print_exc()
    finally:
        env.close()


def run_demo_mode():
    """
    デモモード: LLMを使用せずに、事前定義された報酬関数で学習を実行
    """
    print("\n" + "=" * 80)
    print("デモモード: 事前定義された報酬関数で学習を実行します")
    print("=" * 80 + "\n")
    
    from autorl.executor.rl_executor import RLExecutor
    from autorl.executor.dynamic_wrapper import DynamicRewardWrapper
    
    # 環境とアダプターの作成
    env = gym.make("CartPole-v1")
    adapter = CartPoleAdapter()
    
    # 事前定義された報酬関数
    reward_code = """
def compute_reward(state: dict, action: int) -> float:
    \"\"\"
    シンプルな報酬関数:
    - ポールが垂直に近いほど高い報酬
    - カートが中心に近いほど高い報酬
    \"\"\"
    reward = 0.0
    
    # ポールを垂直に保つことに報酬（最大1.0）
    reward += 1.0 - state["pole_angle_abs"]
    
    # カートを中心に保つことに報酬
    reward -= 0.1 * (state["cart_position"] ** 2)
    
    # ポールが垂直に近い場合はボーナス
    if state["is_upright"] > 0.5:
        reward += 0.5
    
    return reward
"""
    
    print("使用する報酬関数:")
    print("-" * 80)
    print(reward_code)
    print("-" * 80 + "\n")
    
    # 実行エンジンの作成
    executor = RLExecutor(env, output_dir="./output/demo")
    
    # 学習実行
    print("学習を開始します（10000ステップ）...\n")
    try:
        results = executor.train(
            reward_code=reward_code,
            adapter=adapter,
            total_timesteps=10000
        )
        
        print("\n" + "=" * 80)
        print("学習結果:")
        print("=" * 80)
        print(f"平均報酬: {results['training_stats']['mean_reward']:.2f}")
        print(f"報酬の標準偏差: {results['training_stats']['std_reward']:.2f}")
        print(f"平均エピソード長: {results['training_stats']['mean_length']:.2f}")
        print(f"エピソード数: {results['training_stats']['num_episodes']}")
        print("=" * 80)
        
        # モデルを保存
        checkpoint_path = executor.save_checkpoint("demo_model")
        print(f"\nモデルを保存しました: {checkpoint_path}")
        
        # 評価
        print("\n学習済みモデルを評価しています...")
        eval_results = executor.evaluate(n_episodes=10)
        print(f"評価結果（10エピソード）:")
        print(f"  平均報酬: {eval_results['mean_reward']:.2f}")
        print(f"  標準偏差: {eval_results['std_reward']:.2f}")
        print(f"  平均エピソード長: {eval_results['mean_length']:.2f}")
        
    except Exception as e:
        print(f"\nエラーが発生しました: {e}")
        import traceback
        traceback.print_exc()
    finally:
        env.close()


if __name__ == "__main__":
    main()
