"""
MuJoCo環境（Hopper）でのAutoRL-Agentの使用例

このスクリプトは、MuJoCo Hopper環境でAutoRL-Agentを使用して
自律的に学習を行う方法を示します。
"""

import os
import sys
from pathlib import Path

# プロジェクトのルートディレクトリをパスに追加
sys.path.insert(0, str(Path(__file__).parent.parent))

import gymnasium as gym
from autorl.adapter import create_adapter
from autorl.executor.rl_executor import RLExecutor
from autorl.executor.dynamic_wrapper import DynamicRewardWrapper


def demo_mode_hopper():
    """
    デモモード: 事前定義された報酬関数でHopper環境を学習
    
    LLM APIキーなしで動作確認できます。
    """
    print("=" * 80)
    print("MuJoCo Hopper デモモード")
    print("=" * 80)
    print("事前定義された報酬関数で学習を実行します\n")
    
    # 環境の作成
    print("Hopper-v4環境を作成しています...")
    try:
        env = gym.make("Hopper-v4")
    except Exception as e:
        print(f"エラー: Hopper環境の作成に失敗しました: {e}")
        print("\nMuJoCoがインストールされていない可能性があります。")
        print("以下のコマンドでインストールしてください:")
        print("  pip install mujoco")
        print("  pip install 'gymnasium[mujoco]'")
        return
    
    # Adapterの作成（AdapterFactoryを使用）
    print("Hopper用Adapterを作成しています...")
    adapter = create_adapter("Hopper-v4")
    
    print(f"利用可能な観測変数: {len(adapter.get_semantics())}個")
    print("主な変数:")
    for var in adapter.get_semantics()[:5]:
        desc = adapter.get_semantics_description()[var]
        print(f"  - {var}: {desc}")
    print("  ...\n")
    
    # 事前定義された報酬関数
    reward_code = """
def compute_reward(state: dict, action: int) -> float:
    \"\"\"
    Hopper用の報酬関数:
    - 前進速度に応じた報酬
    - 直立を維持することに報酬
    - 目標高さを維持することに報酬
    - エネルギー効率（アクションの大きさにペナルティ）
    \"\"\"
    reward = 0.0
    
    # 前進速度に報酬（主要な目標）
    if state.get("is_moving_forward", 0.0) > 0.5:
        velocity_x = state.get("torso_velocity_x", 0.0)
        reward += velocity_x  # 速く前進するほど高い報酬
    
    # 直立を維持することに報酬
    if state.get("is_upright", 0.0) > 0.5:
        reward += 1.0
    
    # 目標高さを維持することに報酬
    if state.get("is_at_target_height", 0.0) > 0.5:
        reward += 0.5
    
    # エネルギー効率（アクションの大きさにペナルティ）
    # actionは配列なので、各要素の二乗和を計算
    action_cost = 0.0
    if hasattr(action, '__iter__'):
        for a in action:
            action_cost += a ** 2
    else:
        action_cost = action ** 2
    reward -= 0.001 * action_cost
    
    return reward
"""
    
    print("使用する報酬関数:")
    print("-" * 80)
    print(reward_code)
    print("-" * 80 + "\n")
    
    # 実行エンジンの作成
    executor = RLExecutor(env, output_dir="./output/mujoco_hopper")
    
    # 学習実行
    print("学習を開始します（20000ステップ）...")
    print("※ MuJoCo環境は複雑なため、学習に時間がかかります\n")
    
    try:
        results = executor.train(
            reward_code=reward_code,
            adapter=adapter,
            total_timesteps=20000,
            hyperparameters={
                "learning_rate": 3e-4,
                "n_steps": 2048,
                "batch_size": 64,
                "n_epochs": 10,
            }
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
        checkpoint_path = executor.save_checkpoint("hopper_demo")
        print(f"\nモデルを保存しました: {checkpoint_path}")
        
        # 評価
        print("\n学習済みモデルを評価しています...")
        eval_results = executor.evaluate(n_episodes=5)
        print(f"評価結果（5エピソード）:")
        print(f"  平均報酬: {eval_results['mean_reward']:.2f}")
        print(f"  標準偏差: {eval_results['std_reward']:.2f}")
        print(f"  平均エピソード長: {eval_results['mean_length']:.2f}")
        
    except Exception as e:
        print(f"\nエラーが発生しました: {e}")
        import traceback
        traceback.print_exc()
    finally:
        env.close()


def llm_mode_hopper():
    """
    LLMモード: LLMが報酬関数を自動生成して学習
    
    GOOGLE_API_KEYまたはOPENAI_API_KEYが必要です。
    """
    print("=" * 80)
    print("MuJoCo Hopper LLMモード")
    print("=" * 80)
    print("LLMが報酬関数を自動生成して学習します\n")
    
    # APIキーの確認
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("エラー: APIキーが設定されていません。")
        print("以下のコマンドで設定してください:")
        print("  export GOOGLE_API_KEY='your-api-key'")
        print("または")
        print("  export OPENAI_API_KEY='your-api-key'")
        return
    
    from autorl.orchestrator.manager import AutoRLManager
    from autorl.brain.llm_client import GeminiClient
    
    # 環境の作成
    print("Hopper-v4環境を作成しています...")
    try:
        env = gym.make("Hopper-v4")
    except Exception as e:
        print(f"エラー: {e}")
        return
    
    # Adapterの作成
    adapter = create_adapter("Hopper-v4")
    
    # LLMクライアントの作成
    print("LLMクライアントを初期化しています...")
    if os.getenv("GOOGLE_API_KEY"):
        llm_client = GeminiClient(model_name="gemini-pro")
    else:
        from autorl.brain.llm_client import OpenAIClient
        llm_client = OpenAIClient(model_name="gpt-4")
    
    # AutoRLマネージャーの作成
    print("AutoRLManagerを初期化しています...")
    manager = AutoRLManager(
        env=env,
        adapter=adapter,
        llm_client=llm_client,
        output_dir="./output/mujoco_hopper_llm",
        total_timesteps_per_task=20000
    )
    
    # 大きな目標を設定して実行
    grand_goal = "Hopperロボットを前方に素早くホッピングさせる"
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


def compare_environments():
    """
    複数のMuJoCo環境でAdapterFactoryの動作を確認
    """
    print("=" * 80)
    print("MuJoCo環境のAdapter確認")
    print("=" * 80 + "\n")
    
    environments = ["Hopper-v4", "Walker2d-v4", "HalfCheetah-v4"]
    
    for env_name in environments:
        print(f"環境: {env_name}")
        print("-" * 40)
        
        try:
            # Adapterの作成
            adapter = create_adapter(env_name)
            
            # 情報を表示
            semantics = adapter.get_semantics()
            print(f"  観測変数数: {len(semantics)}")
            print(f"  主な変数: {', '.join(semantics[:5])}")
            
            # ダミーデータで変換テスト
            import numpy as np
            dummy_obs = np.zeros(20)  # 十分な長さのダミーデータ
            semantic_state = adapter.translate(dummy_obs, {})
            print(f"  変換成功: {len(semantic_state)}個の変数")
            
        except Exception as e:
            print(f"  エラー: {e}")
        
        print()


def main():
    """メイン関数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="MuJoCo Hopper環境での学習例")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["demo", "llm", "compare"],
        default="demo",
        help="実行モード (demo: デモモード, llm: LLMモード, compare: 環境比較)"
    )
    
    args = parser.parse_args()
    
    if args.mode == "demo":
        demo_mode_hopper()
    elif args.mode == "llm":
        llm_mode_hopper()
    elif args.mode == "compare":
        compare_environments()


if __name__ == "__main__":
    main()
