"""
AutoRL-Agent 統合デモ: MuJoCo Hopper 自律学習シナリオ

ユーザーの要望:
「CartPoleより複雑なタスクで、LLMが目標を分解し、自律的に学習サイクルを回す様子を確認したい」

シナリオ:
MuJoCo Hopper（一本足ロボット）に対して、段階的な学習が必要な複雑な指示を与えます。
AutoRL-Agentはこれを解釈し、サブゴールに分解して順次攻略を目指します。
"""

import os
import sys
from pathlib import Path
import gymnasium as gym

# プロジェクトルートをパスに追加
sys.path.insert(0, str(Path(__file__).parent.parent))

from autorl.orchestrator.manager import AutoRLManager
from autorl.adapter import create_adapter
from autorl.brain.llm_client import GeminiClient, OpenAIClient


def check_dependencies():
    """MuJoCoの依存関係をチェック"""
    try:
        import mujoco
        import gymnasium
        # MuJoCo環境の作成テスト
        gym.make("Hopper-v4", render_mode="rgb_array")
    except ImportError:
        print("❌ MuJoCoまたはGymnasiumがインストールされていません。")
        print("以下のコマンドを実行してください:")
        print("pip install mujoco")
        print("pip install 'gymnasium[mujoco]'")
        sys.exit(1)
    except Exception as e:
        print(f"❌ 環境の作成に失敗しました: {e}")
        sys.exit(1)


def get_llm_client():
    """APIキーに基づいてLLMクライアントを取得"""
    if os.getenv("GOOGLE_API_KEY"):
        print("✅ Gemini APIを使用します")
        return GeminiClient(model="gemini-2.5-flash")
    elif os.getenv("OPENAI_API_KEY"):
        print("✅ OpenAI APIを使用します")
        return OpenAIClient(model="gpt-4o")
    else:
        print("❌ APIキーが見つかりません。")
        print("export GOOGLE_API_KEY='your-key' または export OPENAI_API_KEY='your-key' を設定してください。")
        sys.exit(1)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="AutoRL-Agent 統合デモ")
    parser.add_argument("--resume", action="store_true", help="以前の進捗から再開する")
    parser.add_argument("--continue-on-failure", action="store_true", help="フェーズ失敗時も継続する")
    args = parser.parse_args()
    
    print("=" * 80)
    print("AutoRL-Agent 統合デモ: Hopper 自律学習")
    print("=" * 80)
    
    # 1. 準備
    check_dependencies()
    llm_client = get_llm_client()
    
    env_name = "Hopper-v4"
    print(f"\n環境: {env_name}")
    
    # 描画モードを指定
    env = gym.make(env_name, render_mode="rgb_array")
    adapter = create_adapter(env_name)
    
    # デモ用に学習ステップ数を調整（十分な学習には10000以上推奨ですが、デモの回転率重視で5000に設定）
    # ※ 実際に学習を成功させたい場合は 20000 程度に増やしてください
    timesteps = 100000#5000
    output_dir = "./output/integrated_demo"
    
    manager = AutoRLManager(
        env=env,
        adapter=adapter,
        llm_client=llm_client,
        output_dir=output_dir,
        total_timesteps_per_task=timesteps,
        resume=args.resume
    )
    
    # 2. 目標の設定
    # より抽象的で複雑な目標を設定し、LLMの分解能力をテスト
    goal = """
    Hopperロボット（一本足のロボット）を制御して、以下の動作を実現してください：
    1. まず、転倒せずにその場で安定して直立する。
    2. 次に、安定したホッピング（ジャンプ）動作を学習する。
    3. 最後に、できるだけ速く前方に移動する。
    
    各段階で安定性を維持することが重要です。
    """
    
    print(f"\nユーザーからの指示:\n「{goal}」")
    print("\n--- 自律エージェント始動 ---")
    print("これより以下のプロセスが自動で実行されます:")
    print("1. 【Plan】 目標を解釈し、必要に応じてサブゴールに分解")
    print("2. 【Code】 報酬関数をPythonコードで生成")
    print("3. 【Design】 タスクに適したニューラルネットワーク構造を設計")
    print("4. 【Train】 学習を実行")
    print("5. 【Eval】 結果を評価し、失敗したら改善案を考えて再挑戦")
    print("-" * 40 + "\n")
    
    # 3. 実行
    manager.run(goal)


if __name__ == "__main__":
    main()
