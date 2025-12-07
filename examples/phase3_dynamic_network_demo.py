"""
Phase 3: 動的ネットワーク構成の動作確認デモ

このスクリプトは、AutoRL-Agentがタスクに応じてニューラルネットワークの構成を
自律的に設計し、学習を行う様子をデモンストレーションします。

対象環境: MuJoCo Hopper-v4
必要なもの: GOOGLE_API_KEY または OPENAI_API_KEY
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
        return GeminiClient(model="gemini-2.0-flash-exp")
    elif os.getenv("OPENAI_API_KEY"):
        print("✅ OpenAI APIを使用します")
        return OpenAIClient(model="gpt-4o")
    else:
        print("❌ APIキーが見つかりません。")
        print("export GOOGLE_API_KEY='your-key' または export OPENAI_API_KEY='your-key' を設定してください。")
        sys.exit(1)


def main():
    print("=" * 80)
    print("AutoRL-Agent Phase 3 Demo: Dynamic Network Configuration")
    print("=" * 80)
    
    # 1. 依存関係とAPIキーのチェック
    check_dependencies()
    llm_client = get_llm_client()
    
    # 2. 環境とアダプターの準備
    env_name = "Hopper-v4"
    print(f"\n環境を準備しています: {env_name}...")
    
    # 描画モードを指定（可視化のため）
    env = gym.make(env_name, render_mode="rgb_array")
    adapter = create_adapter(env_name)
    
    # 3. マネージャーの初期化
    # デモ用に学習ステップ数を少なく設定（通常は10000以上）
    timesteps = 5000
    output_dir = "./output/phase3_demo"
    
    print(f"学習ステップ数: {timesteps}")
    print(f"出力ディレクトリ: {output_dir}")
    
    manager = AutoRLManager(
        env=env,
        adapter=adapter,
        llm_client=llm_client,
        output_dir=output_dir,
        total_timesteps_per_task=timesteps
    )
    
    # 4. タスクの実行
    # 比較的単純なタスクを指定して、LLMがどのようなネットワークを提案するか確認
    goal = "Hopperを前方にできるだけ速く移動させる"
    
    print(f"\n目標: {goal}")
    print("\n--- デモ開始 ---")
    print("注目ポイント:")
    print("1. 'ネットワーク構成を設計しています...' のログ")
    print("2. LLMが提案した 'net_arch'（隠れ層の構成）と 'activation_fn'（活性化関数）")
    print("3. その構成を使って学習が開始される様子")
    print("-" * 40 + "\n")
    
    manager.run(goal)


if __name__ == "__main__":
    main()
