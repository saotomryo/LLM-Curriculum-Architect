"""
AutoRL-Agent デモ結果可視化スクリプト

integrated_demo.py で学習したモデルを読み込み、
エージェントの動作を動画として保存します。
"""

import os
import sys
import glob
import argparse
from pathlib import Path
import gymnasium as gym
from stable_baselines3 import PPO
from gymnasium.wrappers import RecordVideo

# プロジェクトルートをパスに追加
sys.path.insert(0, str(Path(__file__).parent.parent))


def find_latest_model(output_dir: str):
    """指定ディレクトリから最新のモデルファイルを探す"""
    # final_model.zip を優先
    final_model = Path(output_dir) / "final_model.zip"
    if final_model.exists():
        return str(final_model)
    
    # なければ phaseX_success.zip の中で最新のもの
    models = glob.glob(os.path.join(output_dir, "phase*_success.zip"))
    if not models:
        return None
    
    # フェーズ番号でソート（phase1, phase2, ...）
    # ファイル名から数値を抽出してソート
    try:
        models.sort(key=lambda x: int(x.split("phase")[1].split("_")[0]), reverse=True)
        return models[0]
    except:
        # 失敗したら更新日時でソート
        models.sort(key=os.path.getmtime, reverse=True)
        return models[0]


def visualize(model_path: str, env_name: str, output_dir: str, length: int = 1000):
    """モデルをロードして動画を保存する"""
    print(f"モデルをロードしています: {model_path}")
    
    # 動画保存用ディレクトリ
    video_dir = os.path.join(output_dir, "videos")
    os.makedirs(video_dir, exist_ok=True)
    
    # 環境の作成（動画保存用ラッパーを適用）
    # name_prefixで動画ファイル名を指定
    model_name = Path(model_path).stem
    
    env = gym.make(env_name, render_mode="rgb_array")
    
    # RecordVideoラッパー
    # episode_trigger: どのエピソードを録画するか（ここでは最初のエピソードのみ）
    env = RecordVideo(
        env, 
        video_folder=video_dir,
        episode_trigger=lambda x: x == 0,
        name_prefix=f"vis_{model_name}"
    )
    
    # モデルのロード
    # custom_objectsは、バージョン互換性などのために必要になる場合があるが、
    # 通常は不要。ただし、学習時と環境が異なるとエラーになることがある。
    try:
        model = PPO.load(model_path)
    except Exception as e:
        print(f"モデルのロードに失敗しました: {e}")
        return

    print(f"動画を生成しています... ({video_dir})")
    
    # エピソード実行
    obs, info = env.reset()
    done = False
    total_reward = 0
    steps = 0
    
    while not done and steps < length:
        # 決定論的な行動を選択（学習成果を確認するため）
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        steps += 1
    
    env.close()
    print(f"完了しました！")
    print(f"総報酬: {total_reward:.2f}, ステップ数: {steps}")
    print(f"保存先: {video_dir}")


def main():
    parser = argparse.ArgumentParser(description="AutoRL-Agent 結果可視化")
    parser.add_argument("--model", type=str, help="モデルファイルのパス（指定しない場合は自動検出）")
    parser.add_argument("--dir", type=str, default="./output/integrated_demo", help="出力ディレクトリ")
    parser.add_argument("--env", type=str, default="Hopper-v4", help="環境名")
    parser.add_argument("--length", type=int, default=1000, help="最大ステップ数")
    
    args = parser.parse_args()
    
    model_path = args.model
    if not model_path:
        model_path = find_latest_model(args.dir)
        
    if not model_path:
        print(f"エラー: モデルファイルが見つかりませんでした。ディレクトリを確認してください: {args.dir}")
        sys.exit(1)
        
    visualize(model_path, args.env, args.dir, args.length)


if __name__ == "__main__":
    main()
