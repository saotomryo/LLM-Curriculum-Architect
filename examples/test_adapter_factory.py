"""
AdapterFactoryの動作確認スクリプト

複数の環境でAdapterが正しく作成されることを確認します。
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from autorl.adapter import create_adapter, AdapterFactory
import numpy as np


def test_adapter_creation():
    """各環境でAdapterが正しく作成されることをテスト"""
    print("=" * 80)
    print("AdapterFactory 動作確認")
    print("=" * 80)
    print()
    
    # テストする環境のリスト
    test_environments = [
        "CartPole-v1",
        "Hopper-v4",
        "Walker2d-v4",
        "HalfCheetah-v4",
    ]
    
    for env_name in test_environments:
        print(f"環境: {env_name}")
        print("-" * 40)
        
        try:
            # Adapterの作成
            adapter = create_adapter(env_name)
            print(f"  ✅ Adapter作成成功: {adapter.__class__.__name__}")
            
            # 利用可能な変数を取得
            semantics = adapter.get_semantics()
            print(f"  📊 観測変数数: {len(semantics)}")
            print(f"  📝 主な変数: {', '.join(semantics[:5])}")
            
            # ダミーデータで変換テスト
            dummy_obs = np.zeros(20)
            semantic_state = adapter.translate(dummy_obs, {})
            print(f"  🔄 変換テスト: {len(semantic_state)}個の変数に変換")
            
            # 説明の取得
            descriptions = adapter.get_semantics_description()
            first_var = semantics[0]
            print(f"  💡 例: {first_var} = {descriptions[first_var]}")
            
        except Exception as e:
            print(f"  ❌ エラー: {e}")
        
        print()
    
    # サポート環境のリスト表示
    print("=" * 80)
    print("サポート環境一覧")
    print("=" * 80)
    supported = AdapterFactory.get_supported_environments()
    for env, status in supported.items():
        icon = "✅" if status == "サポート済み" else "⏳"
        print(f"  {icon} {env}: {status}")
    print()


def test_case_insensitive():
    """大文字小文字を無視したマッチングをテスト"""
    print("=" * 80)
    print("大文字小文字を無視したマッチングテスト")
    print("=" * 80)
    print()
    
    test_cases = [
        "cartpole-v1",
        "CARTPOLE-v1",
        "CartPole-v1",
        "hopper-v4",
        "HOPPER-v4",
    ]
    
    for env_name in test_cases:
        try:
            adapter = create_adapter(env_name)
            print(f"  ✅ {env_name:20s} → {adapter.__class__.__name__}")
        except Exception as e:
            print(f"  ❌ {env_name:20s} → エラー: {e}")
    
    print()


def test_version_handling():
    """バージョン番号の処理をテスト"""
    print("=" * 80)
    print("バージョン番号処理テスト")
    print("=" * 80)
    print()
    
    test_cases = [
        "CartPole-v0",
        "CartPole-v1",
        "Hopper-v3",
        "Hopper-v4",
    ]
    
    for env_name in test_cases:
        try:
            adapter = create_adapter(env_name)
            print(f"  ✅ {env_name:20s} → {adapter.__class__.__name__}")
        except Exception as e:
            print(f"  ❌ {env_name:20s} → エラー: {e}")
    
    print()


def test_unsupported_environment():
    """サポートされていない環境のテスト"""
    print("=" * 80)
    print("未サポート環境のエラーハンドリングテスト")
    print("=" * 80)
    print()
    
    unsupported = [
        "UnknownEnv-v1",
        "Pendulum-v1",  # TODO: 将来サポート予定
    ]
    
    for env_name in unsupported:
        try:
            adapter = create_adapter(env_name)
            print(f"  ⚠️  {env_name}: 予期せず成功")
        except ValueError as e:
            print(f"  ✅ {env_name}: 正しくエラーを検出")
            print(f"     → {str(e)[:60]}...")
    
    print()


def main():
    """メイン関数"""
    print("\n")
    print("🚀 AutoRL-Agent AdapterFactory 動作確認")
    print("=" * 80)
    print()
    
    # 各テストを実行
    test_adapter_creation()
    test_case_insensitive()
    test_version_handling()
    test_unsupported_environment()
    
    print("=" * 80)
    print("✨ すべての動作確認が完了しました！")
    print("=" * 80)


if __name__ == "__main__":
    main()
