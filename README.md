# AutoRL-Agent

大規模言語モデル（LLM）を「メタコントローラー」として組み込んだ、自律的な強化学習フレームワーク。

## 概要

AutoRL-Agentは、ユーザーが提示した「大きな目標」をLLMが解釈・分解し、各段階における「報酬関数の設計」「ハイパーパラメータ調整」「学習実行」「評価」のサイクルを自律的に回すことで、人間のエンジニアの手を介さずにタスク達成を目指します。

### 主な特徴

- **Semantic State Adapter**: Unity, MuJoCo, Isaac Gymなど異なるシミュレーター環境における差異を吸収
- **LLMベースの自律制御**: 目標分解、報酬関数生成、評価を自動化
- **マルチシミュレーター対応**: 環境非依存（Simulator Agnostic）なコード生成

## アーキテクチャ

システムは4層構造で構成されます：

1. **Brain Layer**: LLMによる推論、計画、コード生成
2. **Orchestrator Layer**: 自律ループ（Plan-Code-Train-Eval）の制御
3. **Abstraction Layer**: シミュレーター固有データの意味変換
4. **Body Layer**: 強化学習アルゴリズムとシミュレーターの実行

## インストール

```bash
pip install -e .
```

開発用の依存関係も含める場合：

```bash
pip install -e ".[dev]"
```

## クイックスタート

### Phase 2対応: AdapterFactoryを使用（推奨）

```python
from autorl.orchestrator.manager import AutoRLManager
from autorl.adapter import create_adapter  # AdapterFactoryを使用
from autorl.brain.llm_client import GeminiClient
import gymnasium as gym

# 環境の作成（CartPole、MuJoCoなど）
env = gym.make("Hopper-v4")  # または "CartPole-v1"

# Adapterを自動選択
adapter = create_adapter("Hopper-v4")

# LLMクライアントの初期化
llm_client = GeminiClient(api_key="your-api-key")

# AutoRLマネージャーの起動
manager = AutoRLManager(env, adapter, llm_client)
manager.run("Hopperロボットを前方に素早くホッピングさせる")
```

### Phase 1: 従来の方法（CartPole専用）

```python
from autorl.orchestrator.manager import AutoRLManager
from autorl.adapter.cartpole_adapter import CartPoleAdapter
from autorl.brain.llm_client import GeminiClient
import gymnasium as gym

# 環境とアダプターの準備
env = gym.make("CartPole-v1")
adapter = CartPoleAdapter()

# LLMクライアントの初期化
llm_client = GeminiClient(api_key="your-api-key")

# AutoRLマネージャーの起動
manager = AutoRLManager(env, adapter, llm_client)
manager.run("カートポールを200ステップ以上バランスさせる")
```

## サポート環境

### Phase 1 (完了)
- ✅ **CartPole-v1**: 古典的な制御問題

### Phase 2 (進行中)
- ✅ **Hopper-v4**: 一本足ロボットのホッピング
- ✅ **Walker2d-v4**: 二足歩行ロボット
- ✅ **HalfCheetah-v4**: チーター型ロボットの走行
- 🔄 **Unity ML-Agents**: 3D環境（計画中）

## 開発ロードマップ

- [x] Phase 1: プロトタイプ (CartPole環境でのPoC)
- [x] Phase 2-1: MuJoCo対応 (Hopper, Walker2d, HalfCheetah)
- [ ] Phase 2-2: Unity ML-Agents対応
- [x] Phase 3: 自律化・ライブラリ化
  - [x] 動的ネットワーク構成 (LLMによるアーキテクチャ設計)
  - [ ] ハイパーパラメータ自動調整
  - [ ] 破滅的忘却への対策

## テスト

```bash
pytest tests/ -v --cov=autorl
```

## デモモード（LLM不要）

LLM APIキーなしで、事前定義された報酬関数を使って学習を試すことができます：

### CartPole環境

```bash
python examples/cartpole_example.py
```

このコマンドは自動的にデモモードで実行され、以下を行います：
- CartPole環境でPPOアルゴリズムを使用して学習
- 学習済みモデルを `output/demo/demo_model.zip` に保存
- 学習結果の評価を実行

### MuJoCo Hopper環境（Phase 2）

```bash
# デモモード（事前定義された報酬関数）
python examples/mujoco_hopper_example.py --mode demo

# 環境比較モード（複数のMuJoCo環境を確認）
python examples/mujoco_hopper_example.py --mode compare

# LLMモード（APIキー必要）
python examples/mujoco_hopper_example.py --mode llm
```

**注意**: MuJoCo環境を使用するには、以下のインストールが必要です：
```bash
pip install mujoco
pip install 'gymnasium[mujoco]'
```

## 自律改善ワークフロー

AutoRL-Agentは、以下のサイクルで自律的に学習と改善を行います：

1.  **目標分解**: 大きな目標を段階的なサブゴール（フェーズ）に分解します。
2.  **実行ループ**: 各フェーズで「報酬関数生成 -> 学習 -> 評価」のループを回します。
3.  **失敗時の挙動**: 規定回数（デフォルト5回）試行しても改善が見られない場合、プロセスを一時停止し、改善提案を表示します。
4.  **フィードバックと再開**: ユーザーは提案を確認し、必要に応じて手動でフィードバックを与えて再開できます。

### レジューム機能とフィードバック

学習が中断された場合や、失敗後に再開する場合は `--resume` オプションを使用します。

```bash
python examples/integrated_demo.py --resume
```

進捗は `output/integrated_demo/progress.json` に保存されます。
このファイルには、各フェーズの状態や、失敗時のシステムからの改善提案（`feedback`）が記録されています。

#### 手動フィードバックの与え方

ユーザーが直接フィードバックを与えたい場合は、`progress.json` の該当するサブゴールの `user_feedback` フィールドを編集してください。

```json
{
  "subgoals": [
    {
      "name": "Phase 2: ホッピング動作",
      "completed": false,
      "feedback": "システムからの改善提案...",
      "user_feedback": "もっと転倒ペナルティを強くしてください。速度よりも安定性を重視してください。"
    }
  ]
}
```

この状態で再開すると、LLMはユーザーからのフィードバックを考慮して次回の報酬関数を生成します。

### 失敗時の継続オプション

フェーズ失敗時に停止せず、強制的に次のフェーズに進みたい場合は `--continue-on-failure` オプションを使用します（非推奨）。

```bash
python examples/integrated_demo.py --continue-on-failure
```

## 学習結果の可視化

学習済みモデルの動作を可視化できます：

```bash
# 学習済みモデルを可視化（3エピソード）
python examples/visualize_cartpole.py --model output/demo/demo_model.zip --episodes 3

# ランダムエージェントと比較
python examples/visualize_cartpole.py --random --episodes 3
```

### 可視化結果の例

**学習済みモデル:**
- 平均報酬: 254.00 ± 100.57
- 平均ステップ数: 254.00
- 最大ステップ数: 396

**ランダムエージェント（比較用）:**
- 平均報酬: 15.00 ± 1.41
- 平均ステップ数: 15.00

学習済みモデルは、ランダムエージェントの約17倍長くバランスを保つことができます！

## ライセンス

MIT License
```
