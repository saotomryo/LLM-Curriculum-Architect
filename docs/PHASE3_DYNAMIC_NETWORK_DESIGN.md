# Phase 3 追加機能: 動的ネットワーク構成 (完了)

## 概要

タスクの複雑さに応じて、LLMがニューラルネットワークの構成（アーキテクチャ）や学習のハイパーパラメータ（学習率、総ステップ数）を自動的に決定する機能を実装しました。これにより、単純なタスクでは軽量なネットワークで高速に、複雑なタスクでは深いネットワークで高性能に学習することが可能になりました。

## 実装されたコンポーネント

### 1. `NetworkArchitectDesigner` (`autorl.brain.network_designer`)

LLMを使用してタスクの複雑さを分析し、最適な設定を提案するクラスです。

**入力情報**:
- タスクの説明（「転倒せずに20秒間生存する」など）
- 観測空間と行動空間の情報
- 追加コンテキスト（必要に応じて）

**出力情報（JSON形式）**:
- `task_complexity`: タスクの複雑さ（`simple`, `medium`, `complex`）
- `net_arch`: 隠れ層の構成（例: `[64, 64]`, `[256, 256]`）
- `activation_fn`: 活性化関数（`tanh` または `relu`）
- `learning_rate`: 学習率
- `total_timesteps`: **(New)** フェーズごとの適切な学習ステップ数

### 2. `RLExecutor` の拡張 (`autorl.executor.rl_executor`)

LLMが提案した `net_arch` や `learning_rate` を Stable Baselines 3 (PPO) に動的に適用できるように拡張されました。

- デフォルトのMLPポリシーを柔軟に変更可能
- ネットワーク構成辞書 (`network_config`) を受け取り、PPOモデル生成時に `policy_kwargs` として渡します。

### 3. `AutoRLManager` の統合 (`autorl.orchestrator.manager`)

タスク実行ループ内で、報酬関数の生成（Coder）と並行してネットワーク設定の提案（Designer）を行い、それらを組み合わせて学習（Executor）を実行します。

## ワークフロー

1.  **分析**: `AutoRLManager` が現在のタスクを `NetworkArchitectDesigner` に送信。
2.  **設計**: LLMがタスクの難易度を判定し、設定を生成。
    - 例（Hopper生存タスク）: `{"net_arch": [64, 64], "total_timesteps": 20000}`
    - 例（Hopper移動タスク）: `{"net_arch": [256, 256], "total_timesteps": 100000}`
3.  **適用**: 生成された設定を使って学習を開始。
4.  **適応**: 失敗した場合、次のリプランニングやリトライ時に設定が見直される可能性があります（今後の拡張）。

## 完了した項目 (Phase 3)

- [x] **NetworkArchitectDesignerの実装**: LLMプロンプト設計とJSONパース機能
- [x] **Executorの動的構成サポート**: PPOへのパラメータ注入
- [x] **ハイパーパーラメータ提案**: `learning_rate` と `total_timesteps` の自動決定
- [x] **Managerへの統合**: 統合デモ (`integrated_demo.py`) での動作確認済み

## 今後の課題 (Backlog)

- [ ] **アルゴリズム選択**: 現状はPPO固定だが、SACやTD3も選択可能にする
- [ ] **フィードバック学習**: 学習曲線に基づいて、適応的にハイパーパラメータを修正する機能
- [ ] **アーキテクチャの多様化**: CNNやLSTM（RecurrentPPO）のサポート
