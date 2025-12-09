# アーキテクチャ

AutoRL-Agentは、人間のAIエンジニアのワークフロー（計画、コーディング、ネットワーク設計、学習、評価）を模倣し、自律的に強化学習タスクを解決するように設計されたモジュール式システムです。

## システム概要

システムは `AutoRLManager` を中心に、以下のコンポーネントが連携して動作します。

```mermaid
graph TD
    User["ユーザー目標"] --> Manager["AutoRL Manager"]
    
    subgraph Brain Layer
        Planner["Planner<br>(目標分解・再計画)"]
        Coder["Coder<br>(報酬関数生成)"]
        Designer["Network Designer<br>(NW構成・パラメータ設計)"]
        Evaluator["Evaluator<br>(結果分析・評価)"]
    end
    
    subgraph Execution Layer
        Executor["Executor<br>(SB3による学習実行)"]
    end
    
    subgraph Abstraction Layer
        Adapter["Semantic Adapter<br>(環境情報の意味変換)"]
    end
    
    subgraph External
        LLM["LLM API<br>(Gemini / OpenAI)"]
        Sim["Simulator<br>(MuJoCo / Gym)"]
    end

    Manager --> Planner
    Manager --> Coder
    Manager --> Designer
    Manager --> Executor
    Manager --> Evaluator
    
    Planner -- 分析・分解 --> LLM
    Coder -- コード生成 --> LLM
    Designer -- 設計提案 --> LLM
    Evaluator -- 統計分析 --> LLM
    
    Executor -- 学習 --> Sim
    Executor -- 観測取得 --> Adapter
    Adapter -- 意味的変数 --> Coder
```

## コンポーネント詳細

### 1. Orchestrator (`AutoRLManager`)
- **役割**: 全ライフサイクルを管理する中央コントローラー。
- **責任**:
    - カリキュラムの状態（現在のタスク、試行回数、履歴）を管理。
    - Planner, Coder, Executor, Evaluator 間のデータフローを調整。
    - 進捗の保存（`progress.json`）と読み込み。
    - タスク失敗時のリトライや、自動リプランニングのトリガー。

### 2. Brain Layer
LLMを活用して高度な認知的タスクを処理する層です。

- **Planner (`autorl.brain.planner`)**:
    - 大きな目標をステップバイステップのサブゴール（カリキュラム）に分解。
    - **ロボット特性分析**: 環境変数からロボットの物理特性（静的バランスが可能か等）を分析。
    - **自動リプランニング**: 特定のタスクで失敗が続いた場合、過去の失敗履歴を踏まえてカリキュラム全体を再設計します。

- **Coder (`autorl.brain.coder`)**:
    - Adapterから提供される意味的変数を使って、報酬関数のPythonコードを生成。
    - 過去の試行履歴（失敗したコードとその理由）を参照し、同じ失敗を避けるようにコードを改善します。

- **Network Designer (`autorl.brain.network_designer`)**:
    - タスクの難易度や入出力空間に基づいて、最適なニューラルネットワーク構造（層の数やサイズ）を提案。
    - 学習率や総ステップ数などのハイパーパラメータも自動設計します。

- **Evaluator (`autorl.brain.evaluator`)**:
    - 学習ログや統計情報を分析し、タスクの成功・失敗を判定。
    - 失敗した場合は、詳細な理由と次回に向けた改善提案を生成します。

### 3. Execution Layer
実際の強化学習プロセスを担当します。

- **Executor (`autorl.executor`)**:
    - Stable Baselines 3 (PPO) のラッパー。
    - 生成された報酬関数コードを動的にロードして学習を実行。
    - 学習結果（平均報酬、エピソード長など）を返します。

### 4. Abstraction Layer
シミュレーターの生データと、LLMが理解できる意味的表現の橋渡しをします。

- **Semantic Adapter (`autorl.adapter`)**:
    - 生の観測値（numpy配列）を、意味のある辞書（例: `{"velocity_x": 1.5}`}）に変換。
    - 変数の意味（docstring）をLLMに提供し、的確な報酬設計を支援します。
    - **対応環境**: 現在は MuJoCo (Hopper, Walker2d, HalfCheetah) と CartPole に対応。

## データフロー

1.  **計画 (Plan)**: ユーザー入力 → Planner → カリキュラム（サブゴールリスト）。
2.  **設計 (Design)**: タスク概要 + 空間情報 → Designer → ネットワーク構成 & パラメータ。
3.  **実装 (Code)**: タスク詳細 + 環境情報 + 履歴 → Coder → 報酬関数コード。
4.  **学習 (Train)**: 報酬コード + ネットワーク構成 → Executor → 学習統計。
5.  **評価 (Eval)**: 統計 + 成功基準 → Evaluator → 合否判定 & フィードバック。
6.  **ループ**:
    - 成功時: 次のサブゴールへ。
    - 失敗時: フィードバックを持って再試行（Coderへ戻る）。
    - 試行回数超過時: カリキュラムの再設計（Plannerへ戻る）。
