# AutoRL-Agent

**LLM駆動の完全自律型 強化学習フレームワーク**

[デモ動画プレースホルダー - output/integrated_demo/videos を参照]

AutoRL-Agentは、人間のAIエンジニアのように振る舞う自律エージェントです。ユーザーが大まかな目標を与えるだけで、大規模言語モデル（LLM）を活用してカリキュラムの計画、報酬関数のコーディング、ニューラルネットワークの設計、失敗原因の分析、そして戦略の自己改善までを完全自動で行います。

---

## 📚 ドキュメント (Docs)

詳細な仕様や設計については `docs/` フォルダ内のドキュメントを参照してください。

- **[アーキテクチャ (Architecture)](docs/architecture.md)**: システム全体の構成図とデータの流れ
- **[機能詳細 (Features)](docs/features.md)**: カリキュラム学習、自動リプランニングなどの機能解説
- **[APIリファレンス (API Reference)](docs/api_reference.md)**: 主要クラス（Manager, Adapter等）の開発者向けガイド

---

## 🚀 クイックスタート

### 1. インストール

```bash
# リポジトリのクローン
git clone https://github.com/your-username/AutoRL_agent.git
cd AutoRL_agent

# 依存関係のインストール
pip install -e .
pip install 'gymnasium[mujoco]'
```

### 2. APIキーの設定

Google Gemini API（または OpenAI API）のキーが必要です。

```bash
export GOOGLE_API_KEY="your-api-key-here"
```

### 3. デモの実行（自律エージェントの起動）

MuJoCoのHopper（一本足ロボット）タスクをゼロから学習させる統合デモを実行します。

```bash
python examples/integrated_demo.py
```

実行すると、エージェントは以下のプロセスを全自動で行います：
1.  **分析**: ロボットの身体的特性（例：「Hopperは静止維持が難しい」など）を分析。
2.  **計画**: 段階的な学習カリキュラムを策定（例：「生存」→「ホッピング」→「移動」）。
3.  **実装**: 報酬関数（Pythonコード）を生成。
4.  **設計**: タスク難易度に応じてニューラルネットワーク構成とハイパーパラメータを提案。
5.  **学習**: 強化学習を実行。
6.  **改善**: 失敗した場合、ログを分析してコードを修正・再試行。
7.  **再計画**: 行き詰まった場合、カリキュラム自体を自動的に再設計。

### 4. 再開と可視化

学習を途中から再開する場合：
```bash
python examples/integrated_demo.py --resume
```

学習済みモデルの動作を可視化する場合：
```bash
# 最終モデルの描画
python examples/visualize_demo.py --model output/integrated_demo/final_model.zip --env Hopper-v4
```

---

## ✨ 主な機能

- **🧠 完全自律ワークフロー**: 計画・実装・学習・評価のループを人間が介入することなく自律的に回します。
- **📈 カリキュラム学習**: いきなり難しいゴールを目指さず、達成可能なサブゴール（フェーズ）に分解して学習します。
- **🔁 自動リプランニング**: タスクが物理的に不可能または難しすぎると判断した場合、カリキュラムを自動で再設計します。
- **📝 履歴に基づく改善**: 過去の失敗（コードや評価結果）を記憶し、同じ間違いを繰り返さないように次のコードを生成します。
- **🏗 動的ネットワーク設計**: タスクの複雑さに応じて、最適なネットワーク構造や学習率、ステップ数をLLMが設計します。
- **🔌 シミュレーター非依存**: 「Semantic Adapter」層により、MuJoCoやCartPoleなど異なる環境の差分を吸収します。

## 🗺️ 開発ロードマップ

- [x] **Phase 1: プロトタイプ**
  - [x] CartPole環境でのPoC (Plan-Code-Train-Evalループの確立)
- [x] **Phase 2: マルチシミュレーター対応**
  - [x] 抽象化レイヤー (`SemanticAdapter`) の実装
  - [x] MuJoCo対応 (Hopper, Walker2d, HalfCheetah)
  - [ ] Unity ML-Agents対応 (今後の課題)
- [x] **Phase 3: 完全自律化 & 最適化**
  - [x] 動的ネットワーク設計 (`NetworkArchitectDesigner`の実装)
  - [x] ハイパーパラメータ自動提案 (LLMによるTimesteps/LR決定)
  - [x] 自動リプランニング機能 (失敗履歴に基づくカリキュラム再設計)
  - [x] 失敗からの自律リカバリー (JSON修復、構文チェック)
  - [ ] 破滅的忘却への対策 (継続学習の強化)
- [ ] **Phase 4: 大規模化・実用化**
  - [ ] 並列学習のサポート
  - [ ] GUIダッシュボードの開発

## 📂 プロジェクト構成

```
AutoRL_agent/
├── autorl/                 # ソースコード
│   ├── brain/              # LLMロジック (Planner, Coder, Designer)
│   ├── orchestrator/       # タスク管理・ループ制御
│   ├── adapter/            # 環境抽象化レイヤー
│   └── executor/           # RL実行 (SB3 wrapper)
├── docs/                   # ドキュメント
├── examples/               # デモスクリプト
└── output/                 # 生成物 (モデル, ログ, コードなど)
```

## ライセンス

MIT License
