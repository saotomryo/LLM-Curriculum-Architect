# AutoRL-Agent プロジェクト構造

## ディレクトリ構成

```
AutoRL_agent/
├── autorl/                      # メインパッケージ
│   ├── __init__.py
│   ├── adapter/                 # Layer 3: Abstraction Layer
│   │   ├── __init__.py
│   │   ├── base.py             # SemanticAdapter抽象基底クラス
│   │   └── cartpole_adapter.py # CartPole環境用アダプター
│   ├── brain/                   # Layer 1: Brain Layer
│   │   ├── __init__.py
│   │   ├── llm_client.py       # LLMクライアント（Gemini, OpenAI対応）
│   │   ├── planner.py          # 目標分解プランナー
│   │   ├── coder.py            # 報酬関数コード生成器
│   │   └── evaluator.py        # 学習結果評価器
│   ├── executor/                # Layer 4: Body Layer
│   │   ├── __init__.py
│   │   ├── dynamic_wrapper.py  # 動的報酬ラッパー
│   │   └── rl_executor.py      # RL実行エンジン（SB3ベース）
│   └── orchestrator/            # Layer 2: Orchestrator Layer
│       ├── __init__.py
│       └── manager.py           # AutoRLマネージャー（メインコントローラー）
├── tests/                       # テストコード
│   ├── __init__.py
│   ├── test_adapter.py         # Adapterのテスト
│   ├── test_brain.py           # Brain Moduleのテスト
│   └── test_executor.py        # Executorのテスト
├── examples/                    # 使用例
│   └── cartpole_example.py     # CartPole環境での使用例
├── output/                      # 出力ディレクトリ（自動生成）
│   ├── demo/                   # デモモードの出力
│   └── cartpole_example/       # 例の出力
├── autorl-agent.md             # 設計書
├── README.md                   # プロジェクト概要
├── requirements.txt            # 依存関係
└── setup.py                    # セットアップスクリプト
```

## アーキテクチャ概要

### Layer 1: Brain Layer (LLM Interface)
**役割**: 推論、計画、コード生成を行う頭脳

- **Planner** (`planner.py`): 大きな目標をサブゴール（カリキュラム）に分解
- **Coder** (`coder.py`): 意味のある変数名を用いてPython報酬関数コードを生成
- **Evaluator** (`evaluator.py`): 学習ログや統計から成功/失敗の判定と原因分析を実行
- **LLMClient** (`llm_client.py`): LLM APIとの通信を抽象化（Gemini, OpenAI対応）

### Layer 2: Orchestrator Layer (Core Logic)
**役割**: 各コンポーネントを統括し、自律ループ（Plan-Code-Train-Eval）を制御

- **AutoRLManager** (`manager.py`): システムのメインコントローラー
  - 進捗管理（現在のサブゴールは何か）
  - 知識ベース管理（成功したパラメータの保存）
  - リトライ制御（失敗時のフィードバックループ）

### Layer 3: Abstraction Layer (Semantic Adapter)
**役割**: シミュレーターごとの「生の観測データ」と、LLMが理解可能な「意味のある変数」の翻訳

- **SemanticAdapter** (`base.py`): 抽象基底クラス
  - `translate()`: 生観測値 → 意味のある辞書形式
  - `get_semantics()`: 利用可能な変数名リスト
  - `get_semantics_description()`: 各変数の説明
- **CartPoleAdapter** (`cartpole_adapter.py`): CartPole環境用の実装例

### Layer 4: Body Layer (Execution)
**役割**: 実際の強化学習アルゴリズムとシミュレーターの実行

- **DynamicRewardWrapper** (`dynamic_wrapper.py`): LLM生成コードを動的に注入
  - セキュリティチェック（危険なコードの検出）
  - 安全な名前空間での実行
  - エラーハンドリング
- **RLExecutor** (`rl_executor.py`): Stable Baselines 3を使用した学習実行
  - 学習ループの管理
  - チェックポイントの保存/読み込み
  - 評価機能

## 主要な設計パターン

1. **Adapter Pattern**: シミュレーター環境の差異を吸収
2. **Strategy Pattern**: 報酬関数の動的切り替え
3. **Template Method Pattern**: 学習ループの定型化

## データフロー

```
1. Goal Setting
   ↓
2. Planning (LLM) → サブゴールに分解
   ↓
3. Context Extraction (Adapter) → 利用可能な変数名リスト
   ↓
4. Coding (LLM) → 報酬関数コード生成
   ↓
5. Injection (DynamicWrapper) → コードを環境に注入
   ↓
6. Training (RLExecutor) → 学習実行
   ↓
7. Evaluation (LLM) → 結果分析
   ↓
   成功 → 次のサブゴールへ
   失敗 → フィードバックを生成して4に戻る
```

## テスト戦略

- **ユニットテスト**: 各モジュールの個別機能をテスト
- **モックの使用**: LLM APIへの依存を排除し、テストを高速化
- **カバレッジ**: 主要な正常系・異常系をカバー

### テスト実行

```bash
# すべてのテストを実行
pytest tests/ -v

# カバレッジ付きで実行
pytest tests/ -v --cov=autorl --cov-report=html
```

## 使用方法

### 1. インストール

```bash
pip install -e .
```

### 2. デモモードで実行（LLM不要）

```bash
python examples/cartpole_example.py
```

### 3. LLMモードで実行

```bash
export GOOGLE_API_KEY='your-api-key'
python examples/cartpole_example.py
```

### 4. カスタム環境での使用

```python
from autorl.orchestrator.manager import AutoRLManager
from autorl.adapter.base import SemanticAdapter
from autorl.brain.llm_client import GeminiClient
import gymnasium as gym

# 1. カスタムアダプターを作成
class MyAdapter(SemanticAdapter):
    def translate(self, raw_obs, raw_info):
        return {"my_var": float(raw_obs[0])}
    
    def get_semantics(self):
        return ["my_var"]
    
    def get_semantics_description(self):
        return {"my_var": "説明"}

# 2. 環境とマネージャーを初期化
env = gym.make("YourEnv-v0")
adapter = MyAdapter()
llm_client = GeminiClient(api_key="your-key")
manager = AutoRLManager(env, adapter, llm_client)

# 3. 実行
manager.run("あなたの目標")
```

## 今後の拡張

### Phase 2: マルチシミュレーター対応
- Unity ML-Agents用アダプター
- MuJoCo用アダプター
- Isaac Gym用アダプター

### Phase 3: 自律化・ライブラリ化
- ハイパーパラメータの自動調整
- 破滅的忘却への対策（KLダイバージェンスペナルティ）
- より高度な評価指標（行動の分散など）
- pip installによる配布

## ライセンス

MIT License
