# AutoRL-Agent 拡張機能設計書

## Phase 3 追加機能: 動的ネットワーク構成

### 概要

タスクの複雑さに応じて、LLMがニューラルネットワークの構成（アーキテクチャ）を自動的に決定する機能を追加します。

### 背景と目的

現在の実装では、Stable Baselines 3のデフォルトのMLPポリシー（固定構成）を使用しています。
しかし、タスクの複雑さは環境によって大きく異なるため、以下の問題があります：

- **単純なタスク**: 過剰に複雑なネットワークは学習を遅くし、過学習のリスクがある
- **複雑なタスク**: 単純すぎるネットワークは表現力不足で学習が進まない

### 設計方針

LLMが以下の情報を基に、最適なネットワーク構成を提案します：

1. **タスクの複雑さ分析**
   - 観測空間の次元数
   - 行動空間の次元数
   - タスクの説明（自然言語）
   - 成功基準

2. **ネットワーク構成の決定**
   - 隠れ層の数
   - 各層のユニット数
   - 活性化関数
   - 正規化手法（LayerNorm, BatchNormなど）

3. **アルゴリズムの選択**
   - PPO, SAC, TD3などから最適なアルゴリズムを選択
   - タスクの特性（連続/離散、on-policy/off-policy）に基づく

## アーキテクチャ設計

### 1. NetworkArchitectDesigner（新規モジュール）

```python
# autorl/brain/network_designer.py

from typing import Dict, Any, List
from autorl.brain.llm_client import LLMClient

class NetworkArchitectDesigner:
    """
    LLMを使用してニューラルネットワークの構成を設計するクラス。
    """
    
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client
    
    def design_network(
        self,
        task_description: str,
        observation_space: Dict[str, Any],
        action_space: Dict[str, Any],
        task_complexity: str = "medium"
    ) -> Dict[str, Any]:
        """
        タスクに最適なネットワーク構成を設計する。
        
        Args:
            task_description: タスクの説明
            observation_space: 観測空間の情報
            action_space: 行動空間の情報
            task_complexity: タスクの複雑さ（"simple", "medium", "complex"）
            
        Returns:
            ネットワーク構成の辞書
            {
                "algorithm": "PPO",
                "policy_type": "MlpPolicy",
                "net_arch": [64, 64],  # 隠れ層の構成
                "activation_fn": "tanh",
                "normalize": True,
                "learning_rate": 3e-4,
                ...
            }
        """
        pass
    
    def analyze_task_complexity(
        self,
        task_description: str,
        observation_dim: int,
        action_dim: int
    ) -> str:
        """
        タスクの複雑さを分析する。
        
        Returns:
            "simple", "medium", "complex"のいずれか
        """
        pass
```

### 2. RLExecutorの拡張

```python
# autorl/executor/rl_executor.py（拡張版）

class RLExecutor:
    def train(
        self,
        reward_code: str,
        adapter: SemanticAdapter,
        total_timesteps: int = 10000,
        hyperparameters: Optional[Dict[str, Any]] = None,
        network_config: Optional[Dict[str, Any]] = None  # 新規追加
    ) -> Dict[str, Any]:
        """
        network_config: LLMが生成したネットワーク構成
        """
        if network_config:
            # LLMが提案した構成を使用
            algorithm = self._get_algorithm(network_config["algorithm"])
            policy_kwargs = {
                "net_arch": network_config["net_arch"],
                "activation_fn": self._get_activation_fn(network_config["activation_fn"]),
            }
            self.model = algorithm(
                network_config["policy_type"],
                vec_env,
                policy_kwargs=policy_kwargs,
                **hyperparameters
            )
        else:
            # デフォルト構成を使用
            self.model = PPO("MlpPolicy", vec_env, **hyperparameters)
```

### 3. AutoRLManagerの統合

```python
# autorl/orchestrator/manager.py（拡張版）

class AutoRLManager:
    def __init__(self, ...):
        # 既存の初期化
        self.planner = Planner(llm_client)
        self.coder = Coder(llm_client)
        self.evaluator = Evaluator(llm_client)
        
        # 新規追加
        self.network_designer = NetworkArchitectDesigner(llm_client)
    
    def _execute_task_loop(self, task: SubGoal, task_idx: int) -> bool:
        # タスク開始時にネットワーク構成を設計
        network_config = self.network_designer.design_network(
            task_description=task.description,
            observation_space=self._get_observation_space_info(),
            action_space=self._get_action_space_info()
        )
        
        # 学習時にネットワーク構成を使用
        training_results = self.executor.train(
            reward_code=reward_code,
            adapter=self.adapter,
            total_timesteps=self.total_timesteps_per_task,
            network_config=network_config  # 新規追加
        )
```

## LLMプロンプト設計

### ネットワーク構成生成プロンプト

```
あなたは強化学習のニューラルネットワーク設計の専門家です。
以下のタスクに最適なネットワーク構成を提案してください。

# タスク情報
タスク: {task_description}
観測空間: {observation_space}
行動空間: {action_space}

# 要件
1. タスクの複雑さを分析してください
2. 最適なアルゴリズムを選択してください（PPO, SAC, TD3など）
3. ネットワークアーキテクチャを設計してください
   - 隠れ層の数と各層のユニット数
   - 活性化関数
   - 正規化手法

# 出力形式（JSON）
{
  "task_complexity": "simple|medium|complex",
  "algorithm": "PPO|SAC|TD3|...",
  "policy_type": "MlpPolicy|CnnPolicy",
  "net_arch": [64, 64],
  "activation_fn": "tanh|relu|elu",
  "normalize": true|false,
  "learning_rate": 3e-4,
  "reasoning": "設計の根拠を説明"
}
```

## 実装スケジュール（Phase 3）

### Step 1: NetworkArchitectDesigner実装（1週間）
- [ ] 基本クラスの実装
- [ ] タスク複雑さ分析機能
- [ ] LLMプロンプト設計
- [ ] ユニットテスト

### Step 2: RLExecutor拡張（1週間）
- [ ] 動的ネットワーク構成のサポート
- [ ] 複数アルゴリズムのサポート（PPO, SAC, TD3）
- [ ] 活性化関数の動的選択
- [ ] テストとバリデーション

### Step 3: AutoRLManager統合（3日）
- [ ] NetworkDesignerの統合
- [ ] エンドツーエンドテスト
- [ ] ドキュメント更新

### Step 4: 評価と改善（1週間）
- [ ] 複数環境でのベンチマーク
- [ ] LLMの提案精度評価
- [ ] フィードバックループの改善

## 期待される効果

1. **学習効率の向上**
   - 単純なタスク: 小さなネットワークで高速学習
   - 複雑なタスク: 十分な表現力で確実に学習

2. **汎用性の向上**
   - 環境ごとに手動でネットワークを調整する必要がない
   - 新しい環境への適用が容易

3. **自律性の向上**
   - ネットワーク設計もLLMが自動で行う
   - 人間の介入をさらに削減

## 技術的課題と対策

### 課題1: LLMの提案が最適でない可能性
**対策**: 
- 複数の構成を試して最良のものを選択
- 学習結果をフィードバックして構成を改善

### 課題2: アルゴリズムごとの実装の違い
**対策**:
- アルゴリズムファクトリーパターンを使用
- Stable Baselines 3の統一インターフェースを活用

### 課題3: 計算コストの増加
**対策**:
- 小規模な事前学習で構成を評価
- キャッシュ機構で同様のタスクの構成を再利用

## 参考文献

- [Neural Architecture Search with Reinforcement Learning](https://arxiv.org/abs/1611.01578)
- [Stable Baselines 3 Custom Policy Networks](https://stable-baselines3.readthedocs.io/en/master/guide/custom_policy.html)
- [AutoML for Deep Learning: A Survey](https://arxiv.org/abs/1908.00709)
