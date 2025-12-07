# Phase 2: マルチシミュレーター対応 設計書

## 概要

Phase 2では、CartPole以外の複数のシミュレーター環境に対応し、AutoRL-Agentの汎用性を実証します。

## 目標

1. Unity ML-Agents環境のサポート
2. MuJoCo環境のサポート
3. 複数環境での動作検証
4. 環境間での知識転移の検証

## 実装計画

### Step 1: Unity ML-Agents対応（優先度: 高）

#### 1.1 環境セットアップ
- Unity ML-Agents Toolkitのインストール
- サンプル環境（3DBall）のセットアップ
- Python側からの接続確認

#### 1.2 UnityAdapter実装
```python
# autorl/adapter/unity_adapter.py

class UnityAdapter(SemanticAdapter):
    """
    Unity ML-Agents環境用のアダプター。
    
    Unity環境の観測値（通常は複雑な構造）を、
    LLMが理解できる意味のある変数に変換する。
    """
    
    def __init__(self, observation_mapping: Dict[str, Any]):
        """
        Args:
            observation_mapping: Unity観測値のマッピング定義
                例: {
                    "ball_position_x": {"index": 0, "description": "ボールのX座標"},
                    "ball_position_y": {"index": 1, "description": "ボールのY座標"},
                    ...
                }
        """
        self.observation_mapping = observation_mapping
    
    def translate(self, raw_obs: np.ndarray, raw_info: Dict) -> Dict[str, float]:
        """Unity観測値を意味のある辞書に変換"""
        pass
```

#### 1.3 Unity環境の例
- **3DBall**: プラットフォーム上でボールをバランスさせる
- **Hallway**: 廊下を進んでゴールに到達する
- **PushBlock**: ブロックを押してゴールに運ぶ

### Step 2: MuJoCo対応（優先度: 中）

#### 2.1 環境セットアップ
- MuJoCoライセンスの確認（MuJoCo 2.1以降は無料）
- Gymnasium MuJoCo環境のインストール
- サンプル環境の動作確認

#### 2.2 MuJoCoAdapter実装
```python
# autorl/adapter/mujoco_adapter.py

class MuJoCoAdapter(SemanticAdapter):
    """
    MuJoCo環境用の汎用アダプター。
    
    MuJoCo環境は観測空間が環境ごとに大きく異なるため、
    環境ごとの設定ファイルを使用する。
    """
    
    def __init__(self, env_name: str, config_path: Optional[str] = None):
        """
        Args:
            env_name: MuJoCo環境名（例: "Hopper-v4"）
            config_path: 環境設定ファイルのパス
        """
        self.env_name = env_name
        self.config = self._load_config(config_path)
    
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """環境設定を読み込む"""
        pass
```

#### 2.3 MuJoCo環境の例
- **Hopper-v4**: 一本足ロボットのホッピング
- **Walker2d-v4**: 二足歩行ロボット
- **HalfCheetah-v4**: チーター型ロボットの走行

### Step 3: 汎用Adapterフレームワーク

#### 3.1 AdapterFactory
```python
# autorl/adapter/factory.py

class AdapterFactory:
    """
    環境名から適切なAdapterを自動選択するファクトリー。
    """
    
    @staticmethod
    def create_adapter(env_name: str, **kwargs) -> SemanticAdapter:
        """
        環境名から適切なAdapterを作成。
        
        Args:
            env_name: 環境名（例: "CartPole-v1", "3DBall", "Hopper-v4"）
            **kwargs: Adapter固有のパラメータ
            
        Returns:
            適切なSemanticAdapterインスタンス
        """
        if "CartPole" in env_name:
            return CartPoleAdapter()
        elif "3DBall" in env_name or "Unity" in env_name:
            return UnityAdapter(**kwargs)
        elif env_name in MUJOCO_ENVS:
            return MuJoCoAdapter(env_name, **kwargs)
        else:
            raise ValueError(f"Unknown environment: {env_name}")
```

#### 3.2 設定ファイルベースのAdapter
```yaml
# configs/hopper_config.yaml
environment: "Hopper-v4"
observation_mapping:
  - name: "torso_height"
    index: 0
    description: "胴体の高さ（地面からの距離）"
  - name: "torso_angle"
    index: 1
    description: "胴体の傾き角度"
  - name: "thigh_joint_angle"
    index: 2
    description: "太ももの関節角度"
  # ... 他の観測値
```

### Step 4: 環境間での知識転移

#### 4.1 知識ベースの拡張
```python
# autorl/orchestrator/knowledge_base.py

class KnowledgeBase:
    """
    複数環境での学習経験を蓄積・活用する。
    """
    
    def __init__(self):
        self.successful_patterns = []
        self.environment_similarities = {}
    
    def add_success(
        self,
        env_name: str,
        task_description: str,
        reward_code: str,
        performance: Dict[str, float]
    ):
        """成功事例を記録"""
        pass
    
    def find_similar_tasks(
        self,
        current_task: str,
        current_env: str
    ) -> List[Dict]:
        """類似タスクの成功事例を検索"""
        pass
```

#### 4.2 転移学習の活用
- 類似環境での成功パターンをLLMに提示
- 報酬関数の設計ヒントとして活用
- ハイパーパラメータの初期値として使用

## 技術的課題と対策

### 課題1: Unity環境の複雑な観測空間
**対策:**
- 観測値のマッピング定義を外部ファイル化
- LLMに観測値の構造を説明させる機能
- 視覚情報（カメラ画像）は当面サポート外

### 課題2: MuJoCo環境の多様性
**対策:**
- 環境ごとの設定ファイルを用意
- コミュニティからの設定ファイル共有
- LLMによる自動マッピング生成（Phase 3）

### 課題3: 環境のインストールとセットアップ
**対策:**
- Dockerコンテナの提供
- 詳細なセットアップガイド
- CI/CDでの自動テスト

## 実装スケジュール

### Week 1: Unity ML-Agents対応
- [ ] Day 1-2: Unity環境のセットアップとテスト
- [ ] Day 3-4: UnityAdapterの実装
- [ ] Day 5: 3DBall環境での動作確認
- [ ] Day 6-7: ドキュメント作成とテスト

### Week 2: MuJoCo対応
- [ ] Day 1-2: MuJoCo環境のセットアップ
- [ ] Day 3-4: MuJoCoAdapterの実装
- [ ] Day 5: Hopper環境での動作確認
- [ ] Day 6-7: 複数環境でのテスト

### Week 3: 統合とドキュメント
- [ ] Day 1-2: AdapterFactoryの実装
- [ ] Day 3-4: 知識ベースの拡張
- [ ] Day 5-6: 包括的なテスト
- [ ] Day 7: ドキュメント整備とリリース

## 成功基準

1. **Unity環境での学習成功**
   - 3DBall環境で平均スコア > 80
   - LLMが適切な報酬関数を生成

2. **MuJoCo環境での学習成功**
   - Hopper環境で前進できる
   - Walker2d環境で歩行できる

3. **汎用性の実証**
   - 3種類以上の異なる環境で動作
   - 環境ごとの手動調整が最小限

4. **ドキュメント完備**
   - 各環境のセットアップガイド
   - Adapter作成ガイド
   - トラブルシューティング

## 必要な依存関係

```txt
# Unity ML-Agents
mlagents==1.0.0
mlagents-envs==1.0.0

# MuJoCo
mujoco>=2.3.0
gymnasium[mujoco]>=0.29.0

# 設定ファイル
pyyaml>=6.0
```

## ディレクトリ構造

```
AutoRL_agent/
├── autorl/
│   └── adapter/
│       ├── unity_adapter.py      # NEW
│       ├── mujoco_adapter.py     # NEW
│       └── factory.py            # NEW
├── configs/                       # NEW
│   ├── unity/
│   │   └── 3dball_config.yaml
│   └── mujoco/
│       ├── hopper_config.yaml
│       └── walker2d_config.yaml
├── examples/
│   ├── unity_example.py          # NEW
│   └── mujoco_example.py         # NEW
└── tests/
    ├── test_unity_adapter.py     # NEW
    └── test_mujoco_adapter.py    # NEW
```

## 参考資料

- [Unity ML-Agents Documentation](https://github.com/Unity-Technologies/ml-agents)
- [MuJoCo Documentation](https://mujoco.readthedocs.io/)
- [Gymnasium MuJoCo Environments](https://gymnasium.farama.org/environments/mujoco/)
