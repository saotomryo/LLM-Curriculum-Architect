AutoRL-Agent 基本設計書 (Draft v1.0)


1. システム概要

AutoRL-Agent は、大規模言語モデル（LLM）を「メタコントローラー」として組み込んだ、自律的な強化学習フレームワークである。
ユーザーが提示した「大きな目標」を LLM が解釈・分解し、各段階における「報酬関数の設計」「ハイパーパラメータ調整」「学習実行」「評価」のサイクルを自律的に回すことで、人間のエンジニアの手を介さずにタスク達成を目指す。
最大の特徴は、「Semantic State Adapter」 の導入により、Unity, MuJoCo, Isaac Gym など異なるシミュレーター環境における差異を吸収し、LLM が環境非依存（Simulator Agnostic）でコード生成を行える点にある。

2. アーキテクチャ構成

システムは以下の4層構造で構成される。

Layer 1: Brain Layer (LLM Interface)

* 役割: 推論、計画、コード生成を行う頭脳。
* 構成要素:
    * Planner: 目標をサブゴール（カリキュラム）に分解する。
    * Coder: 意味のある変数名を用いて、Python報酬関数コードを生成する。
    * Evaluator: 学習ログや動画説明から、成功/失敗の判定と原因分析を行う。

Layer 2: Orchestrator Layer (Core Logic)

* 役割: 各コンポーネントを統括し、自律ループ（Plan-Code-Train-Eval）を制御する。
* 機能:
    * 進捗管理（現在のサブゴールは何か）。
    * 知識ベース管理（成功したパラメータの保存）。
    * リトライ制御（失敗時のフィードバックループ）。

Layer 3: Abstraction Layer (Semantic Adapter)

* 役割: シミュレーターごとの「生の観測データ」と、LLMが理解可能な「意味のある変数」の翻訳を行う。（マルチシミュレーター対応の核）
* 機能:
    * Raw Observation (Array) $\rightarrow$ Semantic State (Dict)

Layer 4: Body Layer (Execution)

* 役割: 実際の強化学習アルゴリズムとシミュレーターの実行。
* 構成要素:
    * RL Engine: Stable Baselines 3 (SB3), Ray Rllib 等。
    * Simulator: Unity ML-Agents, MuJoCo, Gym 等。
    * Dynamic Wrapper: LLM生成コードを動的に注入して報酬を上書きする仕組み。


3. クラス・モジュール設計


3.1. AutoRLManager (Main Controller)

システムのエントリーポイント。
Python



class AutoRLManager:
    def __init__(self, env, adapter, llm_client):
        self.env = env
        self.adapter = adapter  # ユーザー定義のアダプター
        self.brain = BrainModule(llm_client)
        self.executor = RLExecutor(env)

    def run(self, grand_goal: str):
        # 1. 目標分解
        curriculum = self.brain.plan(grand_goal)
        
        # 2. カリキュラム実行ループ
        for task in curriculum:
            self._execute_task_loop(task)

    def _execute_task_loop(self, task):
        # 成功するまで設計・学習・評価を繰り返す
        while not task.completed:
            # 意味のある変数名リストを取得
            state_semantics = self.adapter.get_semantics()
            
            # 報酬関数コード生成 (変数名リストを使用)
            design = self.brain.code_reward(task, available_vars=state_semantics)
            
            # 学習実行 (動的Wrapperを使用)
            logs = self.executor.train(design, self.adapter)
            
            # 評価
            result = self.brain.evaluate(logs)
            if result.success:
                task.completed = True
                self.executor.save_checkpoint()
            else:
                self.brain.feedback(result.reasoning)

3.2. SemanticAdapter (Abstract Base Class)

ユーザーはこのクラスを継承して、自分のシミュレーター環境に合わせた変換ロジックを実装する。
Python



class SemanticAdapter:
    @abstractmethod
    def translate(self, raw_obs, raw_info) -> dict:
        """
        生の観測値を、LLMが理解できる辞書形式に変換する。
        例: return {"velocity_x": raw_obs[0], "height": raw_obs[1]}
        """
        pass

    def get_semantics(self) -> list[str]:
        """利用可能な変数名のリストを返す (LLMのプロンプトに使用)"""
        pass

3.3. DynamicRewardWrapper (Gym Wrapper)

LLMが生成したコードを学習環境に適用するためのラッパー。
Python



class DynamicRewardWrapper(gym.Wrapper):
    def __init__(self, env, reward_code_str, adapter):
        super().__init__(env)
        self.adapter = adapter
        # 文字列コードを実行可能な関数オブジェクトにコンパイル
        self.custom_reward_func = self._compile_code(reward_code_str)

    def step(self, action):
        obs, orig_reward, done, info = self.env.step(action)
        
        # 1. 生データ -> 意味のあるデータへ変換
        semantic_state = self.adapter.translate(obs, info)
        
        # 2. LLM生成関数で報酬計算
        new_reward = self.custom_reward_func(semantic_state, action)
        
        return obs, new_reward, done, info


4. データフローと処理プロセス

1. Goal Setting: ユーザーが自然言語で目標を入力。
    * 例: "二足歩行ロボットを前方に走らせる"
2. Planning: Planner (LLM) が目標をサブゴールに分解。
    * 例: Phase 1: 直立維持, Phase 2: 片足バランス, Phase 3: 歩行
3. Context Extraction: Adapter から利用可能な変数名リストを抽出。
    * 例: ['torso_y', 'velocity_x', 'foot_contact_r', ...]
4. Coding: Coder (LLM) が変数名を使って報酬関数 (compute_reward) を生成。
5. Injection: 生成されたコードを DynamicRewardWrapper に注入。
6. Training: RL Engine が学習を開始。ステップごとに Adapter が観測値を変換し、注入された関数が報酬を計算する。
7. Evaluation: 学習結果（ログ、動画等）を Evaluator (LLM) が分析し、次のアクション（次へ進む or コード修正）を決定。


5. 技術的課題と対策

課題	対策
シミュレーター依存性	Semantic Adapter パターンの採用。LLMはシミュレーターAPIを知る必要がなく、変数名（意味）のみでロジックを記述する。
コード実行の安全性	生成コード内で import os 等の危険な操作を禁止するバリデーション層を設ける。また、報酬計算関数のみスコープを限定して exec する。
破滅的忘却	学習済みモデルの重みをロードして再開（Fine-tuning）。将来的には、以前のタスクでの成功時のポリシー出力とのKLダイバージェンスをペナルティ項として自動追加する機能を実装。
学習の停滞	単なる報酬値だけでなく、エピソード長、行動の分散（同じ動きをしていないか）などの統計情報をLLMにフィードバックし、パラメータ調整（探索ノイズの増加など）を提案させる。

6. 開発ロードマップ（推奨）


Phase 1: プロトタイプ (PoC)

* 環境: OpenAI Gym (CartPole または Pendulum)
* 目標: Adapterパターンの検証と、LLMによる報酬コード生成→注入→学習のサイクルが回ることの確認。
* 実装: Pythonスクリプトベース。

Phase 2: マルチシミュレーター対応

* 環境: Unity ML-Agents (3D Ball 等のシンプル環境)
* 目標: Unity環境に対して、Python側からAdapter経由で報酬を制御できるかの検証。

Phase 3: 自律化・ライブラリ化

* 機能: 目標分解機能の実装。エラー時の自動リトライロジックの実装。
* 成果物: pip install 可能なライブラリ形式へのパッケージング。

このドキュメントをベースに、まずはPhase 1の実装に着手するのが良いかと思います。
