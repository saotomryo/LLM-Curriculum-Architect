"""
Layer 1: Brain Layer - Planner

大きな目標をサブゴール（カリキュラム）に分解するモジュール。
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
from autorl.brain.llm_client import LLMClient


@dataclass
class SubGoal:
    """
    サブゴールを表すデータクラス。
    """
    name: str
    description: str
    success_criteria: str
    phase: int
    completed: bool = False
    attempts: int = 0
    max_attempts: int = 5
    feedback: Optional[str] = None  # 前回の試行からのシステムフィードバック
    user_feedback: Optional[str] = None  # ユーザーからの手動フィードバック
    last_attempt_code: Optional[str] = None  # 前回の報酬関数コード
    last_attempt_stats: Optional[Dict[str, Any]] = None  # 前回の学習統計
    history: List[Dict[str, Any]] = None  # 過去の試行履歴（コード、統計、評価）

    def __post_init__(self):
        if self.history is None:
            self.history = []

    def to_dict(self) -> Dict[str, Any]:
        """辞書形式に変換する"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SubGoal':
        """辞書からインスタンスを生成する"""
        return cls(**data)


class Planner:
    """
    LLMを使用して大きな目標をサブゴールに分解するクラス。
    
    カリキュラム学習のアプローチを採用し、簡単なタスクから段階的に
    難しいタスクへと進めるようにする。
    """
    
    def __init__(self, llm_client: LLMClient):
        """
        Args:
            llm_client: LLMクライアント
        """
        self.llm_client = llm_client
    
    def plan(
        self,
        grand_goal: str,
        environment_info: Dict[str, Any]
    ) -> List[SubGoal]:
        """
        大きな目標をサブゴールに分解する。
        
        Args:
            grand_goal: ユーザーが提示した大きな目標
            environment_info: 環境に関する情報（利用可能な変数など）
            
        Returns:
            サブゴールのリスト
        """
        # ロボットの特性を分析
        print("環境情報からロボットの特性を分析しています...")
        robot_analysis = self.analyze_robot_characteristics(environment_info)
        print(f"分析結果: {robot_analysis[:100]}...")
        
        prompt = self._create_planning_prompt(grand_goal, environment_info, robot_analysis)
        
        try:
            response = self.llm_client.generate_with_json(prompt, temperature=0.3)
            subgoals = self._parse_planning_response(response)
            return subgoals
        except Exception as e:
            print(f"警告: 目標分解に失敗しました: {e}")
            # フォールバック: 単一のサブゴールとして扱う
            return [SubGoal(
                name="Main Goal",
                description=grand_goal,
                success_criteria="タスクを成功させる",
                phase=1
            )]
    
    def analyze_robot_characteristics(self, environment_info: Dict[str, Any]) -> str:
        """
        環境情報からロボットの特性を分析する。
        """
        available_vars = environment_info.get("available_variables", [])
        var_descriptions = environment_info.get("variable_descriptions", {})
        
        prompt = f"""
あなたはロボット工学と物理シミュレーションの専門家です。
以下の環境情報（観測変数）から、このロボットの身体的特性と制御の難易度を分析してください。

# 観測変数
"""
        for var in available_vars:
            desc = var_descriptions.get(var, "説明なし")
            prompt += f"- {var}: {desc}\n"
            
        prompt += """
# 分析要件
1. このロボットは静的バランス（その場での静止）が可能か、それとも動的バランス（動き続けること）が必要か？
2. 制御の難易度はどの程度か？
3. このロボットにとって「自然な状態」とは何か？（例: 直立、ホッピング、歩行など）
4. 初期の学習フェーズで推奨される簡単なタスクは何か？
5. 避けるべき「無理なタスク」は何か？

# 出力形式
分析結果を200文字程度の日本語で簡潔にまとめてください。
"""
        try:
            return self.llm_client.generate(prompt, temperature=0.3)
        except Exception:
            return "ロボットの特性分析に失敗しました。"

    def _create_planning_prompt(
        self,
        grand_goal: str,
        environment_info: Dict[str, Any],
        robot_analysis: str
    ) -> str:
        """
        目標分解用のプロンプトを作成する。
        
        Args:
            grand_goal: 大きな目標
            environment_info: 環境情報
            robot_analysis: ロボットの特性分析結果
            
        Returns:
            プロンプト文字列
        """
        available_vars = environment_info.get("available_variables", [])
        var_descriptions = environment_info.get("variable_descriptions", {})
        
        prompt = f"""
あなたは強化学習のカリキュラム設計の専門家です。
ユーザーが提示した大きな目標を、段階的に達成可能なサブゴールに分解してください。

# ロボットの特性分析
{robot_analysis}

# 大きな目標
{grand_goal}

# 環境情報
利用可能な観測変数:
"""
        for var in available_vars:
            desc = var_descriptions.get(var, "説明なし")
            prompt += f"- {var}: {desc}\n"
        
        prompt += """

# 要件
1. ロボットの特性分析に基づき、無理のないタスクを設定してください
2. 簡単なタスクから難しいタスクへと段階的に進むようにしてください
   - 【重要】上記分析で「静的バランスが困難」とされている場合、Phase 1で「静止」を強制せず、「移動しても良いので生存する」ことを目標に設定してください。
3. 各サブゴールは明確な成功基準を持つべきです
4. 通常は3-5個のサブゴールに分解してください
5. 各サブゴールには以下の情報を含めてください:
   - name: サブゴールの名前
   - description: 詳細な説明
   - success_criteria: 成功と判定する基準
   - phase: フェーズ番号（1から順番に）

# 出力形式
以下のJSON形式で出力してください:

{
  "subgoals": [
    {
      "name": "Phase 1: ...",
      "description": "...",
      "success_criteria": "...",
      "phase": 1
    },
    ...
  ]
}
"""
        return prompt
    
    def _parse_planning_response(self, response: Dict[str, Any]) -> List[SubGoal]:
        """
        LLMのレスポンスをパースしてSubGoalのリストに変換する。
        
        Args:
            response: LLMからのJSONレスポンス
            
        Returns:
            SubGoalのリスト
        """
        subgoals = []
        
        for sg_data in response.get("subgoals", []):
            subgoal = SubGoal(
                name=sg_data.get("name", "Unnamed Goal"),
                description=sg_data.get("description", ""),
                success_criteria=sg_data.get("success_criteria", ""),
                phase=sg_data.get("phase", 1)
            )
            subgoals.append(subgoal)
        
        # フェーズ番号でソート
        subgoals.sort(key=lambda x: x.phase)
        
        return subgoals
    
    def update_subgoal_status(
        self,
        subgoal: SubGoal,
        success: bool
    ) -> None:
        """
        サブゴールのステータスを更新する。
        
        Args:
            subgoal: 更新するサブゴール
            success: 成功したかどうか
        """
        subgoal.attempts += 1
        
        if success:
            subgoal.completed = True
            print(f"✓ サブゴール '{subgoal.name}' を達成しました！")
        else:
            if subgoal.attempts >= subgoal.max_attempts:
                print(f"✗ サブゴール '{subgoal.name}' は最大試行回数に達しました。")
            else:
                remaining = subgoal.max_attempts - subgoal.attempts
                print(f"→ サブゴール '{subgoal.name}' を再試行します（残り{remaining}回）")

    def replan(
        self,
        grand_goal: str,
        environment_info: Dict[str, Any],
        failed_subgoal: SubGoal,
        robot_analysis: str = ""
    ) -> List[SubGoal]:
        """
        失敗したサブゴールに基づいてカリキュラムを再計画する。
        
        Args:
            grand_goal: 大きな目標
            environment_info: 環境情報
            failed_subgoal: 失敗したサブゴール（履歴情報を含む）
            robot_analysis: ロボットの特性分析（オプション）
            
        Returns:
            新しいサブゴールのリスト
        """
        print("\n=== カリキュラムの再計画（リプランニング）を実行します ===")
        
        # ロボット分析がない場合は実行
        if not robot_analysis:
            print("環境情報からロボットの特性を分析しています...")
            robot_analysis = self.analyze_robot_characteristics(environment_info)
        
        print(f"分析結果: {robot_analysis[:100]}...")
        
        prompt = self._create_replanning_prompt(
            grand_goal, 
            environment_info, 
            failed_subgoal, 
            robot_analysis
        )
        
        try:
            response = self.llm_client.generate_with_json(prompt, temperature=0.4)
            new_subgoals = self._parse_planning_response(response)
            
            print(f"新しいカリキュラムが生成されました（{len(new_subgoals)}フェーズ）")
            for sg in new_subgoals:
                print(f"- Phase {sg.phase}: {sg.name}")
            
            return new_subgoals
        except Exception as e:
            print(f"警告: 再計画に失敗しました: {e}")
            # フォールバック: 元のゴールを緩和して返す（簡易的な実装）
            return [SubGoal(
                name="Phase 1: 生存優先（再計画）",
                description=f"生存することを最優先とし、{failed_subgoal.name}の要件を緩和したタスク。",
                success_criteria="転倒せずに一定時間生存する",
                phase=1
            )]

    def _create_replanning_prompt(
        self,
        grand_goal: str,
        environment_info: Dict[str, Any],
        failed_subgoal: SubGoal,
        robot_analysis: str
    ) -> str:
        """再計画用のプロンプトを作成する"""
        
        available_vars = environment_info.get("available_variables", [])
        var_descriptions = environment_info.get("variable_descriptions", {})
        
        # 過去の失敗理由をまとめる
        failure_summary = ""
        if failed_subgoal.history:
            recent_attempts = failed_subgoal.history[-5:] # 直近5件
            for i, record in enumerate(recent_attempts, 1):
                res = record.get('evaluation', {})
                stats = record.get('stats', {})
                failure_summary += f"- 試行{i} (Mean Reward: {stats.get('mean_reward', 'N/A')}): {res.get('reasoning', '')[:100]}...\n"
        
        prompt = f"""
あなたは強化学習のカリキュラム設計の専門家です。
現在、エージェントは以下のタスクで学習に行き詰まっており、何度も失敗しています。
これまでの失敗を踏まえ、**実行可能で現実的な新しいカリキュラム（サブゴールのリスト）** を再設計してください。

# ロボットの特性分析
{robot_analysis}

# 大きな目標
{grand_goal}

# 失敗したフェーズ
名前: {failed_subgoal.name}
説明: {failed_subgoal.description}
成功基準: {failed_subgoal.success_criteria}

# 失敗の経緯（直近の試行）
{failure_summary}

# 環境情報
利用可能な観測変数:
"""
        for var in available_vars:
            desc = var_descriptions.get(var, "説明なし")
            prompt += f"- {var}: {desc}\n"
            
        prompt += """
# 再計画の要件
1. **なぜ失敗したかを分析し、これまでのアプローチが間違っていたことを前提に** 新しい計画を立ててください。
   - 例: 「静止」が難しすぎるなら、「移動」を許可する、あるいは「生存」のみを目標にするなど。
2. 最初のフェーズは、エージェントが**確実に成功体験を得られるレベル**まで難易度を下げてください。
3. 最終的に大きな目標に到達できるようなステップを組んでください。

# 出力形式
以下のJSON形式で出力してください:

{
  "subgoals": [
    {
      "name": "Phase 1: ... (再設計)",
      "description": "...",
      "success_criteria": "...",
      "phase": 1
    },
    ...
  ]
}
"""
        return prompt

