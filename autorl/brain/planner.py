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
        prompt = self._create_planning_prompt(grand_goal, environment_info)
        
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
    
    def _create_planning_prompt(
        self,
        grand_goal: str,
        environment_info: Dict[str, Any]
    ) -> str:
        """
        目標分解用のプロンプトを作成する。
        
        Args:
            grand_goal: 大きな目標
            environment_info: 環境情報
            
        Returns:
            プロンプト文字列
        """
        available_vars = environment_info.get("available_variables", [])
        var_descriptions = environment_info.get("variable_descriptions", {})
        
        prompt = f"""
あなたは強化学習のカリキュラム設計の専門家です。
ユーザーが提示した大きな目標を、段階的に達成可能なサブゴールに分解してください。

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
1. 簡単なタスクから難しいタスクへと段階的に進むようにしてください
   - 例: Phase 1は「転倒せずに生存する」などの非常に基本的な目標から始めることを推奨します。
   - 【重要】HopperやWalker2dなどのロボットは、構造的に「その場での静止」が非常に困難です（動的バランスが必要）。Phase 1で「静止」を強制せず、「移動しても良いので生存する」ことを目標に設定してください。
2. 各サブゴールは明確な成功基準を持つべきです
3. 通常は3-5個のサブゴールに分解してください
4. 各サブゴールには以下の情報を含めてください:
   - name: サブゴールの名前
   - description: 詳細な説明
   - success_criteria: 成功と判定する基準
   - phase: フェーズ番号（1から順番に）

# 出力形式
以下のJSON形式で出力してください:

{
  "subgoals": [
    {
      "name": "Phase 1: 基本動作",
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
