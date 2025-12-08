"""
Layer 1: Brain Layer - Evaluator

学習結果を評価し、成功/失敗の判定と原因分析を行うモジュール。
"""

from typing import Dict, Any, Optional
from dataclasses import dataclass
from autorl.brain.llm_client import LLMClient


@dataclass
class EvaluationResult:
    """
    評価結果を表すデータクラス。
    """
    success: bool
    reasoning: str
    suggestions: str
    confidence: float  # 0.0-1.0


class Evaluator:
    """
    LLMを使用して学習結果を評価するクラス。
    
    学習ログや統計情報を分析し、タスクが成功したかどうかを判定する。
    失敗した場合は、原因分析と改善提案を行う。
    """
    
    def __init__(self, llm_client: LLMClient):
        """
        Args:
            llm_client: LLMクライアント
        """
        self.llm_client = llm_client
    
    def evaluate(
        self,
        task_description: str,
        success_criteria: str,
        training_stats: Dict[str, Any],
        reward_stats: Dict[str, Any],
        current_code: Optional[str] = None
    ) -> EvaluationResult:
        """
        学習結果を評価する。
        
        Args:
            task_description: タスクの説明
            success_criteria: 成功基準
            training_stats: 学習の統計情報
            reward_stats: 報酬の統計情報
            current_code: 現在の報酬関数コード（オプション）
            
        Returns:
            評価結果
        """
        prompt = self._create_evaluation_prompt(
            task_description,
            success_criteria,
            training_stats,
            reward_stats,
            current_code
        )
        
        try:
            response = self.llm_client.generate_with_json(prompt, temperature=0.3)
            result = self._parse_evaluation_response(response)
            return result
        except Exception as e:
            print(f"警告: 評価に失敗しました: {e}")
            # フォールバック: エラー時は安全のため失敗とみなす
            # ただし、平均報酬が極端に高い場合（例: 1000以上）は成功の可能性もあるが、
            # ここでは再評価を促すためにFalseとする
            return EvaluationResult(
                success=False,
                reasoning=f"評価プロセスでエラーが発生しました: {e}\n自動判定により失敗とみなします。",
                suggestions="システムエラーが発生しました。ログを確認してください。",
                confidence=0.0
            )
    
    def _create_evaluation_prompt(
        self,
        task_description: str,
        success_criteria: str,
        training_stats: Dict[str, Any],
        reward_stats: Dict[str, Any],
        current_code: Optional[str]
    ) -> str:
        """
        評価用のプロンプトを作成する。
        
        Args:
            task_description: タスクの説明
            success_criteria: 成功基準
            training_stats: 学習統計
            reward_stats: 報酬統計
            current_code: 現在のコード
            
        Returns:
            プロンプト文字列
        """
        prompt = f"""
あなたは強化学習の評価専門家です。
学習結果を分析し、タスクが成功したかどうかを判定してください。

# タスク
{task_description}

# 成功基準
{success_criteria}

# 学習統計
- 平均報酬: {training_stats.get('mean_reward', 'N/A')}
- 報酬の標準偏差: {training_stats.get('std_reward', 'N/A')}
- 平均エピソード長: {training_stats.get('mean_length', 'N/A')}
- エピソード数: {training_stats.get('num_episodes', 'N/A')}

# 報酬統計
- 最小報酬: {reward_stats.get('min', 'N/A')}
- 最大報酬: {reward_stats.get('max', 'N/A')}
- 平均報酬: {reward_stats.get('mean', 'N/A')}
"""
        
        if current_code:
            prompt += f"""

# 現在の報酬関数
```python
{current_code}
```
"""
        
        prompt += """

# 評価タスク
以下の観点から評価してください:
1. 成功基準を満たしているか
2. 学習が収束しているか（報酬が安定しているか）
3. 報酬設計に問題がないか
4. 【重要】平均エピソード長が極端に短い（例: < 50ステップ）場合、ロボットがすぐに転倒しています。この場合、生存報酬（alive_bonus）の追加や、転倒ペナルティの調整を提案してください。

# 出力形式
以下のJSON形式で出力してください:

{
  "success": true/false,
  "reasoning": "判定の理由を詳しく説明",
  "suggestions": "失敗の場合は改善提案、成功の場合は次のステップへの提案",
  "confidence": 0.0-1.0の信頼度
}
"""
        return prompt
    
    def _parse_evaluation_response(
        self,
        response: Dict[str, Any]
    ) -> EvaluationResult:
        """
        LLMのレスポンスをパースしてEvaluationResultに変換する。
        
        Args:
            response: LLMからのJSONレスポンス
            
        Returns:
            評価結果
        """
        return EvaluationResult(
            success=response.get("success", False),
            reasoning=response.get("reasoning", ""),
            suggestions=response.get("suggestions", ""),
            confidence=float(response.get("confidence", 0.5))
        )
    
    def create_feedback(
        self,
        evaluation: EvaluationResult,
        training_stats: Dict[str, Any]
    ) -> str:
        """
        評価結果から次の試行へのフィードバックを生成する。
        
        Args:
            evaluation: 評価結果
            training_stats: 学習統計
            
        Returns:
            フィードバック文字列
        """
        if evaluation.success:
            return "前回の試行は成功しました。次のフェーズに進んでください。"
        
        feedback = f"""
前回の試行は失敗しました。

【分析】
{evaluation.reasoning}

【改善提案】
{evaluation.suggestions}

【統計情報】
- 平均報酬: {training_stats.get('mean_reward', 'N/A')}
- エピソード長: {training_stats.get('mean_length', 'N/A')}

これらの情報を考慮して、報酬関数を改善してください。
"""
        return feedback
