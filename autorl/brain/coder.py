"""
Layer 1: Brain Layer - Coder

報酬関数のコードを生成するモジュール。
"""

from typing import List, Dict, Any, Optional
from autorl.brain.llm_client import LLMClient


class Coder:
    """
    LLMを使用して報酬関数のPythonコードを生成するクラス。
    
    意味のある変数名を使用して、人間が読みやすく、LLMが理解しやすい
    報酬関数を生成する。
    """
    
    def __init__(self, llm_client: LLMClient):
        """
        Args:
            llm_client: LLMクライアント
        """
        self.llm_client = llm_client
        self.feedback_history: List[str] = []
    
    def generate_reward_function(
        self,
        task_description: str,
        available_vars: List[str],
        var_descriptions: Dict[str, str],
        feedback: Optional[str] = None,
        previous_code: Optional[str] = None,
        previous_stats: Optional[Dict[str, Any]] = None,
        history: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        """
        報酬関数のコードを生成する。
        
        Args:
            task_description: タスクの説明
            available_vars: 利用可能な変数名のリスト
            var_descriptions: 各変数の説明
            feedback: 前回の試行からのフィードバック（オプション）
            previous_code: 前回のコード（オプション）
            previous_stats: 前回の統計（オプション）
            history: 過去の試行履歴（オプション）
            
        Returns:
            生成された報酬関数のコード
        """
        prompt = self._create_coding_prompt(
            task_description,
            available_vars,
            var_descriptions,
            feedback,
            previous_code,
            previous_stats,
            history
        )
        
        try:
            response = self.llm_client.generate(prompt, temperature=0.5)
            code = self._extract_code(response)
            
            # フィードバックを履歴に追加
            if feedback:
                self.feedback_history.append(feedback)
            
            return code
        except Exception as e:
            raise RuntimeError(f"報酬関数の生成に失敗しました: {e}")
    
    def _create_coding_prompt(
        self,
        task_description: str,
        available_vars: List[str],
        var_descriptions: Dict[str, str],
        feedback: Optional[str],
        previous_code: Optional[str],
        previous_stats: Optional[Dict[str, Any]],
        history: Optional[List[Dict[str, Any]]]
    ) -> str:
        """
        コード生成用のプロンプトを作成する。
        
        Args:
            task_description: タスクの説明
            available_vars: 利用可能な変数
            var_descriptions: 変数の説明
            feedback: フィードバック
            previous_code: 前回のコード
            previous_stats: 前回の統計
            history: 過去の試行履歴
            
        Returns:
            プロンプト文字列
        """
        prompt = f"""
あなたは強化学習の報酬関数設計の専門家です。
以下のタスクを達成するための報酬関数をPythonで実装してください。

# タスク
{task_description}

# 利用可能な観測変数
以下の変数を使用できます:
"""
        for var in available_vars:
            desc = var_descriptions.get(var, "説明なし")
            prompt += f"- {var}: {desc}\n"
        
        prompt += """

# 報酬関数の要件
1. 関数名は必ず `compute_reward` としてください
2. 引数は `(state: dict, action: int)` としてください
   - state: 上記の変数名をキーとした辞書
   - action: エージェントが選択したアクション
3. 戻り値は float 型の報酬値としてください
4. numpy関数は `np.` プレフィックスで使用できます（例: np.abs, np.sqrt）
5. 【重要】import文は使用できません（自動的に削除されます）。numpy関数は `np.` で直接使用してください。
6. 報酬は以下の要素を考慮してください:
   - 目標達成に近づく行動には正の報酬
   - 望ましくない状態には負の報酬
   - 報酬のスケールは -10.0 から +10.0 程度が適切です
   - 【重要】Hopperなどのロボット環境では、転倒せずに生存すること自体に報酬を与える「生存ボーナス（alive_bonus）」が非常に有効です（例: ステップごとに +1.0）。
   - 報酬が無限大やNaNにならないように注意してください。

# コーディングガイドライン
- シンプルで読みやすいコードを書いてください
- 複雑な条件分岐は避け、数式ベースの報酬設計を優先してください
- コメントで報酬設計の意図を説明してください
"""
        
        if feedback:
            prompt += f"""

# 前回の試行からのフィードバック
{feedback}
"""

        # 履歴情報の追加
        if history and len(history) > 0:
            prompt += "\n# 過去の試行履歴\n"
            # 直近3回分を表示
            recent_history = history[-3:]
            for i, record in enumerate(recent_history, 1):
                attempt_idx = len(history) - len(recent_history) + i
                stats = record.get('stats', {})
                eval_res = record.get('evaluation', {})
                prompt += f"""
## 試行 {attempt_idx}
- 結果: {'成功' if eval_res.get('success') else '失敗'}
- 平均報酬: {stats.get('mean_reward', 'N/A')}
- 平均エピソード長: {stats.get('mean_length', 'N/A')}
- 理由/分析: {eval_res.get('reasoning', 'N/A')[:200]}...
"""
            prompt += "\nこれらの履歴を踏まえ、同じ失敗を繰り返さないように改善してください。\n"

        elif previous_stats: # 履歴がない場合は前回の統計を使用
            prompt += f"""
# 前回の学習統計
- 平均報酬: {previous_stats.get('mean_reward', 'N/A')}
- 平均エピソード長: {previous_stats.get('mean_length', 'N/A')}
- エピソード数: {previous_stats.get('num_episodes', 'N/A')}
"""

        if previous_code:
            prompt += f"""
# 直前の報酬関数コード
以下は前回使用したコードです。これをベースに改善してください。
```python
{previous_code}
```
"""
            prompt += "\n上記のフィードバックと履歴を考慮して、報酬関数を改善してください。\n"
        
        # 簡易履歴（テキストのみ、historyがない場合）
        if not history and self.feedback_history:
            prompt += "\n# 過去のフィードバック履歴\n"
            for i, fb in enumerate(self.feedback_history[-3:], 1):  # 最新3件のみ
                prompt += f"{i}. {fb}\n"
        
        prompt += """

# 出力形式
Pythonコードのみを出力してください。説明文は不要です。
コードは ```python と ``` で囲んでください。

例:
```python
def compute_reward(state: dict, action: int) -> float:
    # 目標に近づくほど高い報酬
    reward = 0.0
    
    # ポールを垂直に保つことに報酬
    reward += 1.0 - state["pole_angle_abs"]
    
    # カートが中心にいることに報酬
    reward -= 0.1 * state["cart_position"] ** 2
    
    return reward
```
"""
        return prompt
    
    def _extract_code(self, response: str) -> str:
        """
        LLMのレスポンスからPythonコードを抽出する。
        
        Args:
            response: LLMからのレスポンス
            
        Returns:
            抽出されたコード
        """
        import re
        
        # ```python ... ``` ブロックを抽出
        code_match = re.search(r'```python\s*(.*?)\s*```', response, re.DOTALL)
        if code_match:
            code = code_match.group(1)
        else:
            # マークダウンブロックがない場合は全体をコードとして扱う
            code = response
        
        # 基本的な検証
        if 'def compute_reward' not in code:
            raise ValueError(
                "生成されたコードに 'compute_reward' 関数が含まれていません。"
            )
        
        return code.strip()
    
    def clear_feedback_history(self):
        """フィードバック履歴をクリアする。"""
        self.feedback_history.clear()
