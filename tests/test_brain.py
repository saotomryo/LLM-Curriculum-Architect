"""
Brain Moduleのユニットテスト（モックを使用）
"""

import pytest
from unittest.mock import Mock, MagicMock
from autorl.brain.planner import Planner, SubGoal
from autorl.brain.coder import Coder
from autorl.brain.evaluator import Evaluator, EvaluationResult


class TestPlanner:
    """Plannerのテストクラス"""
    
    def setup_method(self):
        """各テストメソッドの前に実行される"""
        self.mock_llm = Mock()
        self.planner = Planner(self.mock_llm)
    
    def test_plan_success(self):
        """正常な目標分解のテスト"""
        # モックのレスポンスを設定
        mock_response = {
            "subgoals": [
                {
                    "name": "Phase 1: Balance",
                    "description": "Keep the pole upright",
                    "success_criteria": "Average reward > 50",
                    "phase": 1
                },
                {
                    "name": "Phase 2: Long Balance",
                    "description": "Keep the pole upright for 200 steps",
                    "success_criteria": "Average episode length > 200",
                    "phase": 2
                }
            ]
        }
        self.mock_llm.generate_with_json.return_value = mock_response
        
        # 目標分解を実行
        environment_info = {
            "available_variables": ["cart_position", "pole_angle"],
            "variable_descriptions": {}
        }
        subgoals = self.planner.plan("Balance the pole", environment_info)
        
        # 結果を検証
        assert len(subgoals) == 2
        assert subgoals[0].name == "Phase 1: Balance"
        assert subgoals[0].phase == 1
        assert subgoals[1].phase == 2
        assert not subgoals[0].completed
    
    def test_plan_with_llm_error(self):
        """LLMエラー時のフォールバック動作をテスト"""
        # LLMがエラーを返す
        self.mock_llm.generate_with_json.side_effect = Exception("API Error")
        
        environment_info = {
            "available_variables": ["cart_position"],
            "variable_descriptions": {}
        }
        subgoals = self.planner.plan("Test goal", environment_info)
        
        # フォールバック: 単一のサブゴールが返される
        assert len(subgoals) == 1
        assert subgoals[0].name == "Main Goal"
    
    def test_update_subgoal_status_success(self):
        """サブゴールの成功時のステータス更新をテスト"""
        subgoal = SubGoal(
            name="Test",
            description="Test task",
            success_criteria="Test",
            phase=1
        )
        
        self.planner.update_subgoal_status(subgoal, success=True)
        
        assert subgoal.completed
        assert subgoal.attempts == 1
    
    def test_update_subgoal_status_failure(self):
        """サブゴールの失敗時のステータス更新をテスト"""
        subgoal = SubGoal(
            name="Test",
            description="Test task",
            success_criteria="Test",
            phase=1,
            max_attempts=3
        )
        
        self.planner.update_subgoal_status(subgoal, success=False)
        
        assert not subgoal.completed
        assert subgoal.attempts == 1


class TestCoder:
    """Coderのテストクラス"""
    
    def setup_method(self):
        """各テストメソッドの前に実行される"""
        self.mock_llm = Mock()
        self.coder = Coder(self.mock_llm)
    
    def test_generate_reward_function_success(self):
        """報酬関数の正常な生成をテスト"""
        # モックのレスポンス
        mock_code = """```python
def compute_reward(state: dict, action: int) -> float:
    return 1.0 - state["pole_angle_abs"]
```"""
        self.mock_llm.generate.return_value = mock_code
        
        # 報酬関数を生成
        code = self.coder.generate_reward_function(
            task_description="Balance the pole",
            available_vars=["pole_angle_abs"],
            var_descriptions={"pole_angle_abs": "Absolute pole angle"}
        )
        
        # 結果を検証
        assert "def compute_reward" in code
        assert "pole_angle_abs" in code
    
    def test_generate_reward_function_with_feedback(self):
        """フィードバック付きの生成をテスト"""
        mock_code = """```python
def compute_reward(state: dict, action: int) -> float:
    return 2.0
```"""
        self.mock_llm.generate.return_value = mock_code
        
        code = self.coder.generate_reward_function(
            task_description="Test",
            available_vars=["var1"],
            var_descriptions={},
            feedback="Previous attempt failed"
        )
        
        # フィードバックが履歴に追加されることを確認
        assert len(self.coder.feedback_history) == 1
        assert "def compute_reward" in code
    
    def test_extract_code_without_markdown(self):
        """マークダウンブロックなしのコード抽出をテスト"""
        raw_code = """def compute_reward(state: dict, action: int) -> float:
    return 1.0"""
        self.mock_llm.generate.return_value = raw_code
        
        code = self.coder.generate_reward_function(
            task_description="Test",
            available_vars=[],
            var_descriptions={}
        )
        
        assert "def compute_reward" in code
    
    def test_missing_compute_reward_function(self):
        """compute_reward関数がない場合のエラーをテスト"""
        mock_code = """```python
def wrong_name(state: dict, action: int) -> float:
    return 1.0
```"""
        self.mock_llm.generate.return_value = mock_code
        
        with pytest.raises(RuntimeError, match="報酬関数の生成に失敗"):
            self.coder.generate_reward_function(
                task_description="Test",
                available_vars=[],
                var_descriptions={}
            )


class TestEvaluator:
    """Evaluatorのテストクラス"""
    
    def setup_method(self):
        """各テストメソッドの前に実行される"""
        self.mock_llm = Mock()
        self.evaluator = Evaluator(self.mock_llm)
    
    def test_evaluate_success(self):
        """成功評価のテスト"""
        # モックのレスポンス
        mock_response = {
            "success": True,
            "reasoning": "Task completed successfully",
            "suggestions": "Move to next phase",
            "confidence": 0.9
        }
        self.mock_llm.generate_with_json.return_value = mock_response
        
        # 評価を実行
        result = self.evaluator.evaluate(
            task_description="Balance pole",
            success_criteria="Reward > 100",
            training_stats={"mean_reward": 150.0},
            reward_stats={"mean": 5.0}
        )
        
        # 結果を検証
        assert result.success
        assert result.confidence == 0.9
        assert "successfully" in result.reasoning
    
    def test_evaluate_failure(self):
        """失敗評価のテスト"""
        mock_response = {
            "success": False,
            "reasoning": "Reward too low",
            "suggestions": "Increase reward for upright position",
            "confidence": 0.8
        }
        self.mock_llm.generate_with_json.return_value = mock_response
        
        result = self.evaluator.evaluate(
            task_description="Balance pole",
            success_criteria="Reward > 100",
            training_stats={"mean_reward": 50.0},
            reward_stats={"mean": 2.0}
        )
        
        assert not result.success
        assert "low" in result.reasoning.lower()
    
    def test_evaluate_with_llm_error(self):
        """LLMエラー時のフォールバック動作をテスト"""
        self.mock_llm.generate_with_json.side_effect = Exception("API Error")
        
        # 平均報酬が正の場合
        result = self.evaluator.evaluate(
            task_description="Test",
            success_criteria="Test",
            training_stats={"mean_reward": 10.0},
            reward_stats={}
        )
        
        assert result.success  # 正の報酬なので成功とみなす
        assert result.confidence == 0.5
    
    def test_create_feedback_for_success(self):
        """成功時のフィードバック生成をテスト"""
        evaluation = EvaluationResult(
            success=True,
            reasoning="Good job",
            suggestions="Next phase",
            confidence=0.9
        )
        
        feedback = self.evaluator.create_feedback(
            evaluation,
            training_stats={"mean_reward": 100.0}
        )
        
        assert "成功" in feedback
    
    def test_create_feedback_for_failure(self):
        """失敗時のフィードバック生成をテスト"""
        evaluation = EvaluationResult(
            success=False,
            reasoning="Reward too low",
            suggestions="Improve reward shaping",
            confidence=0.7
        )
        
        feedback = self.evaluator.create_feedback(
            evaluation,
            training_stats={"mean_reward": 20.0, "mean_length": 50.0}
        )
        
        assert "失敗" in feedback
        assert "Reward too low" in feedback
        assert "Improve reward shaping" in feedback
