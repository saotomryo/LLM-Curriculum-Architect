"""
NetworkArchitectDesignerのユニットテスト
"""

import pytest
from unittest.mock import Mock, MagicMock
from autorl.brain.network_designer import NetworkArchitectDesigner
from autorl.brain.llm_client import LLMClient


class TestNetworkArchitectDesigner:
    """NetworkArchitectDesignerのテストクラス"""
    
    def setup_method(self):
        """テストの前処理"""
        self.mock_llm = Mock(spec=LLMClient)
        self.designer = NetworkArchitectDesigner(self.mock_llm)
    
    def test_design_network_success(self):
        """正常なネットワーク設計のテスト"""
        # LLMのモックレスポンス
        mock_response = """
        ```json
        {
            "task_complexity": "simple",
            "algorithm": "PPO",
            "policy_type": "MlpPolicy",
            "net_arch": [64, 64],
            "activation_fn": "tanh",
            "learning_rate": 0.0003,
            "reasoning": "単純なタスクなので小さなネットワークを選択"
        }
        ```
        """
        self.mock_llm.generate.return_value = mock_response
        
        config = self.designer.design_network(
            task_description="CartPoleバランス",
            observation_space_info="Box(4,)",
            action_space_info="Discrete(2)"
        )
        
        assert config["algorithm"] == "PPO"
        assert config["net_arch"] == [64, 64]
        assert config["activation_fn"] == "tanh"
        assert config["learning_rate"] == 0.0003
    
    def test_design_network_complex_task(self):
        """複雑なタスクのネットワーク設計テスト"""
        mock_response = """
        {
            "task_complexity": "complex",
            "algorithm": "PPO",
            "policy_type": "MlpPolicy",
            "net_arch": [256, 256, 256],
            "activation_fn": "relu",
            "learning_rate": 0.0001,
            "reasoning": "複雑なタスクなので深いネットワークが必要"
        }
        """
        self.mock_llm.generate.return_value = mock_response
        
        config = self.designer.design_network(
            task_description="Humanoid歩行",
            observation_space_info="Box(376,)",
            action_space_info="Box(17,)"
        )
        
        assert config["net_arch"] == [256, 256, 256]
        assert config["activation_fn"] == "relu"
    
    def test_invalid_json_response(self):
        """不正なJSONレスポンスのハンドリングテスト"""
        self.mock_llm.generate.return_value = "This is not JSON"
        
        config = self.designer.design_network(
            task_description="Test",
            observation_space_info="Test",
            action_space_info="Test"
        )
        
        # デフォルト設定が返されることを確認
        assert config["algorithm"] == "PPO"
        assert config["net_arch"] == [64, 64]
        assert "reasoning" in config
    
    def test_missing_keys_in_response(self):
        """必須キーが欠けている場合の補完テスト"""
        mock_response = """
        {
            "algorithm": "PPO",
            "net_arch": [128, 128]
        }
        """
        self.mock_llm.generate.return_value = mock_response
        
        config = self.designer.design_network(
            task_description="Test",
            observation_space_info="Test",
            action_space_info="Test"
        )
        
        # 指定された値は保持
        assert config["net_arch"] == [128, 128]
        
        # 欠けている値はデフォルト値で補完
        assert config["activation_fn"] == "tanh"
        assert config["learning_rate"] == 0.0003
    
    def test_invalid_values_correction(self):
        """不正な値の自動修正テスト"""
        mock_response = """
        {
            "algorithm": "UnknownAlgo",
            "activation_fn": "sigmoid",
            "net_arch": "not_a_list"
        }
        """
        self.mock_llm.generate.return_value = mock_response
        
        config = self.designer.design_network(
            task_description="Test",
            observation_space_info="Test",
            action_space_info="Test"
        )
        
        # 不正な値は修正される
        assert config["algorithm"] == "PPO"
        assert config["activation_fn"] == "tanh"
        assert config["net_arch"] == [64, 64]
