"""
DynamicRewardWrapperのユニットテスト
"""

import pytest
import numpy as np
import gymnasium as gym
from autorl.executor.dynamic_wrapper import DynamicRewardWrapper
from autorl.adapter.cartpole_adapter import CartPoleAdapter


class TestDynamicRewardWrapper:
    """DynamicRewardWrapperのテストクラス"""
    
    def setup_method(self):
        """各テストメソッドの前に実行される"""
        self.env = gym.make("CartPole-v1")
        self.adapter = CartPoleAdapter()
    
    def teardown_method(self):
        """各テストメソッドの後に実行される"""
        self.env.close()
    
    def test_wrapper_initialization(self):
        """ラッパーの初期化をテスト"""
        reward_code = """
def compute_reward(state: dict, action: int) -> float:
    return 1.0
"""
        wrapper = DynamicRewardWrapper(self.env, reward_code, self.adapter)
        
        assert wrapper.adapter == self.adapter
        assert wrapper.custom_reward_func is not None
    
    def test_simple_reward_function(self):
        """シンプルな報酬関数のテスト"""
        reward_code = """
def compute_reward(state: dict, action: int) -> float:
    return 1.0
"""
        wrapper = DynamicRewardWrapper(self.env, reward_code, self.adapter)
        
        obs, info = wrapper.reset()
        obs, reward, terminated, truncated, info = wrapper.step(0)
        
        # カスタム報酬が適用されていることを確認
        assert reward == 1.0
        assert "original_reward" in info
        assert "custom_reward" in info
        assert info["custom_reward"] == 1.0
    
    def test_state_based_reward_function(self):
        """状態に基づく報酬関数のテスト"""
        reward_code = """
def compute_reward(state: dict, action: int) -> float:
    # ポールが垂直に近いほど高い報酬
    return 1.0 - state["pole_angle_abs"]
"""
        wrapper = DynamicRewardWrapper(self.env, reward_code, self.adapter)
        
        obs, info = wrapper.reset()
        obs, reward, terminated, truncated, info = wrapper.step(0)
        
        # 報酬が計算されていることを確認
        assert isinstance(reward, (int, float))
        assert "semantic_state" in info
        assert "pole_angle_abs" in info["semantic_state"]
    
    def test_numpy_functions_in_reward(self):
        """numpy関数を使用する報酬関数のテスト"""
        reward_code = """
def compute_reward(state: dict, action: int) -> float:
    import numpy as np
    return float(np.abs(state["cart_position"]))
"""
        # safe_modeがTrueの場合、importは禁止される
        with pytest.raises(ValueError, match="安全でないキーワード"):
            wrapper = DynamicRewardWrapper(self.env, reward_code, self.adapter, safe_mode=True)
        
        # safe_modeがFalseの場合は許可される
        wrapper = DynamicRewardWrapper(self.env, reward_code, self.adapter, safe_mode=False)
        obs, info = wrapper.reset()
        obs, reward, terminated, truncated, info = wrapper.step(0)
        assert isinstance(reward, (int, float))
    
    def test_numpy_without_import(self):
        """npプレフィックスでnumpy関数を使用するテスト"""
        reward_code = """
def compute_reward(state: dict, action: int) -> float:
    # npはグローバルに提供されている
    return float(np.abs(state["cart_position"]))
"""
        wrapper = DynamicRewardWrapper(self.env, reward_code, self.adapter)
        
        obs, info = wrapper.reset()
        obs, reward, terminated, truncated, info = wrapper.step(0)
        
        assert isinstance(reward, (int, float))
    
    def test_dangerous_code_detection(self):
        """危険なコードの検出をテスト"""
        dangerous_codes = [
            "import os\ndef compute_reward(state, action): return 1.0",
            "def compute_reward(state, action): exec('print(1)'); return 1.0",
            "def compute_reward(state, action): eval('1+1'); return 1.0",
            "def compute_reward(state, action): open('file.txt'); return 1.0",
        ]
        
        for code in dangerous_codes:
            with pytest.raises(ValueError, match="安全でないキーワード"):
                DynamicRewardWrapper(self.env, code, self.adapter, safe_mode=True)
    
    def test_missing_compute_reward_function(self):
        """compute_reward関数が定義されていない場合のテスト"""
        reward_code = """
def wrong_function_name(state: dict, action: int) -> float:
    return 1.0
"""
        with pytest.raises(RuntimeError, match="報酬関数のコンパイルに失敗"):
            DynamicRewardWrapper(self.env, reward_code, self.adapter)
    
    def test_syntax_error_in_code(self):
        """構文エラーがある場合のテスト"""
        reward_code = """
def compute_reward(state: dict, action: int) -> float
    return 1.0  # コロンが抜けている
"""
        with pytest.raises(SyntaxError):
            DynamicRewardWrapper(self.env, reward_code, self.adapter)
    
    def test_reward_statistics(self):
        """報酬統計の収集をテスト"""
        reward_code = """
def compute_reward(state: dict, action: int) -> float:
    return 1.0
"""
        wrapper = DynamicRewardWrapper(self.env, reward_code, self.adapter)
        
        obs, info = wrapper.reset()
        
        # 複数ステップ実行
        for _ in range(10):
            obs, reward, terminated, truncated, info = wrapper.step(0)
            if terminated or truncated:
                break
        
        stats = wrapper.get_reward_statistics()
        
        assert "min" in stats
        assert "max" in stats
        assert "mean" in stats
        assert "count" in stats
        assert stats["count"] > 0
    
    def test_error_handling_in_reward_function(self):
        """報酬関数内でエラーが発生した場合のテスト"""
        reward_code = """
def compute_reward(state: dict, action: int) -> float:
    # 存在しない変数にアクセス
    return state["nonexistent_variable"]
"""
        wrapper = DynamicRewardWrapper(self.env, reward_code, self.adapter)
        
        obs, info = wrapper.reset()
        obs, reward, terminated, truncated, info = wrapper.step(0)
        
        # エラーが発生しても元の報酬が使われる
        assert isinstance(reward, (int, float))
        assert "reward_error" in info
