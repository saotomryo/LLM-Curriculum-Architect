"""
CartPoleAdapterのユニットテスト
"""

import pytest
import numpy as np
from autorl.adapter.cartpole_adapter import CartPoleAdapter


class TestCartPoleAdapter:
    """CartPoleAdapterのテストクラス"""
    
    def setup_method(self):
        """各テストメソッドの前に実行される"""
        self.adapter = CartPoleAdapter()
    
    def test_translate_valid_observation(self):
        """正常な観測値の変換をテスト"""
        # 典型的なCartPoleの観測値
        raw_obs = np.array([0.5, 0.1, 0.05, -0.2])
        raw_info = {}
        
        semantic_state = self.adapter.translate(raw_obs, raw_info)
        
        # 基本的な変数が存在することを確認
        assert "cart_position" in semantic_state
        assert "cart_velocity" in semantic_state
        assert "pole_angle" in semantic_state
        assert "pole_angular_velocity" in semantic_state
        
        # 値が正しく変換されていることを確認
        assert semantic_state["cart_position"] == 0.5
        assert semantic_state["cart_velocity"] == 0.1
        assert semantic_state["pole_angle"] == 0.05
        assert semantic_state["pole_angular_velocity"] == -0.2
    
    def test_translate_derived_variables(self):
        """派生変数の計算をテスト"""
        raw_obs = np.array([0.5, -0.3, 0.15, 0.2])
        raw_info = {}
        
        semantic_state = self.adapter.translate(raw_obs, raw_info)
        
        # 派生変数が存在することを確認
        assert "pole_angle_abs" in semantic_state
        assert "cart_velocity_abs" in semantic_state
        assert "is_upright" in semantic_state
        
        # 派生変数の値が正しいことを確認
        assert semantic_state["pole_angle_abs"] == 0.15
        assert semantic_state["cart_velocity_abs"] == 0.3
        assert semantic_state["is_upright"] == 0.0  # 0.15 > 0.1なので倒れている
    
    def test_translate_upright_detection(self):
        """ポールが垂直かどうかの判定をテスト"""
        # ほぼ垂直な状態
        raw_obs = np.array([0.0, 0.0, 0.05, 0.0])
        semantic_state = self.adapter.translate(raw_obs, {})
        assert semantic_state["is_upright"] == 1.0
        
        # 傾いている状態
        raw_obs = np.array([0.0, 0.0, 0.15, 0.0])
        semantic_state = self.adapter.translate(raw_obs, {})
        assert semantic_state["is_upright"] == 0.0
    
    def test_translate_invalid_observation(self):
        """不正な観測値でエラーが発生することをテスト"""
        # 要素数が不正
        raw_obs = np.array([0.5, 0.1])
        
        with pytest.raises(ValueError, match="should have 4 elements"):
            self.adapter.translate(raw_obs, {})
    
    def test_get_semantics(self):
        """利用可能な変数名のリストを取得するテスト"""
        semantics = self.adapter.get_semantics()
        
        # 必要な変数が含まれていることを確認
        assert "cart_position" in semantics
        assert "cart_velocity" in semantics
        assert "pole_angle" in semantics
        assert "pole_angular_velocity" in semantics
        assert "pole_angle_abs" in semantics
        assert "cart_velocity_abs" in semantics
        assert "is_upright" in semantics
        
        # リストであることを確認
        assert isinstance(semantics, list)
    
    def test_get_semantics_description(self):
        """変数の説明を取得するテスト"""
        descriptions = self.adapter.get_semantics_description()
        
        # 辞書であることを確認
        assert isinstance(descriptions, dict)
        
        # すべての変数に説明があることを確認
        semantics = self.adapter.get_semantics()
        for var in semantics:
            assert var in descriptions
            assert isinstance(descriptions[var], str)
            assert len(descriptions[var]) > 0
    
    def test_translate_returns_float_values(self):
        """すべての値がfloat型であることをテスト"""
        raw_obs = np.array([0.5, 0.1, 0.05, -0.2])
        semantic_state = self.adapter.translate(raw_obs, {})
        
        for key, value in semantic_state.items():
            assert isinstance(value, float), f"{key} should be float, got {type(value)}"
