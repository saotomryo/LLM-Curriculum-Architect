"""
MuJoCoAdapterのユニットテスト
"""

import pytest
import numpy as np
from autorl.adapter.mujoco_adapter import MuJoCoAdapter


class TestMuJoCoAdapter:
    """MuJoCoAdapterのテストクラス"""
    
    def test_hopper_adapter_initialization(self):
        """Hopper環境用アダプターの初期化をテスト"""
        adapter = MuJoCoAdapter("Hopper-v4")
        
        assert adapter.env_name == "Hopper-v4"
        assert len(adapter.observation_mapping) > 0
        assert adapter.auto_derive is True
    
    def test_hopper_translate(self):
        """Hopper環境の観測値変換をテスト"""
        adapter = MuJoCoAdapter("Hopper-v4")
        
        # Hopper-v4の典型的な観測値（11次元）
        raw_obs = np.array([
            1.25,  # torso_height
            0.0,   # torso_angle
            0.0,   # thigh_joint_angle
            0.0,   # leg_joint_angle
            0.0,   # foot_joint_angle
            0.5,   # torso_velocity_x
            0.0,   # torso_velocity_y
            0.0,   # torso_angular_velocity
            0.0,   # thigh_angular_velocity
            0.0,   # leg_angular_velocity
            0.0,   # foot_angular_velocity
        ])
        
        semantic_state = adapter.translate(raw_obs, {})
        
        # 基本変数が存在することを確認
        assert "torso_height" in semantic_state
        assert "torso_velocity_x" in semantic_state
        assert semantic_state["torso_height"] == 1.25
        assert semantic_state["torso_velocity_x"] == 0.5
    
    def test_derived_variables(self):
        """派生変数の計算をテスト"""
        adapter = MuJoCoAdapter("Hopper-v4", auto_derive=True)
        
        raw_obs = np.array([
            1.25,  # torso_height (目標高さ付近)
            0.05,  # torso_angle (ほぼ直立)
            0.0, 0.0, 0.0,
            0.5,   # velocity_x (前進中)
            0.0,   # velocity_y
            0.0, 0.0, 0.0, 0.0,
        ])
        
        semantic_state = adapter.translate(raw_obs, {})
        
        # 派生変数が存在することを確認
        assert "is_moving_forward" in semantic_state
        assert "is_upright" in semantic_state
        assert "is_at_target_height" in semantic_state
        
        # 値が正しいことを確認
        assert semantic_state["is_moving_forward"] == 1.0  # 前進中
        assert semantic_state["is_upright"] == 1.0  # 直立
        assert semantic_state["is_at_target_height"] == 1.0  # 目標高さ
    
    def test_walker2d_adapter(self):
        """Walker2d環境用アダプターをテスト"""
        adapter = MuJoCoAdapter("Walker2d-v4")
        
        # Walker2d-v4の観測値（17次元）
        raw_obs = np.zeros(17)
        raw_obs[0] = 1.3  # torso_height
        raw_obs[8] = 0.5  # velocity_x
        
        semantic_state = adapter.translate(raw_obs, {})
        
        assert "torso_height" in semantic_state
        assert "velocity_x" in semantic_state
        assert semantic_state["torso_height"] == 1.3
    
    def test_halfcheetah_adapter(self):
        """HalfCheetah環境用アダプターをテスト"""
        adapter = MuJoCoAdapter("HalfCheetah-v4")
        
        # HalfCheetah-v4の観測値（17次元）
        raw_obs = np.zeros(17)
        raw_obs[0] = 0.0  # torso_angle
        raw_obs[8] = 1.0  # velocity_x
        
        semantic_state = adapter.translate(raw_obs, {})
        
        assert "torso_angle" in semantic_state
        assert "velocity_x" in semantic_state
        assert semantic_state["velocity_x"] == 1.0
    
    def test_get_semantics(self):
        """利用可能な変数名のリストを取得するテスト"""
        adapter = MuJoCoAdapter("Hopper-v4")
        
        semantics = adapter.get_semantics()
        
        # 基本変数が含まれていることを確認
        assert "torso_height" in semantics
        assert "torso_velocity_x" in semantics
        
        # 派生変数が含まれていることを確認
        assert "is_moving_forward" in semantics
        assert "is_upright" in semantics
        
        # リストであることを確認
        assert isinstance(semantics, list)
    
    def test_get_semantics_description(self):
        """変数の説明を取得するテスト"""
        adapter = MuJoCoAdapter("Hopper-v4")
        
        descriptions = adapter.get_semantics_description()
        
        # 辞書であることを確認
        assert isinstance(descriptions, dict)
        
        # すべての変数に説明があることを確認
        semantics = adapter.get_semantics()
        for var in semantics:
            assert var in descriptions
            assert isinstance(descriptions[var], str)
            assert len(descriptions[var]) > 0
    
    def test_auto_derive_disabled(self):
        """派生変数の自動計算を無効化するテスト"""
        adapter = MuJoCoAdapter("Hopper-v4", auto_derive=False)
        
        raw_obs = np.array([1.25, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
        semantic_state = adapter.translate(raw_obs, {})
        
        # 派生変数が存在しないことを確認
        assert "is_moving_forward" not in semantic_state
        assert "is_upright" not in semantic_state
    
    def test_unknown_environment(self):
        """未知の環境でエラーが発生することをテスト"""
        with pytest.raises(ValueError, match="環境.*の設定が見つかりません"):
            MuJoCoAdapter("UnknownEnv-v1")
    
    def test_translate_returns_float_values(self):
        """すべての値がfloat型であることをテスト"""
        adapter = MuJoCoAdapter("Hopper-v4")
        
        raw_obs = np.array([1.25, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
        semantic_state = adapter.translate(raw_obs, {})
        
        for key, value in semantic_state.items():
            assert isinstance(value, float), f"{key} should be float, got {type(value)}"
    
    def test_velocity_magnitude_calculation(self):
        """速度の大きさの計算をテスト"""
        adapter = MuJoCoAdapter("Hopper-v4", auto_derive=True)
        
        raw_obs = np.array([1.25, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0])
        semantic_state = adapter.translate(raw_obs, {})
        
        # 3-4-5の直角三角形
        assert "velocity_magnitude" in semantic_state
        assert abs(semantic_state["velocity_magnitude"] - 5.0) < 0.01
