"""
CartPole環境用のSemantic Adapter実装

OpenAI Gym/GymnasiumのCartPole環境の観測値を意味のある変数に変換する。
"""

from typing import Any, Dict, List
import numpy as np
from autorl.adapter.base import SemanticAdapter


class CartPoleAdapter(SemanticAdapter):
    """
    CartPole-v1環境用のアダプター。
    
    観測値の構成:
    - obs[0]: カートの位置 (x)
    - obs[1]: カートの速度 (x_dot)
    - obs[2]: ポールの角度 (theta)
    - obs[3]: ポールの角速度 (theta_dot)
    """
    
    def translate(self, raw_obs: np.ndarray, raw_info: Dict[str, Any]) -> Dict[str, float]:
        """
        CartPoleの生観測値を意味のある辞書に変換。
        
        Args:
            raw_obs: 4次元のnumpy配列 [x, x_dot, theta, theta_dot]
            raw_info: 追加情報（CartPoleでは通常空）
            
        Returns:
            意味のある変数名の辞書
        """
        if len(raw_obs) != 4:
            raise ValueError(f"CartPole observation should have 4 elements, got {len(raw_obs)}")
        
        semantic_state = {
            "cart_position": float(raw_obs[0]),
            "cart_velocity": float(raw_obs[1]),
            "pole_angle": float(raw_obs[2]),
            "pole_angular_velocity": float(raw_obs[3]),
        }
        
        # 追加の派生変数を計算
        semantic_state["pole_angle_abs"] = abs(float(raw_obs[2]))
        semantic_state["cart_velocity_abs"] = abs(float(raw_obs[1]))
        semantic_state["is_upright"] = 1.0 if abs(float(raw_obs[2])) < 0.1 else 0.0
        
        return semantic_state
    
    def get_semantics(self) -> List[str]:
        """
        利用可能な変数名のリストを返す。
        
        Returns:
            変数名のリスト
        """
        return [
            "cart_position",
            "cart_velocity",
            "pole_angle",
            "pole_angular_velocity",
            "pole_angle_abs",
            "cart_velocity_abs",
            "is_upright",
        ]
    
    def get_semantics_description(self) -> Dict[str, str]:
        """
        各変数の説明を返す。
        
        Returns:
            変数名と説明の辞書
        """
        return {
            "cart_position": "カートの水平位置。中心が0で、左右に移動可能な範囲は約±2.4",
            "cart_velocity": "カートの水平速度。正の値は右方向への移動を示す",
            "pole_angle": "ポールの傾斜角度（ラジアン）。0が完全に垂直、正の値は右への傾き",
            "pole_angular_velocity": "ポールの角速度（ラジアン/秒）。正の値は時計回りの回転",
            "pole_angle_abs": "ポールの傾斜角度の絶対値。垂直からのずれの大きさ",
            "cart_velocity_abs": "カートの速度の絶対値。移動の激しさを示す",
            "is_upright": "ポールがほぼ垂直（±0.1rad以内）なら1.0、そうでなければ0.0",
        }
