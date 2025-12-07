"""
MuJoCo環境用のSemantic Adapter実装

MuJoCo環境の観測値を意味のある変数に変換する。
環境ごとに異なる観測空間に対応するため、設定ファイルベースのアプローチを採用。
"""

from typing import Any, Dict, List, Optional
from pathlib import Path
import numpy as np
import yaml

from autorl.adapter.base import SemanticAdapter


class MuJoCoAdapter(SemanticAdapter):
    """
    MuJoCo環境用の汎用アダプター。
    
    MuJoCo環境は観測空間が環境ごとに大きく異なるため、
    YAMLベースの設定ファイルを使用して観測値のマッピングを定義する。
    
    サポート環境:
    - Hopper-v4: 一本足ロボットのホッピング
    - Walker2d-v4: 二足歩行ロボット
    - HalfCheetah-v4: チーター型ロボットの走行
    - Ant-v4: 四足ロボット
    - Humanoid-v4: 人型ロボット
    """
    
    # デフォルトの観測値マッピング（設定ファイルがない場合）
    DEFAULT_MAPPINGS = {
        "Hopper-v4": {
            "observation_mapping": [
                {"name": "torso_height", "index": 0, "description": "胴体の高さ（地面からの距離）"},
                {"name": "torso_angle", "index": 1, "description": "胴体の前後傾斜角度"},
                {"name": "thigh_joint_angle", "index": 2, "description": "太ももの関節角度"},
                {"name": "leg_joint_angle", "index": 3, "description": "脚の関節角度"},
                {"name": "foot_joint_angle", "index": 4, "description": "足の関節角度"},
                {"name": "torso_velocity_x", "index": 5, "description": "胴体のX軸方向速度"},
                {"name": "torso_velocity_y", "index": 6, "description": "胴体のY軸方向速度"},
                {"name": "torso_angular_velocity", "index": 7, "description": "胴体の角速度"},
                {"name": "thigh_angular_velocity", "index": 8, "description": "太ももの角速度"},
                {"name": "leg_angular_velocity", "index": 9, "description": "脚の角速度"},
                {"name": "foot_angular_velocity", "index": 10, "description": "足の角速度"},
            ]
        },
        "Walker2d-v4": {
            "observation_mapping": [
                {"name": "torso_height", "index": 0, "description": "胴体の高さ"},
                {"name": "torso_angle", "index": 1, "description": "胴体の角度"},
                {"name": "thigh_joint_angle", "index": 2, "description": "右太ももの関節角度"},
                {"name": "leg_joint_angle", "index": 3, "description": "右脚の関節角度"},
                {"name": "foot_joint_angle", "index": 4, "description": "右足の関節角度"},
                {"name": "left_thigh_joint_angle", "index": 5, "description": "左太ももの関節角度"},
                {"name": "left_leg_joint_angle", "index": 6, "description": "左脚の関節角度"},
                {"name": "left_foot_joint_angle", "index": 7, "description": "左足の関節角度"},
                {"name": "velocity_x", "index": 8, "description": "X軸方向の速度"},
                {"name": "velocity_y", "index": 9, "description": "Y軸方向の速度"},
                {"name": "angular_velocity", "index": 10, "description": "角速度"},
            ]
        },
        "HalfCheetah-v4": {
            "observation_mapping": [
                {"name": "torso_angle", "index": 0, "description": "胴体の角度"},
                {"name": "torso_angular_velocity", "index": 1, "description": "胴体の角速度"},
                {"name": "front_thigh_angle", "index": 2, "description": "前太ももの角度"},
                {"name": "front_shin_angle", "index": 3, "description": "前脛の角度"},
                {"name": "front_foot_angle", "index": 4, "description": "前足の角度"},
                {"name": "back_thigh_angle", "index": 5, "description": "後太ももの角度"},
                {"name": "back_shin_angle", "index": 6, "description": "後脛の角度"},
                {"name": "back_foot_angle", "index": 7, "description": "後足の角度"},
                {"name": "velocity_x", "index": 8, "description": "X軸方向の速度（前進速度）"},
            ]
        }
    }
    
    def __init__(
        self,
        env_name: str,
        config_path: Optional[str] = None,
        auto_derive: bool = True
    ):
        """
        Args:
            env_name: MuJoCo環境名（例: "Hopper-v4"）
            config_path: 環境設定ファイルのパス（オプション）
            auto_derive: 派生変数を自動計算するかどうか
        """
        self.env_name = env_name
        self.auto_derive = auto_derive
        
        # 設定の読み込み
        if config_path and Path(config_path).exists():
            self.config = self._load_config(config_path)
        elif env_name in self.DEFAULT_MAPPINGS:
            self.config = self.DEFAULT_MAPPINGS[env_name]
        else:
            # 大文字小文字を無視して検索
            env_name_lower = env_name.lower()
            matched_key = None
            for key in self.DEFAULT_MAPPINGS.keys():
                if key.lower() == env_name_lower:
                    matched_key = key
                    break
            
            if matched_key:
                self.config = self.DEFAULT_MAPPINGS[matched_key]
            else:
                raise ValueError(
                    f"環境 '{env_name}' の設定が見つかりません。"
                    f"config_pathを指定するか、デフォルト環境を使用してください: "
                    f"{list(self.DEFAULT_MAPPINGS.keys())}"
                )
        
        self.observation_mapping = self.config["observation_mapping"]
    
    def _load_config(self, config_path: str) -> Dict:
        """
        YAMLファイルから環境設定を読み込む。
        
        Args:
            config_path: 設定ファイルのパス
            
        Returns:
            設定辞書
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    
    def translate(self, raw_obs: np.ndarray, raw_info: Dict[str, Any]) -> Dict[str, float]:
        """
        MuJoCo観測値を意味のある辞書に変換。
        
        Args:
            raw_obs: MuJoCo環境からの生観測値
            raw_info: 追加情報
            
        Returns:
            意味のある変数名の辞書
        """
        semantic_state = {}
        
        # マッピングに従って変換
        for mapping in self.observation_mapping:
            name = mapping["name"]
            index = mapping["index"]
            
            if index < len(raw_obs):
                semantic_state[name] = float(raw_obs[index])
            else:
                # インデックスが範囲外の場合は警告
                print(f"警告: インデックス {index} は観測値の範囲外です（長さ: {len(raw_obs)}）")
        
        # 派生変数の計算
        if self.auto_derive:
            semantic_state.update(self._compute_derived_variables(semantic_state))
        
        return semantic_state
    
    def _compute_derived_variables(self, state: Dict[str, float]) -> Dict[str, float]:
        """
        派生変数を計算する。
        
        Args:
            state: 基本的な状態変数
            
        Returns:
            派生変数の辞書
        """
        derived = {}
        
        # X方向の速度を取得（環境によって名前が異なる）
        velocity_x = state.get("velocity_x") or state.get("torso_velocity_x")
        velocity_y = state.get("velocity_y") or state.get("torso_velocity_y")
        
        # 速度の大きさ
        if velocity_x is not None and velocity_y is not None:
            derived["velocity_magnitude"] = np.sqrt(
                velocity_x**2 + velocity_y**2
            )
        
        # 前進しているかどうか
        if velocity_x is not None:
            derived["is_moving_forward"] = 1.0 if velocity_x > 0.1 else 0.0
        
        # 直立しているかどうか（胴体の角度が小さい）
        if "torso_angle" in state:
            derived["is_upright"] = 1.0 if abs(state["torso_angle"]) < 0.2 else 0.0
        
        # 高さが適切かどうか
        if "torso_height" in state:
            # 環境ごとに適切な高さは異なる
            if "Hopper" in self.env_name:
                target_height = 1.25  # Hopperの標準的な高さ
            elif "Walker" in self.env_name:
                target_height = 1.3
            else:
                target_height = 1.0
            
            derived["height_deviation"] = abs(state["torso_height"] - target_height)
            derived["is_at_target_height"] = 1.0 if derived["height_deviation"] < 0.2 else 0.0
        
        return derived
    
    def get_semantics(self) -> List[str]:
        """
        利用可能な変数名のリストを返す。
        
        Returns:
            変数名のリスト
        """
        # 基本変数
        semantics = [mapping["name"] for mapping in self.observation_mapping]
        
        # 派生変数
        if self.auto_derive:
            # 速度関連の変数があるかチェック
            has_velocity_x = any("velocity_x" in name for name in semantics) or any("torso_velocity_x" in name for name in semantics)
            has_velocity_y = any("velocity_y" in name for name in semantics) or any("torso_velocity_y" in name for name in semantics)
            
            # 環境に応じて派生変数を追加
            if has_velocity_x and has_velocity_y:
                semantics.append("velocity_magnitude")
            if has_velocity_x:
                semantics.append("is_moving_forward")
            
            if "torso_angle" in semantics:
                semantics.append("is_upright")
            
            if "torso_height" in semantics:
                semantics.extend(["height_deviation", "is_at_target_height"])
        
        return semantics
    
    def get_semantics_description(self) -> Dict[str, str]:
        """
        各変数の説明を返す。
        
        Returns:
            変数名と説明の辞書
        """
        descriptions = {}
        
        # 基本変数の説明
        for mapping in self.observation_mapping:
            descriptions[mapping["name"]] = mapping["description"]
        
        # 派生変数の説明
        if self.auto_derive:
            descriptions.update({
                "velocity_magnitude": "速度の大きさ（X, Y成分の合成）",
                "is_moving_forward": "前進しているかどうか（1.0=前進中、0.0=停止または後退）",
                "is_upright": "直立しているかどうか（1.0=直立、0.0=傾いている）",
                "height_deviation": "目標高さからのずれ",
                "is_at_target_height": "目標高さ付近にいるかどうか",
            })
        
        return descriptions
    
    def save_config(self, output_path: str):
        """
        現在の設定をYAMLファイルとして保存する。
        
        Args:
            output_path: 保存先のパス
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, allow_unicode=True, default_flow_style=False)
        
        print(f"設定を保存しました: {output_path}")
