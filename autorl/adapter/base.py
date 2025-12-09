"""
Layer 3: Abstraction Layer - Semantic Adapter Base Class

シミュレーターごとの「生の観測データ」と、LLMが理解可能な「意味のある変数」の翻訳を行う。
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List


class SemanticAdapter(ABC):
    """
    シミュレーター環境の生データを意味のある辞書形式に変換する抽象基底クラス。
    
    ユーザーは自分のシミュレーター環境に合わせて、このクラスを継承して実装する。
    """
    
    @abstractmethod
    def translate(self, raw_obs: Any, raw_info: Dict[str, Any]) -> Dict[str, float]:
        """
        生の観測値を、LLMが理解できる辞書形式に変換する。
        
        Args:
            raw_obs: シミュレーターから得られる生の観測値（通常はnumpy配列）
            raw_info: シミュレーターから得られる追加情報
            
        Returns:
            意味のある変数名をキーとした辞書
            例: {"velocity_x": 0.5, "height": 1.2, "angle": 0.1}
        """
        pass
    
    @abstractmethod
    def get_semantics(self) -> List[str]:
        """
        利用可能な変数名のリストを返す。
        
        このリストはLLMのプロンプトに使用され、LLMはこれらの変数名を使って
        報酬関数コードを生成する。
        
        Returns:
            変数名のリスト
            例: ["velocity_x", "height", "angle", "angular_velocity"]
        """
        pass
    
    @abstractmethod
    def get_semantics_description(self) -> Dict[str, str]:
        """
        各変数の説明を返す。
        
        LLMがより適切な報酬関数を生成できるよう、各変数の意味を説明する。
        
        Returns:
            変数名をキー、説明を値とした辞書
            例: {
                "velocity_x": "X軸方向の速度 (m/s)",
                "height": "地面からの高さ (m)",
                "angle": "傾斜角度 (rad)"
            }
        """
        pass

    def get_env_info(self) -> Dict[str, Any]:
        """
        環境情報を返す。
        プランニングや分析に使用される。
        """
        return {
            "available_variables": self.get_semantics(),
            "variable_descriptions": self.get_semantics_description()
        }
