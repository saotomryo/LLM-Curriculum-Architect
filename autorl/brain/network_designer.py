"""
Network Architect Designer - LLMによるニューラルネットワーク構成の自動設計

タスクの複雑さ、観測空間、行動空間に基づいて、
最適な強化学習アルゴリズムとネットワークアーキテクチャを設計する。
"""

import json
import re
from typing import Dict, Any, List, Optional, Union
from autorl.brain.llm_client import LLMClient


class NetworkArchitectDesigner:
    """
    LLMを使用してニューラルネットワークの構成を設計するクラス。
    """
    
    def __init__(self, llm_client: LLMClient):
        """
        Args:
            llm_client: LLMクライアントインスタンス
        """
        self.llm_client = llm_client
    
    def design_network(
        self,
        task_description: str,
        observation_space_info: str,
        action_space_info: str,
        additional_context: str = ""
    ) -> Dict[str, Any]:
        """
        タスクに最適なネットワーク構成を設計する。
        
        Args:
            task_description: タスクの説明
            observation_space_info: 観測空間の情報（文字列）
            action_space_info: 行動空間の情報（文字列）
            additional_context: 追加のコンテキスト情報
            
        Returns:
            ネットワーク構成の辞書
            {
                "algorithm": "PPO",
                "policy_type": "MlpPolicy",
                "net_arch": [64, 64],
                "activation_fn": "tanh",
                "learning_rate": 3e-4,
                "reasoning": "..."
            }
        """
        prompt = self._create_design_prompt(
            task_description,
            observation_space_info,
            action_space_info,
            additional_context
        )
        
        response = self.llm_client.generate(prompt)
        config = self._parse_response(response)
        
        # デフォルト値の補完と検証
        config = self._validate_and_fill_defaults(config)
        
        return config
    
    def _create_design_prompt(
        self,
        task_description: str,
        observation_space_info: str,
        action_space_info: str,
        additional_context: str
    ) -> str:
        """プロンプトを作成する"""
        return f"""
あなたは強化学習のニューラルネットワーク設計の専門家です。
以下のタスクに最適な強化学習アルゴリズムとネットワーク構成を設計してください。

# タスク情報
タスク: {task_description}
観測空間: {observation_space_info}
行動空間: {action_space_info}
{additional_context}

# 設計要件
1. タスクの複雑さを分析してください（単純、普通、複雑）。
2. 最適なアルゴリズムを選択してください（現在は 'PPO' のみを推奨しますが、理由があれば他も検討可）。
3. ネットワークアーキテクチャ（隠れ層の数とユニット数）を設計してください。
   - 単純なタスク: 小さなネットワーク（例: [64, 64]）
   - 複雑なタスク: 大きなネットワーク（例: [256, 256] または [128, 128, 128]）
4. 活性化関数を選択してください（tanh, relu）。
5. 学習率を提案してください。
6. このタスクに必要な学習ステップ数（total_timesteps）を提案してください（例: 50000, 100000, 200000）。複雑なタスクほど多く設定してください。

# 出力形式（JSONのみ）
必ず以下のJSON形式のみを出力してください。Markdownのコードブロックは不要です。

{{
  "task_complexity": "simple|medium|complex",
  "algorithm": "PPO",
  "policy_type": "MlpPolicy",
  "net_arch": [64, 64],
  "activation_fn": "tanh",
  "learning_rate": 0.0003,
  "total_timesteps": 50000,
  "reasoning": "設計の根拠を簡潔に説明"
}}
"""

    def _parse_response(self, response: str) -> Dict[str, Any]:
        """LLMのレスポンスからJSONを抽出してパースする"""
        try:
            # Markdownコードブロックの削除
            cleaned_response = re.sub(r"```json\s*", "", response)
            cleaned_response = re.sub(r"```\s*", "", cleaned_response)
            cleaned_response = cleaned_response.strip()
            
            # JSONパース
            config = json.loads(cleaned_response)
            return config
        except json.JSONDecodeError as e:
            print(f"JSON Parse Error: {e}")
            print(f"Response: {response}")
            # エラー時はデフォルト構成を返す
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """デフォルトのネットワーク構成を返す"""
        return {
            "task_complexity": "medium",
            "algorithm": "PPO",
            "policy_type": "MlpPolicy",
            "net_arch": [64, 64],
            "activation_fn": "tanh",
            "learning_rate": 3e-4,
            "total_timesteps": 20000,
            "reasoning": "デフォルト構成（パースエラーまたは生成失敗のため）"
        }
    
    def _validate_and_fill_defaults(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """構成の検証とデフォルト値の補完"""
        defaults = self._get_default_config()
        
        # 必須キーの確認と補完
        for key, value in defaults.items():
            if key not in config:
                config[key] = value
        
        # アルゴリズムの検証（現在はPPOのみサポート）
        if config["algorithm"] not in ["PPO"]:
            config["algorithm"] = "PPO"
        
        # 活性化関数の検証
        if config["activation_fn"] not in ["tanh", "relu"]:
            config["activation_fn"] = "tanh"
            
        # net_archの検証（リストであることを確認）
        if not isinstance(config["net_arch"], list):
            config["net_arch"] = [64, 64]
            
        return config
