"""
Layer 4: Body Layer - Dynamic Reward Wrapper

LLMが生成した報酬関数コードを動的に環境に注入するGymラッパー。
"""

import gymnasium as gym
from typing import Any, Dict, Callable, Tuple
import numpy as np
from autorl.adapter.base import SemanticAdapter


class DynamicRewardWrapper(gym.Wrapper):
    """
    LLM生成の報酬関数を環境に動的に適用するラッパー。
    
    このラッパーは以下の処理を行う:
    1. 環境のstep()実行後、生の観測値をAdapterで意味のある変数に変換
    2. LLM生成の報酬関数を実行して新しい報酬を計算
    3. 元の報酬を新しい報酬で置き換える
    """
    
    def __init__(
        self,
        env: gym.Env,
        reward_code_str: str,
        adapter: SemanticAdapter,
        safe_mode: bool = True
    ):
        """
        Args:
            env: ラップする環境
            reward_code_str: LLMが生成した報酬関数のコード文字列
            adapter: 観測値を変換するアダプター
            safe_mode: Trueの場合、危険な操作を禁止する
        """
        super().__init__(env)
        self.adapter = adapter
        self.safe_mode = safe_mode
        
        # コードを実行可能な関数にコンパイル
        self.custom_reward_func = self._compile_code(reward_code_str)
        
        # デバッグ用の統計情報
        self.reward_stats = {
            "min": float('inf'),
            "max": float('-inf'),
            "sum": 0.0,
            "count": 0
        }
    
    def _compile_code(self, code_str: str) -> Callable:
        """
        文字列コードを実行可能な関数オブジェクトにコンパイルする。
        
        Args:
            code_str: 報酬関数のコード文字列
            
        Returns:
            コンパイルされた報酬関数
            
        Raises:
            ValueError: コードが安全でない場合
            SyntaxError: コードに構文エラーがある場合
        """
        # import文を自動的に削除（LLMが生成しがちなため）
        lines = code_str.split('\n')
        filtered_lines = []
        for line in lines:
            if line.strip().startswith('import ') or line.strip().startswith('from '):
                # print(f"警告: import文を削除しました: {line.strip()}")
                continue
            filtered_lines.append(line)
        code_str = '\n'.join(filtered_lines)

        # 安全性チェック
        if self.safe_mode:
            dangerous_keywords = ['import', 'exec', 'eval', 'open', '__']
            for keyword in dangerous_keywords:
                if keyword in code_str:
                    # コメント内にある場合は無視する簡易チェックが必要だが、
                    # ここでは厳密にチェックしてエラーにする
                    # ただし、変数名などに含まれる場合も弾いてしまうリスクはある
                    raise ValueError(
                        f"安全でないキーワード '{keyword}' が検出されました。"
                        f"報酬関数内では使用できません。"
                    )
        
        # グローバル名前空間を制限
        safe_globals = {
            '__builtins__': {
                'abs': abs,
                'min': min,
                'max': max,
                'sum': sum,
                'len': len,
                'range': range,
                'float': float,
                'int': int,
                'bool': bool,
                'dict': dict,  # 型アノテーション用
                'list': list,  # 型アノテーション用
                'str': str,    # 型アノテーション用
                'tuple': tuple,  # 型アノテーション用
            },
            'np': np,  # numpy関数は許可
        }
        
        # ローカル名前空間
        local_namespace = {}
        
        try:
            # コードを実行して関数を定義
            exec(code_str, safe_globals, local_namespace)
            
            # compute_reward関数を取得
            if 'compute_reward' not in local_namespace:
                raise ValueError(
                    "報酬関数コードには 'compute_reward' 関数が定義されている必要があります。"
                )
            
            return local_namespace['compute_reward']
            
        except SyntaxError as e:
            raise SyntaxError(f"報酬関数コードに構文エラーがあります: {e}")
        except Exception as e:
            raise RuntimeError(f"報酬関数のコンパイルに失敗しました: {e}")
    
    def step(self, action: Any) -> Tuple[Any, float, bool, bool, Dict]:
        """
        環境のステップを実行し、カスタム報酬を適用する。
        
        Args:
            action: 実行するアクション
            
        Returns:
            observation, reward, terminated, truncated, info
        """
        # 元の環境でステップを実行
        obs, original_reward, terminated, truncated, info = self.env.step(action)
        
        try:
            # 1. 生データを意味のあるデータに変換
            semantic_state = self.adapter.translate(obs, info)
            
            # 2. LLM生成関数で報酬を計算
            new_reward = self.custom_reward_func(semantic_state, action)
            
            # 3. 報酬が数値であることを確認
            if not isinstance(new_reward, (int, float)):
                raise ValueError(
                    f"報酬関数は数値を返す必要があります。実際の型: {type(new_reward)}"
                )
            
            # 統計情報を更新
            self.reward_stats["min"] = min(self.reward_stats["min"], new_reward)
            self.reward_stats["max"] = max(self.reward_stats["max"], new_reward)
            self.reward_stats["sum"] += new_reward
            self.reward_stats["count"] += 1
            
            # デバッグ情報を追加
            info["original_reward"] = original_reward
            info["custom_reward"] = new_reward
            info["semantic_state"] = semantic_state
            
        except Exception as e:
            # エラーが発生した場合は元の報酬を使用
            print(f"警告: カスタム報酬の計算に失敗しました: {e}")
            print(f"元の報酬 {original_reward} を使用します。")
            new_reward = original_reward
            info["reward_error"] = str(e)
        
        return obs, new_reward, terminated, truncated, info
    
    def reset(self, **kwargs) -> Tuple[Any, Dict]:
        """環境をリセットする。"""
        return self.env.reset(**kwargs)
    
    def get_reward_statistics(self) -> Dict[str, float]:
        """
        報酬の統計情報を取得する。
        
        Returns:
            統計情報の辞書（min, max, mean）
        """
        if self.reward_stats["count"] == 0:
            return {"min": 0.0, "max": 0.0, "mean": 0.0}
        
        return {
            "min": self.reward_stats["min"],
            "max": self.reward_stats["max"],
            "mean": self.reward_stats["sum"] / self.reward_stats["count"],
            "count": self.reward_stats["count"]
        }
