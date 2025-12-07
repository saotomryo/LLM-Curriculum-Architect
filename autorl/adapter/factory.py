"""
Adapter Factory - 環境名から適切なAdapterを自動選択

環境名を解析して、最適なSemanticAdapterインスタンスを生成する。
"""

from typing import Dict, Any, Optional, Type
from autorl.adapter.base import SemanticAdapter
from autorl.adapter.cartpole_adapter import CartPoleAdapter
from autorl.adapter.mujoco_adapter import MuJoCoAdapter


class AdapterFactory:
    """
    環境名から適切なSemanticAdapterを自動選択するファクトリークラス。
    
    サポート環境:
    - Gymnasium Classic Control: CartPole, Pendulum, Acrobot, MountainCar
    - MuJoCo: Hopper, Walker2d, HalfCheetah, Ant, Humanoid
    - Unity ML-Agents: (Phase 2で追加予定)
    """
    
    # 環境名のパターンとAdapterクラスのマッピング
    ADAPTER_MAPPING = {
        # Gymnasium Classic Control
        "CartPole": CartPoleAdapter,
        "Pendulum": None,  # TODO: Phase 2で実装
        "Acrobot": None,   # TODO: Phase 2で実装
        "MountainCar": None,  # TODO: Phase 2で実装
        
        # MuJoCo
        "Hopper": MuJoCoAdapter,
        "Walker2d": MuJoCoAdapter,
        "HalfCheetah": MuJoCoAdapter,
        "Ant": MuJoCoAdapter,
        "Humanoid": MuJoCoAdapter,
        
        # Unity ML-Agents (Phase 2で追加予定)
        "3DBall": None,
        "Hallway": None,
        "PushBlock": None,
    }
    
    @classmethod
    def create(
        cls,
        env_name: str,
        config_path: Optional[str] = None,
        **kwargs
    ) -> SemanticAdapter:
        """
        環境名から適切なAdapterを作成する。
        
        Args:
            env_name: 環境名（例: "CartPole-v1", "Hopper-v4", "3DBall"）
            config_path: 設定ファイルのパス（オプション）
            **kwargs: Adapter固有のパラメータ
            
        Returns:
            適切なSemanticAdapterインスタンス
            
        Raises:
            ValueError: サポートされていない環境の場合
            
        Examples:
            >>> adapter = AdapterFactory.create("CartPole-v1")
            >>> adapter = AdapterFactory.create("Hopper-v4")
            >>> adapter = AdapterFactory.create("Hopper-v4", config_path="configs/hopper.yaml")
        """
        # 環境名から基本名を抽出（バージョン番号を除去）
        base_env_name = cls._extract_base_name(env_name)
        
        # 対応するAdapterクラスを検索
        adapter_class = cls._find_adapter_class(base_env_name)
        
        if adapter_class is None:
            raise ValueError(
                f"環境 '{env_name}' はサポートされていません。\n"
                f"サポート環境: {cls.get_supported_environments()}"
            )
        
        # Adapterのインスタンスを作成
        return cls._instantiate_adapter(
            adapter_class,
            env_name,
            config_path,
            **kwargs
        )
    
    @classmethod
    def _extract_base_name(cls, env_name: str) -> str:
        """
        環境名から基本名を抽出する。
        
        Args:
            env_name: 完全な環境名
            
        Returns:
            基本環境名
            
        Examples:
            >>> AdapterFactory._extract_base_name("CartPole-v1")
            'CartPole'
            >>> AdapterFactory._extract_base_name("Hopper-v4")
            'Hopper'
        """
        # バージョン番号を除去（-v1, -v4など）
        if "-v" in env_name:
            base_name = env_name.split("-v")[0]
        else:
            base_name = env_name
        
        return base_name
    
    @classmethod
    def _find_adapter_class(cls, base_env_name: str) -> Optional[Type[SemanticAdapter]]:
        """
        基本環境名から対応するAdapterクラスを検索する。
        
        Args:
            base_env_name: 基本環境名
            
        Returns:
            Adapterクラス、または見つからない場合はNone
        """
        # 完全一致を試す
        if base_env_name in cls.ADAPTER_MAPPING:
            return cls.ADAPTER_MAPPING[base_env_name]
        
        # 部分一致を試す（大文字小文字を無視）
        base_name_lower = base_env_name.lower()
        for pattern, adapter_class in cls.ADAPTER_MAPPING.items():
            if pattern.lower() in base_name_lower or base_name_lower in pattern.lower():
                return adapter_class
        
        return None
    
    @classmethod
    def _instantiate_adapter(
        cls,
        adapter_class: Type[SemanticAdapter],
        env_name: str,
        config_path: Optional[str],
        **kwargs
    ) -> SemanticAdapter:
        """
        Adapterクラスからインスタンスを生成する。
        
        Args:
            adapter_class: Adapterクラス
            env_name: 環境名
            config_path: 設定ファイルのパス
            **kwargs: 追加パラメータ
            
        Returns:
            Adapterインスタンス
        """
        # CartPoleAdapterの場合
        if adapter_class == CartPoleAdapter:
            return CartPoleAdapter()
        
        # MuJoCoAdapterの場合
        elif adapter_class == MuJoCoAdapter:
            return MuJoCoAdapter(
                env_name=env_name,
                config_path=config_path,
                **kwargs
            )
        
        # その他のAdapter（将来の拡張用）
        else:
            # デフォルトのインスタンス化を試みる
            try:
                return adapter_class(**kwargs)
            except TypeError:
                # 引数が合わない場合は環境名を渡してみる
                return adapter_class(env_name, **kwargs)
    
    @classmethod
    def get_supported_environments(cls) -> Dict[str, str]:
        """
        サポートされている環境のリストを取得する。
        
        Returns:
            環境名とステータスの辞書
        """
        supported = {}
        
        for env_name, adapter_class in cls.ADAPTER_MAPPING.items():
            if adapter_class is not None:
                supported[env_name] = "サポート済み"
            else:
                supported[env_name] = "未実装"
        
        return supported
    
    @classmethod
    def is_supported(cls, env_name: str) -> bool:
        """
        指定された環境がサポートされているか確認する。
        
        Args:
            env_name: 環境名
            
        Returns:
            サポートされている場合True
        """
        base_name = cls._extract_base_name(env_name)
        adapter_class = cls._find_adapter_class(base_name)
        return adapter_class is not None
    
    @classmethod
    def register_adapter(
        cls,
        env_pattern: str,
        adapter_class: Type[SemanticAdapter]
    ):
        """
        新しいAdapterを登録する（拡張用）。
        
        Args:
            env_pattern: 環境名のパターン
            adapter_class: Adapterクラス
            
        Examples:
            >>> class MyCustomAdapter(SemanticAdapter):
            ...     pass
            >>> AdapterFactory.register_adapter("MyEnv", MyCustomAdapter)
        """
        cls.ADAPTER_MAPPING[env_pattern] = adapter_class
        print(f"Adapter登録完了: {env_pattern} -> {adapter_class.__name__}")


# 便利な関数
def create_adapter(env_name: str, **kwargs) -> SemanticAdapter:
    """
    AdapterFactory.create()のショートカット。
    
    Args:
        env_name: 環境名
        **kwargs: Adapter固有のパラメータ
        
    Returns:
        SemanticAdapterインスタンス
    """
    return AdapterFactory.create(env_name, **kwargs)
