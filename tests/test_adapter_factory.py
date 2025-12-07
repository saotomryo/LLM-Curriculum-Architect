"""
AdapterFactoryのユニットテスト
"""

import pytest
from autorl.adapter.factory import AdapterFactory, create_adapter
from autorl.adapter.base import SemanticAdapter
from autorl.adapter.cartpole_adapter import CartPoleAdapter
from autorl.adapter.mujoco_adapter import MuJoCoAdapter


class TestAdapterFactory:
    """AdapterFactoryのテストクラス"""
    
    def test_create_cartpole_adapter(self):
        """CartPole環境用Adapterの作成をテスト"""
        adapter = AdapterFactory.create("CartPole-v1")
        
        assert isinstance(adapter, CartPoleAdapter)
        assert isinstance(adapter, SemanticAdapter)
    
    def test_create_hopper_adapter(self):
        """Hopper環境用Adapterの作成をテスト"""
        adapter = AdapterFactory.create("Hopper-v4")
        
        assert isinstance(adapter, MuJoCoAdapter)
        assert adapter.env_name == "Hopper-v4"
    
    def test_create_walker2d_adapter(self):
        """Walker2d環境用Adapterの作成をテスト"""
        adapter = AdapterFactory.create("Walker2d-v4")
        
        assert isinstance(adapter, MuJoCoAdapter)
        assert adapter.env_name == "Walker2d-v4"
    
    def test_create_halfcheetah_adapter(self):
        """HalfCheetah環境用Adapterの作成をテスト"""
        adapter = AdapterFactory.create("HalfCheetah-v4")
        
        assert isinstance(adapter, MuJoCoAdapter)
        assert adapter.env_name == "HalfCheetah-v4"
    
    def test_extract_base_name(self):
        """環境名から基本名を抽出するテスト"""
        assert AdapterFactory._extract_base_name("CartPole-v1") == "CartPole"
        assert AdapterFactory._extract_base_name("Hopper-v4") == "Hopper"
        assert AdapterFactory._extract_base_name("Walker2d-v4") == "Walker2d"
        assert AdapterFactory._extract_base_name("3DBall") == "3DBall"
    
    def test_find_adapter_class(self):
        """Adapterクラスの検索をテスト"""
        # 完全一致
        assert AdapterFactory._find_adapter_class("CartPole") == CartPoleAdapter
        assert AdapterFactory._find_adapter_class("Hopper") == MuJoCoAdapter
        
        # 部分一致（大文字小文字を無視）
        assert AdapterFactory._find_adapter_class("cartpole") == CartPoleAdapter
        assert AdapterFactory._find_adapter_class("hopper") == MuJoCoAdapter
    
    def test_unsupported_environment(self):
        """サポートされていない環境でエラーが発生することをテスト"""
        with pytest.raises(ValueError, match="サポートされていません"):
            AdapterFactory.create("UnknownEnv-v1")
    
    def test_get_supported_environments(self):
        """サポート環境のリストを取得するテスト"""
        supported = AdapterFactory.get_supported_environments()
        
        assert isinstance(supported, dict)
        assert "CartPole" in supported
        assert "Hopper" in supported
        assert supported["CartPole"] == "サポート済み"
        assert supported["Hopper"] == "サポート済み"
    
    def test_is_supported(self):
        """環境のサポート状況を確認するテスト"""
        # サポート済み環境
        assert AdapterFactory.is_supported("CartPole-v1") is True
        assert AdapterFactory.is_supported("Hopper-v4") is True
        assert AdapterFactory.is_supported("Walker2d-v4") is True
        
        # 未サポート環境
        assert AdapterFactory.is_supported("UnknownEnv-v1") is False
        assert AdapterFactory.is_supported("Pendulum-v1") is False  # TODO
    
    def test_create_with_kwargs(self):
        """追加パラメータ付きでAdapterを作成するテスト"""
        adapter = AdapterFactory.create("Hopper-v4", auto_derive=False)
        
        assert isinstance(adapter, MuJoCoAdapter)
        assert adapter.auto_derive is False
    
    def test_create_adapter_shortcut(self):
        """create_adapter()ショートカット関数のテスト"""
        adapter = create_adapter("CartPole-v1")
        
        assert isinstance(adapter, CartPoleAdapter)
    
    def test_register_custom_adapter(self):
        """カスタムAdapterの登録をテスト"""
        # カスタムAdapterクラスを定義
        class CustomAdapter(SemanticAdapter):
            def __init__(self, env_name, **kwargs):
                self.env_name = env_name
            
            def translate(self, raw_obs, raw_info):
                return {}
            
            def get_semantics(self):
                return []
            
            def get_semantics_description(self):
                return {}
        
        # 登録
        AdapterFactory.register_adapter("CustomEnv", CustomAdapter)
        
        # 作成
        adapter = AdapterFactory.create("CustomEnv-v1")
        assert isinstance(adapter, CustomAdapter)
        assert adapter.env_name == "CustomEnv-v1"
    
    def test_version_number_handling(self):
        """バージョン番号の異なる環境名を正しく処理するテスト"""
        # v1
        adapter1 = AdapterFactory.create("CartPole-v1")
        assert isinstance(adapter1, CartPoleAdapter)
        
        # v0（存在しないが、基本名で判定されるべき）
        adapter0 = AdapterFactory.create("CartPole-v0")
        assert isinstance(adapter0, CartPoleAdapter)
    
    def test_case_insensitive_matching(self):
        """大文字小文字を無視したマッチングをテスト"""
        # 小文字
        adapter_lower = AdapterFactory.create("cartpole-v1")
        assert isinstance(adapter_lower, CartPoleAdapter)
        
        # 大文字
        adapter_upper = AdapterFactory.create("CARTPOLE-v1")
        assert isinstance(adapter_upper, CartPoleAdapter)
        
        # 混在
        adapter_mixed = AdapterFactory.create("CartPole-v1")
        assert isinstance(adapter_mixed, CartPoleAdapter)
