"""
AutoRL-Agent: 自律的な強化学習フレームワーク

LLMをメタコントローラーとして活用し、報酬関数の設計から学習実行までを自動化します。
"""

__version__ = "0.1.0"
__author__ = "AutoRL Team"

from autorl.orchestrator.manager import AutoRLManager
from autorl.adapter.base import SemanticAdapter

__all__ = ["AutoRLManager", "SemanticAdapter"]
