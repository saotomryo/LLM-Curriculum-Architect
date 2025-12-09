"""
Layer 1: Brain Layer - LLM Client

LLMとの通信を抽象化するクライアントクラス。
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
import os


class LLMClient(ABC):
    """
    LLMとの通信を抽象化する基底クラス。
    
    異なるLLMプロバイダー（Google Gemini, OpenAI等）に対応できるよう、
    共通のインターフェースを提供する。
    """
    
    @abstractmethod
    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None
    ) -> str:
        """
        プロンプトからテキストを生成する。
        
        Args:
            prompt: 入力プロンプト
            temperature: 生成の多様性（0.0-1.0）
            max_tokens: 最大トークン数
            
        Returns:
            生成されたテキスト
        """
        pass
    
    @abstractmethod
    def generate_with_json(
        self,
        prompt: str,
        temperature: float = 0.7
    ) -> Dict[str, Any]:
        """
        JSON形式のレスポンスを生成する。
        
        Args:
            prompt: 入力プロンプト
            temperature: 生成の多様性
            
        Returns:
            パースされたJSON辞書
        """
        pass


class GeminiClient(LLMClient):
    """
    Google Gemini APIを使用するクライアント。
    """
    
    def __init__(self, api_key: Optional[str] = None, model_name: str = "gemini-pro", model: Optional[str] = None):
        """
        Args:
            api_key: Gemini APIキー（Noneの場合は環境変数から取得）
            model_name: 使用するモデル名
            model: model_nameのエイリアス
        """
        try:
            import google.generativeai as genai
        except ImportError:
            raise ImportError(
                "Google Generative AIライブラリがインストールされていません。"
                "pip install google-generativeai を実行してください。"
            )
        
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "APIキーが設定されていません。引数で渡すか、"
                "環境変数 GOOGLE_API_KEY を設定してください。"
            )
        
        # model引数が指定された場合はmodel_nameを上書き
        if model:
            model_name = model
            
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(model_name)
        self.model_name = model_name
    
    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None
    ) -> str:
        """
        Gemini APIを使用してテキストを生成する。
        
        Args:
            prompt: 入力プロンプト
            temperature: 生成の多様性
            max_tokens: 最大トークン数
            
        Returns:
            生成されたテキスト
        """
        generation_config = {
            "temperature": temperature,
        }
        if max_tokens:
            generation_config["max_output_tokens"] = max_tokens
        
        try:
            response = self.model.generate_content(
                prompt,
                generation_config=generation_config
            )
            return response.text
        except Exception as e:
            raise RuntimeError(f"Gemini APIの呼び出しに失敗しました: {e}")
    
    def generate_with_json(
        self,
        prompt: str,
        temperature: float = 0.7
    ) -> Dict[str, Any]:
        """
        JSON形式のレスポンスを生成する。
        
        Args:
            prompt: 入力プロンプト
            temperature: 生成の多様性
            
        Returns:
            パースされたJSON辞書
        """
        import json
        import re
        
        # JSON形式での出力を明示的に要求
        json_prompt = f"{prompt}\n\n必ずJSON形式で出力してください。"
        
        response_text = self.generate(json_prompt, temperature)
        
        # JSONブロックを抽出（```json ... ``` の形式に対応）
        json_match = re.search(r'```json\s*(.*?)\s*```', response_text, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            # マークダウンブロックがない場合はそのままパース
            json_str = response_text
        
        # 制御文字のクリーニング（改行、タブ、CR以外を削除）
        # ASCII制御文字 (0-31) のうち、9(\t), 10(\n), 13(\r) 以外を除去
        json_str = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', json_str)
        
        # エスケープされていない改行が文字列内に含まれている場合の対策（簡易的）
        # 本来はエスケープすべきだが、ここでは正規表現での完全な修正は難しいため、
        # json.loads(..., strict=False) を試みる
        
        try:
            return json.loads(json_str, strict=False)
        except json.JSONDecodeError as e:
            # さらに強力なクリーニング: 制御文字をすべてスペースに置換してみる（改行以外）
            # json_str_cleaned = re.sub(r'[\x00-\x1f\x7f]', ' ', json_str)
            # それでもだめならエラー出力
            raise ValueError(f"JSONのパースに失敗しました: {e}\nレスポンス: {response_text}")


class OpenAIClient(LLMClient):
    """
    OpenAI APIを使用するクライアント（将来の拡張用）。
    """
    
    def __init__(self, api_key: Optional[str] = None, model_name: str = "gpt-4", model: Optional[str] = None):
        """
        Args:
            api_key: OpenAI APIキー
            model_name: 使用するモデル名
            model: model_nameのエイリアス
        """
        try:
            import openai
        except ImportError:
            raise ImportError(
                "OpenAIライブラリがインストールされていません。"
                "pip install openai を実行してください。"
            )
        
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "APIキーが設定されていません。引数で渡すか、"
                "環境変数 OPENAI_API_KEY を設定してください。"
            )
        
        # model引数が指定された場合はmodel_nameを上書き
        if model:
            model_name = model
            
        openai.api_key = self.api_key
        self.model_name = model_name
        self.client = openai.OpenAI(api_key=self.api_key)
    
    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None
    ) -> str:
        """OpenAI APIを使用してテキストを生成する。"""
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens
            )
            return response.choices[0].message.content
        except Exception as e:
            raise RuntimeError(f"OpenAI APIの呼び出しに失敗しました: {e}")
    
    def generate_with_json(
        self,
        prompt: str,
        temperature: float = 0.7
    ) -> Dict[str, Any]:
        """JSON形式のレスポンスを生成する。"""
        import json
        
        json_prompt = f"{prompt}\n\n必ずJSON形式で出力してください。"
        response_text = self.generate(json_prompt, temperature)
        
        try:
            return json.loads(response_text)
        except json.JSONDecodeError as e:
            raise ValueError(f"JSONのパースに失敗しました: {e}")
