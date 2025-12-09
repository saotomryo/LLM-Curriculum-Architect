# API リファレンス

AutoRL-Agentを拡張・利用するための主要クラスのリファレンスです。

## コアクラス

### `autorl.orchestrator.manager.AutoRLManager`

アプリケーションのメインエントリーポイントです。

**コンストラクタ:**
```python
manager = AutoRLManager(
    llm_client: LLMClient,
    env_id: str,
    adapter: SemanticAdapter,
    output_dir: str
)
```
- `llm_client`: `GeminiClient` または `OpenAIClient` のインスタンス。
- `env_id`: Gym環境ID（例: "Hopper-v4"）。
- `adapter`: 環境に合わせた `SemanticAdapter` インスタンス。
- `output_dir`: ログ、モデル、コードの保存先パス。

**メソッド:**
- `run(goal: str, stop_on_failure: bool = True)`:
  - 自律自律ループを開始します。
  - `goal`: ターゲット行動の自然言語記述。
  - `stop_on_failure`: Trueの場合、最大試行回数に達すると停止します（リプランニングが発動しない場合）。

- `_save_progress(curriculum)`: 状態を `progress.json` に保存します。
- `_load_progress()`: `progress.json` から状態を復元します。

---

### `autorl.adapter.base.SemanticAdapter`

環境アダプターの抽象基底クラスです。新しい環境に対応させる場合、このクラスを継承して実装します。

**メソッド:**
- `translate(raw_obs, raw_info) -> Dict[str, float]`:
  - 生の観測配列を、名前付き変数の辞書に変換します。
  
- `get_semantics() -> List[str]`:
  - 利用可能な変数名のリスト（例: `["angle", "velocity"]`）を返します。

- `get_semantics_description() -> Dict[str, str]`:
  - 各変数の説明文（docstring）を辞書で返します。LLMへのプロンプトに使用されます。

- `get_env_info() -> Dict[str, Any]`:
  - プランニングや分析用に、環境情報をまとめて返します。

**実装例:**
MuJoCo環境向けの実装は `autorl/adapter/mujoco_adapter.py` を参照してください。

---

### `autorl.brain.llm_client.GeminiClient`

Google Gemini API用クライアントです。

**コンストラクタ:**
```python
client = GeminiClient(api_key="...", model_name="gemini-2.0-flash-exp")
```

**メソッド:**
- `generate(prompt) -> str`: テキストレスポンスを生成します。
- `generate_with_json(prompt) -> Dict`: JSONレスポンスを生成し、エラーハンドリング付きでパースして返します。
