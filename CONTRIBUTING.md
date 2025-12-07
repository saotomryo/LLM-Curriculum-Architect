# Contributing to AutoRL-Agent

AutoRL-Agentへのコントリビューションをありがとうございます！

## 開発ワークフロー

### ブランチ戦略

- `main`: 安定版（Phase 1完了）
- `develop`: 開発ブランチ
- `feature/*`: 新機能開発
- `bugfix/*`: バグ修正
- `phase2/*`: Phase 2関連の機能
- `phase3/*`: Phase 3関連の機能

### ブランチの作成

```bash
# 新機能の開発
git checkout -b feature/network-designer

# バグ修正
git checkout -b bugfix/fix-reward-calculation

# Phase 2の機能
git checkout -b phase2/unity-adapter

# Phase 3の機能
git checkout -b phase3/dynamic-network-config
```

## 開発環境のセットアップ

### 1. リポジトリのクローン

```bash
git clone https://github.com/yourusername/AutoRL_agent.git
cd AutoRL_agent
```

### 2. 仮想環境の作成

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# または
.venv\Scripts\activate  # Windows
```

### 3. 依存関係のインストール

```bash
# 開発用の依存関係を含めてインストール
pip install -e ".[dev]"
```

### 4. 開発ツールのインストール

```bash
pip install -r requirements.txt
```

## コーディング規約

### Pythonスタイル

- **PEP 8**に準拠
- **型ヒント**を使用（Python 3.9+）
- **Docstring**はGoogle形式

### コードフォーマット

```bash
# Black でフォーマット
black autorl/ tests/ examples/

# flake8 でリント
flake8 autorl/ tests/ examples/

# mypy で型チェック
mypy autorl/
```

### コミットメッセージ

コミットメッセージは以下の形式に従ってください：

```
<type>: <subject>

<body>

<footer>
```

**Type:**
- `feat`: 新機能
- `fix`: バグ修正
- `docs`: ドキュメントのみの変更
- `style`: コードの意味に影響しない変更（空白、フォーマットなど）
- `refactor`: バグ修正や機能追加ではないコードの変更
- `test`: テストの追加や修正
- `chore`: ビルドプロセスやツールの変更

**例:**
```
feat: Add Unity ML-Agents adapter

Implemented UnityAdapter class that translates Unity observations
to semantic state dictionaries.

- Added UnityAdapter in autorl/adapter/unity_adapter.py
- Added unit tests in tests/test_unity_adapter.py
- Updated documentation

Closes #42
```

## テスト

### テストの実行

```bash
# すべてのテストを実行
pytest tests/ -v

# カバレッジ付きで実行
pytest tests/ -v --cov=autorl --cov-report=html

# 特定のテストファイルのみ実行
pytest tests/test_adapter.py -v
```

### 新しいテストの追加

新機能を追加する際は、必ず対応するテストを作成してください：

1. `tests/`ディレクトリに新しいテストファイルを作成
2. テストクラスとテストメソッドを実装
3. モックを使用してLLM依存を排除
4. すべてのテストが成功することを確認

### テストの要件

- **カバレッジ**: 新しいコードは最低80%のカバレッジを目指す
- **モック**: LLM APIへの実際の呼び出しは避ける
- **独立性**: テストは互いに独立して実行可能であること

## プルリクエスト

### プルリクエストの作成

1. フォークまたはブランチを作成
2. 変更を実装
3. テストを追加・実行
4. コードをフォーマット
5. コミット
6. プルリクエストを作成

### プルリクエストのチェックリスト

- [ ] すべてのテストが成功している
- [ ] 新しいコードにテストを追加した
- [ ] コードがフォーマットされている（Black）
- [ ] リントエラーがない（flake8）
- [ ] 型チェックが通る（mypy）
- [ ] ドキュメントを更新した
- [ ] コミットメッセージが規約に従っている

### レビュープロセス

1. プルリクエストを作成
2. 自動テストが実行される
3. コードレビューを受ける
4. 必要に応じて修正
5. 承認後、マージ

## ディレクトリ構造

新しいファイルを追加する際は、以下の構造に従ってください：

```
autorl/
├── adapter/        # 環境アダプター
├── brain/          # LLM関連モジュール
├── executor/       # RL実行エンジン
└── orchestrator/   # メインコントローラー

tests/              # ユニットテスト
examples/           # 使用例
docs/               # ドキュメント
```

## ドキュメント

### ドキュメントの更新

以下の場合はドキュメントを更新してください：

- 新しい機能を追加した
- APIを変更した
- 新しい環境をサポートした
- 使用例を追加した

### ドキュメントの場所

- `README.md`: プロジェクト概要
- `PROJECT_STRUCTURE.md`: アーキテクチャの詳細
- `docs/`: 詳細なガイドとチュートリアル
- Docstring: コード内のドキュメント

## 質問とサポート

- **Issue**: バグ報告や機能リクエストはGitHub Issuesで
- **Discussion**: 一般的な質問はGitHub Discussionsで
- **Email**: 緊急の場合はメンテナーに直接連絡

## ライセンス

コントリビューションはMITライセンスの下で公開されます。

## 謝辞

AutoRL-Agentへのコントリビューションに感謝します！
