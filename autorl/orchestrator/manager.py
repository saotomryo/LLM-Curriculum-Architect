"""
Layer 2: Orchestrator Layer - AutoRL Manager

システム全体を統括し、自律ループ（Plan-Code-Train-Eval）を制御するメインコントローラー。
"""

from typing import Optional, Dict, Any
import gymnasium as gym
from pathlib import Path
import json
import numpy as np

from autorl.adapter.base import SemanticAdapter
from autorl.brain.llm_client import LLMClient
from autorl.brain.planner import Planner, SubGoal
from autorl.brain.coder import Coder
from autorl.brain.evaluator import Evaluator
from autorl.brain.network_designer import NetworkArchitectDesigner
from autorl.executor.rl_executor import RLExecutor


class AutoRLManager:
    """
    AutoRL-Agentのメインコントローラー。
    
    Plan-Code-Train-Evalの自律ループを制御し、
    ユーザーが提示した目標を達成するまで学習を繰り返す。
    """
    
    def __init__(
        self,
        env: gym.Env,
        adapter: SemanticAdapter,
        llm_client: LLMClient,
        output_dir: str = "./output",
        total_timesteps_per_task: int = 10000,
        resume: bool = False
    ):
        """
        Args:
            env: 学習環境
            adapter: 環境に対応したSemanticAdapter
            llm_client: LLMクライアント
            output_dir: 出力ディレクトリ
            total_timesteps_per_task: 各タスクの学習ステップ数
            resume: 以前の進捗から再開するかどうか
        """
        self.env = env
        self.adapter = adapter
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.total_timesteps_per_task = total_timesteps_per_task
        self.resume = resume
        self.progress_file = self.output_dir / "progress.json"
        
        # Brain Moduleの初期化
        self.planner = Planner(llm_client)
        self.coder = Coder(llm_client)
        self.evaluator = Evaluator(llm_client)
        self.network_designer = NetworkArchitectDesigner(llm_client)
        
        # Executorの初期化
        self.executor = RLExecutor(env, str(self.output_dir))
        
        # 知識ベース（成功したパラメータの保存）
        self.knowledge_base: Dict[str, Any] = {
            "successful_rewards": [],
            "hyperparameters": {},
            "network_configs": [],
        }
    
    def _json_default(self, obj):
        """JSONシリアライズ用のカスタムエンコーダー"""
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")

    def run(self, grand_goal: str, stop_on_failure: bool = True):
        """
        大きな目標を達成するための自律ループを実行する。
        
        Args:
            grand_goal: ユーザーが提示した目標
            stop_on_failure: フェーズ失敗時に停止するかどうか
        """
        print("=" * 80)
        print("AutoRL-Agent を起動します")
        print("=" * 80)
        print(f"目標: {grand_goal}\n")
        
        curriculum = []
        
        # レジューム機能: 進捗の読み込み
        if self.resume and self.progress_file.exists():
            print("以前の進捗を読み込んでいます...")
            curriculum = self._load_progress()
            if curriculum:
                print(f"進捗を復元しました: {len(curriculum)}個のサブゴール")
                
                # 失敗状態で中断していた場合、試行回数を増やして継続する
                MAX_TOTAL_ATTEMPTS = 20
                for task in curriculum:
                    if not task.completed and task.attempts >= task.max_attempts:
                        if task.max_attempts >= MAX_TOTAL_ATTEMPTS:
                            print(f"タスク '{task.name}' は試行回数の上限({MAX_TOTAL_ATTEMPTS})に達しました。")
                            print("現在の目標設定では達成困難と判断し、カリキュラムの再設計（リプランニング）を行います。")
                            
                            new_curriculum = self.planner.replan(
                                grand_goal,
                                self.adapter.get_env_info(),
                                task
                            )
                            
                            if new_curriculum:
                                print(f"新しいカリキュラムで再起動します...")
                                self._save_progress(new_curriculum)
                                # リプランニングされたカリキュラムで再実行
                                # 注: 無限再帰を防ぐためのカウンターが必要だが、今回は簡易実装
                                print("--- リプランニングされたカリキュラムで実行を再開します ---")
                                self.run(grand_goal, stop_on_failure)
                                return

                        print(f"タスク '{task.name}' は最大試行回数に達していました。")
                        task.max_attempts += 5
                        print(f"最大試行回数を {task.max_attempts} に増やして再開します。")
        
        # カリキュラムがない場合（初回または読み込み失敗）は新規作成
        if not curriculum:
            # 1. 目標分解
            print("【Phase 1】目標を分解しています...")
            environment_info = {
                "available_variables": self.adapter.get_semantics(),
                "variable_descriptions": self.adapter.get_semantics_description()
            }
            curriculum = self.planner.plan(grand_goal, environment_info)
            
            print(f"\n{len(curriculum)}個のサブゴールに分解しました:")
            for i, subgoal in enumerate(curriculum, 1):
                print(f"  {i}. {subgoal.name}")
                print(f"     {subgoal.description}")
            print()
            
            # 初期進捗を保存
            self._save_progress(curriculum)
        
        # 2. カリキュラム実行ループ
        for task_idx, task in enumerate(curriculum, 1):
            print("=" * 80)
            print(f"【Phase {task.phase}】{task.name}")
            print("=" * 80)
            
            if task.completed:
                print("✓ このフェーズは既に完了しています。スキップします。\n")
                
                # 完了済みタスクのモデルをロードして、継続学習の準備をする
                checkpoint_path = self.output_dir / f"phase{task.phase}_success.zip"
                if checkpoint_path.exists():
                    try:
                        self.executor.load_checkpoint(str(checkpoint_path))
                        print(f"  チェックポイントをロードしました: {checkpoint_path}")
                    except Exception as e:
                        print(f"  警告: チェックポイントのロードに失敗しました: {e}")
                continue
            
            print(f"説明: {task.description}")
            print(f"成功基準: {task.success_criteria}\n")
            
            success = self._execute_task_loop(task, task_idx, curriculum)
            
            if success:
                print(f"\n✓ Phase {task.phase} を完了しました！\n")
            else:
                print(f"\n✗ Phase {task.phase} は最大試行回数に達しました。")
                if stop_on_failure:
                    print("stop_on_failure=True のため、プロセスを停止します。")
                    print("改善提案を確認し、コードまたはパラメータを調整してから再開してください。")
                    return
                print("次のフェーズに進みます...\n")
        
        # 3. 最終評価
        print("=" * 80)
        print("すべてのフェーズが完了しました！")
        print("=" * 80)
        
        # 最終モデルを保存
        final_model_path = self.executor.save_checkpoint("final_model")
        print(f"最終モデルを保存しました: {final_model_path}")
        
        # 知識ベースを保存
        self._save_knowledge_base()
        
        # 完了したら進捗ファイルを削除（オプション）
        # if self.progress_file.exists():
        #     self.progress_file.unlink()

    def _save_progress(self, curriculum: list):
        """現在の進捗（カリキュラムの状態）をJSONに保存する"""
        data = {
            "subgoals": [sg.to_dict() for sg in curriculum],
            "knowledge_base": self.knowledge_base
        }
        with open(self.progress_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=self._json_default)
        # print(f"進捗を保存しました: {self.progress_file}")

    def _load_progress(self) -> list:
        """進捗ファイルからカリキュラムを復元する"""
        try:
            with open(self.progress_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            # カリキュラムの復元
            curriculum = [SubGoal.from_dict(sg_data) for sg_data in data.get("subgoals", [])]
            
            # 知識ベースの復元（もしあれば）
            if "knowledge_base" in data:
                # 辞書のキーが文字列になっているため、必要に応じて型変換などはここで行う
                # 今回は単純に代入
                kb_data = data["knowledge_base"]
                # 既存の構造を維持しつつ更新
                self.knowledge_base.update(kb_data)
                
            return curriculum
        except Exception as e:
            print(f"進捗の読み込みに失敗しました: {e}")
            return []
    
    def _execute_task_loop(self, task: SubGoal, task_idx: int, curriculum: list) -> bool:
        """
        単一のサブゴールに対する学習ループを実行する。
        
        Args:
            task: 実行するサブゴール
            task_idx: タスクのインデックス
            curriculum: 全体のカリキュラム（進捗保存用）
            
        Returns:
            成功したかどうか
        """
        # 前回のフィードバックがあれば読み込む
        feedback_parts = []
        if task.feedback:
            feedback_parts.append(f"【システムからの改善提案】\n{task.feedback}")
        
        if task.user_feedback:
            print(f"ユーザーからのフィードバックを適用します:\n{task.user_feedback}")
            feedback_parts.append(f"【ユーザーからのフィードバック】\n{task.user_feedback}")
            # 一度適用したらクリアするか、維持するか？
            # ここでは継続的な改善のために維持するが、状況が変わればユーザーが消す運用とする
        
        feedback: Optional[str] = "\n\n".join(feedback_parts) if feedback_parts else None
        
        # 前回のコードと統計情報を読み込む
        previous_code = task.last_attempt_code
        previous_stats = task.last_attempt_stats
        history = task.history  # 履歴を読み込む
        
        if feedback:
            print(f"適用されるフィードバック:\n{feedback[:100]}...")
        
        # タスク開始時にネットワーク構成を設計（最初の試行のみ）
        print("ネットワーク構成を設計しています...")
        network_config = self.network_designer.design_network(
            task_description=task.description,
            observation_space_info=str(self.env.observation_space),
            action_space_info=str(self.env.action_space),
            additional_context=f"成功基準: {task.success_criteria}"
        )
        print("設計されたネットワーク構成:")
        print("-" * 40)
        print(json.dumps(network_config, indent=2, ensure_ascii=False))
        print("-" * 40 + "\n")
        
        while not task.completed and task.attempts < task.max_attempts:
            attempt = task.attempts + 1
            print(f"\n--- 試行 {attempt}/{task.max_attempts} ---")
            
            # 進捗を保存（試行回数が増えたため）
            self._save_progress(curriculum)
            
            # 1. 報酬関数コード生成
            print("報酬関数を生成しています...")
            reward_code = self.coder.generate_reward_function(
                task_description=task.description,
                available_vars=self.adapter.get_semantics(),
                var_descriptions=self.adapter.get_semantics_description(),
                feedback=feedback,
                previous_code=previous_code,
                previous_stats=previous_stats,
                history=history # 履歴を渡す
            )
            
            print("生成された報酬関数:")
            print("-" * 40)
            print(reward_code)
            print("-" * 40)
            
            # コードを保存
            code_path = self.output_dir / f"reward_phase{task.phase}_attempt{attempt}.py"
            code_path.write_text(reward_code)
            print(f"コードを保存しました: {code_path}\n")
            
            # 2. 学習実行
            # AIが提案したtimestepsを使用する（以前のハードコード値より優先）
            current_timesteps = network_config.get("total_timesteps", self.total_timesteps_per_task)
            print(f"学習を開始します（{current_timesteps}ステップ）...")
            try:
                training_results = self.executor.train(
                    reward_code=reward_code,
                    adapter=self.adapter,
                    total_timesteps=current_timesteps,
                    network_config=network_config
                )
                
                training_stats = training_results["training_stats"]
                reward_stats = training_results["reward_stats"]
                
            except Exception as e:
                print(f"エラー: 学習中にエラーが発生しました: {e}")
                feedback = f"学習中にエラーが発生しました: {e}\n報酬関数を修正してください。"
                task.attempts += 1
                task.feedback = feedback
                
                # エラー履歴も保存
                task.history.append({
                    "attempt": attempt,
                    "code": reward_code,
                    "error": str(e),
                    "success": False
                })
                
                # エラー時も現在のコードを保存して、次回の修正ベースにする
                task.last_attempt_code = reward_code
                previous_code = reward_code
                
                self._save_progress(curriculum)
                continue
            
            # 3. 評価
            print("\n学習結果を評価しています...")
            evaluation = self.evaluator.evaluate(
                task_description=task.description,
                success_criteria=task.success_criteria,
                training_stats=training_stats,
                reward_stats=reward_stats,
                current_code=reward_code
            )
            
            print(f"評価結果: {'成功' if evaluation.success else '失敗'}")
            print(f"信頼度: {evaluation.confidence:.2f}")
            print(f"理由: {evaluation.reasoning}")
            
            if not evaluation.success:
                print(f"改善提案: {evaluation.suggestions}")
            
            # ステータス更新
            self.planner.update_subgoal_status(task, evaluation.success)
            
            if evaluation.success:
                # 成功した報酬関数を知識ベースに保存
                self.knowledge_base["successful_rewards"].append({
                    "phase": task.phase,
                    "task": task.name,
                    "code": reward_code,
                    "stats": training_stats,
                    "network_config": network_config  # ネットワーク構成も保存
                })
                
                # チェックポイント保存
                checkpoint_path = self.executor.save_checkpoint(f"phase{task.phase}_success")
                print(f"チェックポイントを保存しました: {checkpoint_path}")
                
                # 成功時はフィードバック等をクリア
                task.feedback = None
                task.last_attempt_code = None
                task.last_attempt_stats = None
                
                # 履歴にも成功を記録
                task.history.append({
                    "attempt": attempt,
                    "code": reward_code,
                    "stats": training_stats,
                    "evaluation": {
                        "success": True,
                        "reasoning": evaluation.reasoning,
                        "suggestions": evaluation.suggestions
                    }
                })
                
                # 成功状態で進捗を保存
                self._save_progress(curriculum)
                
                return True
            else:
                # フィードバックを生成
                feedback = self.evaluator.create_feedback(evaluation, training_stats)
                
                # 次の試行のために情報を保存
                task.feedback = feedback
                task.last_attempt_code = reward_code
                task.last_attempt_stats = training_stats
                
                # 履歴に失敗を記録
                task.history.append({
                    "attempt": attempt,
                    "code": reward_code,
                    "stats": training_stats,
                    "evaluation": {
                        "success": False,
                        "reasoning": evaluation.reasoning,
                        "suggestions": evaluation.suggestions
                    }
                })
                
                # ループ内変数も更新
                previous_code = reward_code
                previous_stats = training_stats
                history = task.history
                
                # 失敗状態で進捗を保存
                self._save_progress(curriculum)
        
        return False
    
    def _save_knowledge_base(self):
        """知識ベースをJSONファイルとして保存する。"""
        kb_path = self.output_dir / "knowledge_base.json"
        
        # コードは別ファイルに保存（JSONに含めない）
        kb_for_json = {
            "successful_rewards": [
                {
                    "phase": item["phase"],
                    "task": item["task"],
                    "stats": item["stats"],
                    "network_config": item.get("network_config")
                }
                for item in self.knowledge_base["successful_rewards"]
            ],
            "hyperparameters": self.knowledge_base["hyperparameters"]
        }
        
        with open(kb_path, "w", encoding="utf-8") as f:
            json.dump(kb_for_json, f, indent=2, ensure_ascii=False, default=self._json_default)
        
        print(f"知識ベースを保存しました: {kb_path}")
