## 実行時の注意事項

- 既存の成果物が存在する `outputs_hirag/` ディレクトリで `run_hirag_document.py` を再実行する際は、ユーザーから明示的な指示がない限り `--force-reindex` フラグを絶対に使用しない。  
  - `--force-reindex` を付与すると `ensure_clean_dir()` が呼ばれ、既存のグラフ出力（例: `graph_chunk_entity_relation.graphml`）を含む成果物が削除されてしまう。  
  - 再処理やクリーンアップが必要かは事前にユーザーへ確認し、必要であれば成果物のバックアップ取得などを提案する。  
- もし誤って `--force-reindex` を使用してしまった場合は、すぐにユーザーへ報告し、再生成手順や復旧案を提示する。


