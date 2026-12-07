# rlm-skill-lab

[English](README.md) | **繁體中文**

這是一個自學專案，在一張家用顯卡（RTX 3060 Ti，8 GB）上把兩個想法做出來：

- **Recursive Language Models（RLM，遞迴語言模型）**：很長的文字不直接塞進 prompt，而是放在一個 Python 變數裡。模型寫程式去翻這段文字，也可以把其中一段交給較小的模型處理。
- **SkillRL**：把成功和失敗的執行過程整理成簡短、可重複使用的「技能」，下次放進 prompt 裡。

之後的目標是把這些技能訓練回一個小模型，看看 prompt 裡拿掉技能後，它是不是還做得好。

## 目前進度

只完成 Phase 0：共用的 LLM client、每次呼叫的 trace 紀錄、YAML 設定檔。RLM 迴圈、技能庫和訓練都還沒做。

## 需要的環境

- Python 3.11 以上和 [uv](https://docs.astral.sh/uv/)
- 已登入的 [Claude Code](https://claude.com/claude-code) CLI。「root」模型是呼叫 `claude -p`，走你的 Claude 訂閱，不需要 API key。
- 本機有在跑的 [Ollama](https://ollama.com/)，並且已下載「sub」模型（預設 `qwen3.5:9b`）

## 安裝

```bash
uv sync
uv run pytest            # 單元測試，不會真的呼叫模型
```

## 用法

```python
import llm

out = llm.complete("What is 17 * 23?", model="sub")   # 本機 Ollama 模型
print(out.text, out.input_tokens, out.output_tokens, out.cost_usd, out.latency_s)

out = llm.complete(
    [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
    model="root",                                    # 透過 CLI 呼叫 Claude
)
```

`model` 可以是設定檔裡的別名（`root`、`sub`），也可以寫成 `backend:model`，例如 `ollama:qwen3.5:4b` 或 `claude_cli:haiku`。

確認每個後端都能用、也都有記錄：

```bash
uv run python scripts/smoke_backends.py
```

它會把同一段 prompt 送給 Claude Sonnet、Claude Haiku 和本機模型，再檢查 trace 檔，最後印出 `PASS` 或 `FAIL`。

## 設定

`configs/default.yaml` 決定每個別名用哪個後端和模型、預算上限，以及 trace 存在哪裡。可以用環境變數覆蓋：

| 變數 | 作用 |
| --- | --- |
| `RLM_CONFIG` | 改用別的設定檔 |
| `RLM_ROOT_MODEL` | `root` 的模型名稱（預設 `sonnet`） |
| `RLM_SUB_MODEL` | `sub` 的模型名稱（預設 `qwen3.5:9b`） |

一次執行的累計成本到達 `budget.max_cost_usd_per_experiment` 之後，再呼叫就會丟出 `BudgetExceeded`。Claude CLI 的成本是 CLI 用定價自己估的，不是實際扣款；用訂閱時，這個上限主要是避免一次實驗把用量額度用光。

## Trace

每個 client 會寫一個 `traces/<run_id>.jsonl`，每次呼叫一行，失敗的呼叫也會記。欄位有 `run_id`、`call_id`、`parent_id`、`depth`、`alias`、`backend`、`model`、`messages`、`response`、`input_tokens`、`output_tokens`、`cost_usd`、`cumulative_cost_usd`、`latency_s`、`error`。`parent_id` 和 `depth` 是給之後的遞迴呼叫用的，可以畫成樹狀圖。

## 目錄

```
configs/   YAML 設定檔
llm/       client、後端（claude_cli、ollama）、trace 紀錄、設定讀取
scripts/   跨後端的煙霧測試
tests/     單元測試
traces/    JSONL 紀錄（不進 git）
```

## 參考資料

- [Recursive Language Models（arXiv 2512.24601）](https://arxiv.org/abs/2512.24601)、[程式碼](https://github.com/alexzhang13/rlm)
- [SkillRL（arXiv 2602.08234）](https://arxiv.org/abs/2602.08234)、[程式碼](https://github.com/aiming-lab/SkillRL)
