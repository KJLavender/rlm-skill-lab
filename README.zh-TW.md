# rlm-skill-lab

[English](README.md) | **繁體中文**

這是一個自學專案，在一張家用顯卡（RTX 3060 Ti，8 GB）上把兩個想法做出來：

- **Recursive Language Models（RLM，遞迴語言模型）**：很長的文字不直接塞進 prompt，而是放在一個 Python 變數裡。模型寫程式去翻這段文字，也可以把其中一段交給較小的模型處理。
- **SkillRL**：把成功和失敗的執行過程整理成簡短、可重複使用的「技能」，下次放進 prompt 裡。

之後的目標是把這些技能訓練回一個小模型，看看 prompt 裡拿掉技能後，它是不是還做得好。

## 目前進度

目前完成：

- Phase 0：共用的 LLM client、每次呼叫的 trace 紀錄、YAML 設定檔。
- Phase 1：最小的 RLM 迴圈、在獨立行程裡執行的 REPL、合成測試任務、trace viewer。
- Phase 2：比較四種「Claude 和本機模型怎麼分工」的方式，看成本、時間和準確度。
- Phase 3：從過去的執行整理出技能庫，跟「無記憶」和「原始軌跡」比較。目標只達成一半（見下面）。
- Phase 4：用根模型答對的執行微調小模型（Qwen3-1.7B），再測它在 prompt 有技能和沒有技能時的表現。
- Phase 5：Docker sandbox；Kubernetes 執行器只留介面。

## 需要的環境

- Python 3.11 以上和 [uv](https://docs.astral.sh/uv/)
- 已登入的 [Claude Code](https://claude.com/claude-code) CLI。「root」模型是呼叫 `claude -p`，走你的 Claude 訂閱，不需要 API key。
- 本機有在跑的 [Ollama](https://ollama.com/)，並且已下載「sub」模型（預設 `qwen3.5:9b`）和做 embedding 用的 `bge-m3`
- 選用：Docker 和 `python:3.12-slim` image，給 Docker sandbox 用
- 選用，訓練用（Phase 4）：NVIDIA 顯卡，並執行 `uv sync --group train`（會裝 CUDA 12.8 版的 PyTorch、transformers、peft、trl、bitsandbytes）。在 8 GB 的 RTX 3060 Ti 上測過。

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

## 跑一次 RLM

```python
import rlm

result = rlm.completion(long_text, "How many orders were refunded?", sub="claude_cli:haiku")
print(result.answer, result.steps, result.subcalls, result.cost_usd)
```

過程是這樣：

1. `long_text` 會載入一個獨立的 Python 行程，變成變數 `context`。根模型只看得到它的長度和前 1,000 個字元。
2. 根模型回覆 ```` ```repl ```` 程式碼區塊，程式在那個行程裡執行，印出來的結果（截到 10,000 字元）再傳回給根模型。
3. 程式裡可以用 `llm_query(prompt)` 和 `llm_query_batched(prompts)` 問子模型。這些呼叫會回到主程式，由主程式實際去呼叫 LLM。REPL 行程本身沒有任何憑證，也不能直接呼叫 LLM。
4. 程式呼叫 `FINAL(answer)` 或 `FINAL_VAR(name)` 就結束；碰到步數、子呼叫數或單次成本上限也會停（見設定檔的 `budget`）。

一段程式跑超過 `executor.timeout_s`（等子呼叫的時間不算）會被強制結束，REPL 重開，只保留 `context`。送給 Ollama 子模型的 prompt 如果超過它的 `num_ctx` 會直接被拒絕，因為 Ollama 遇到太長的 prompt 會默默截掉前面。

## 評測

```bash
uv run python -m evals.run_eval --tasks needle aggregation \
    --lengths 50000 400000 --seeds 0 1 2 --sub claude_cli:haiku --max-cost 4
```

任務都是程式產生的（`evals/tasks.py`），不用下載資料：

- `needle`：一段很長的填充文字裡藏了一組代碼。
- `aggregation`：幾千筆購買紀錄，問某個類別有幾筆。紀錄裡沒寫類別，要從商品名稱判斷。
- `reviews`：幾千則短的商品評論，問負評有幾則。用詞有陷阱，例如 "isn't bad at all" 其實是好評。計分有部分分數，是 0.75 的「誤差」次方。
- `reviews_llm`、`pairs`、`codeqa`：之後加的，說明在下面。

每種任務都有 `train` 和 `heldout` 兩個變體，用詞不同。直接呼叫的對照組會把 context 截到 `--direct-window-chars`（預設 100,000 字元）再送給根模型，模擬 window 不夠大的模型。結果存在 `evals/results/`。

查看一次執行的過程：

```bash
uv run python tools/trace_viewer/view.py            # 最新的 trace
uv run python tools/trace_viewer/view.py traces/<run_id>.jsonl --full
```

會用樹狀圖印出每一步的程式碼、輸出和子呼叫。

### Phase 1 結果

根模型 Sonnet、子模型 Haiku，都走 Claude CLI。每列 3 個 seed，成本是 CLI 的估算值。

| 任務 | Context 長度 | 直接呼叫（只看前 100K 字元） | RLM | 直接呼叫成本 | RLM 成本 |
| --- | --- | --- | --- | --- | --- |
| needle | 50K 字元 | 3/3 | 3/3 | $0.068 | $0.017 |
| needle | 400K 字元 | 2/3 | 3/3 | $0.130 | $0.017 |
| aggregation | 50K 字元 | 3/3 | 3/3 | $0.109 | $0.023 |
| aggregation | 400K 字元 | 0/3 | 3/3 | $0.209 | $0.025 |

context 是直接呼叫 window 的 4 倍時，RLM 全部答對，成本大約是 1/8。但要注意：根模型這幾題全部用 regex 和一般 Python 就解完了，一次子呼叫都沒用。這兩種任務測不到子呼叫。

後來加了 `reviews` 想逼它用子呼叫，結果還是沒有：在 400K 字元（2,762 則評論）上，根模型把評論拆成子句、把商品名稱和數字換成佔位符號，發現只有 92 種句型，自己判斷完再用 regex 計數。2 題全對，每題約 $0.10；直接呼叫是 0/2。用模板產生的資料都可以被這樣反推，所以真的需要子呼叫的任務，文字不能只來自一小組模板。

### 五種任務上的直接呼叫、RAG 和 RLM

照計畫再加兩種任務：`pairs` 算「同一位顧客（或同一天）、兩筆都是某類別」的訂單有幾對，答案會隨資料量平方成長；`codeqa` 把真實的 PyYAML 原始碼串成一段文字，問某個函式定義在哪個檔案（train），或有幾個檔案呼叫它（heldout）。簡單 RAG 對照組（`--methods rag`）把文字切成 2,000 字元的塊，用 bge-m3 embedding 挑出跟問題最接近的 8 塊，只把這幾塊給模型。

200K 字元（約 5 萬 tokens），根模型 Sonnet、子模型 Haiku，每格 2 個 seed；直接呼叫只看前 100K 字元：

| 任務 | 直接呼叫 | 簡單 RAG | RLM | RLM 每題成本 |
| --- | --- | --- | --- | --- |
| needle | 0/2 | 2/2 | 2/2 | $0.016 |
| aggregation | 0/2 | 0/2 | 2/2 | $0.025 |
| pairs | 0/2 | 0/2 | 2/2 | $0.025 |
| codeqa（真實程式碼） | 2/2 | 1/2 | 2/2 | $0.016 |
| reviews_llm | 0/2 | 0/2 | 0/2（約 440 則裡少算 33 和 47 則） | $0.19 |

直接呼叫每題 $0.13 到 $0.24，RAG 大約 $0.03 到 $0.04。RAG 找得到單一事實，但回答不了要看過每一筆紀錄的問題。RLM 在能用程式解決的題目上全對；需要子模型逐筆判斷時，還是會少算。

### 真的需要子呼叫的任務：`reviews_llm`

為了擋掉反推模板的做法，`evals/build_review_pool.py` 讓本機的 `qwen3.5:4b` 依照每則的規格寫了 2,607 則短評論，規格包括商品、好評或負評、有沒有運送問題、語氣（例如「提到一個優點，但整體明顯是負評」）。接著讓 Claude Haiku 在看不到規格的情況下標註，標註跟規格不一致的就丟掉，剩下 2,388 則（`evals/data/review_pool.jsonl`）。其中 120 則也用 `qwen3.5:9b` 標過，兩個模型有 119 則一致。train 和 heldout 用的商品不同，問題也不同：train 問負評有幾則，heldout 問有運送問題的有幾則。

這些評論沒有一小組固定句型，所以根模型只能把評論交給子模型判斷。這個任務也很難：根模型 Sonnet、子模型 Haiku、100K 字元（約 450 則評論）時，三次都少算了 9 到 27 則（平均分數 0.03）。根模型的子呼叫多半要求「只回傳負評的編號」，這種格式很容易漏掉。

## 每個角色該用本機模型還是 Claude？（Phase 2）

在 `reviews_llm` train、100K 字元上比四種設定，每種 3 個 seed。「子模型」是指 `llm_query` 背後的模型。

| 設定 | 根模型 | 子模型 | 深度 | 計數準確度 | 每題成本 | 每題時間 |
| --- | --- | --- | --- | --- | --- | --- |
| A | Sonnet | Haiku | 1 | 0.91 | $0.29 | 123 秒 |
| B | Sonnet | 本機 qwen3.5:9b | 1 | 0.80 | $0.18 | 351 秒 |
| C | 本機 qwen3.5:9b | 本機 qwen3.5:9b | 1 | 0.08 | $0 | 596 秒 |
| D | Sonnet | 本機 qwen3.5:9b，每次子呼叫都是一個子 RLM | 2 | 0（沒給答案） | $0.56 | 1,897 秒 |

計數準確度是 1 −｜答案 − 正確答案｜／正確答案。任務本身的分數（0.75 的「誤差」次方）在這裡每一列都接近 0，因為每個答案至少都差了 9。

![Phase 2：計數準確度對成本和時間](docs/phase2.svg)

在這個任務上看得出的事：

- B 比 A 省了大約三分之一的成本，但漏算的評論多一倍，時間也將近 3 倍。這台電腦的 Ollama 一次只處理一個請求（同時送 4 個請求，每秒總 token 數跟送 1 個一樣），所以批次子呼叫會排隊。在這個任務上不划算。
- C：本機 9B 模型當根模型時，大部分步驟都在除錯自己寫的解析程式（例如「少了 26 則評論，要處理解析錯誤」），最後答 0、33、19，正確答案大約是 220。
- D：每次子呼叫都開一個以本機模型為根模型的子 RLM，沒有任何一題在每題 $0.50 的上限內完成。用預設上限（50 次子呼叫、子 RLM 8 步）的話一題要好幾個小時，所以 D 改成最多 10 次子呼叫、子 RLM 最多 5 步。
- Claude 的成本是 CLI 用定價估算的；本機呼叫算 $0。

## 技能庫（Phase 3）

`skills/` 會把過去的執行整理成簡短的策略筆記（「技能」），再把相關的技能放進根模型的 system prompt：

1. 從 trace 收集每次執行，依評測結果標成功或失敗（`skills/trajectories.py`）。
2. 請根模型寫技能：成功的整理成「怎麼做」，失敗的整理成「要避開什麼」（`skills/distill.py`）。
3. 用 embedding 相似度（Ollama 上的 bge-m3）合併重複的技能；檢索時以相似度排序，成效好的技能只加一點分；一直失敗的技能會被淘汰（`skills/bank.py`）。
4. 技能庫只能從 `train` 的執行學。成效統計只有加 `--update-bank` 時才會更新，而且只在 train 上用。

```bash
uv run python -m skills.build_bank --runs <評測 run id> --bank skills/data/bank.json
uv run python -m evals.run_eval --tasks reviews_llm --variant heldout --memory skills --bank skills/data/bank.json ...
uv run python -m evals.run_eval ... --memory raw --raw-runs <評測 run id>   # 用原始軌跡當 few-shot
```

`reviews_llm` heldout 的結果（根模型和子模型都是 Haiku，100K 和 200K 字元各 6 個 seed，每列 12 次）：

| 記憶 | 平均分數 | 完全答對 | prompt 裡的記憶文字 | 根模型 input tokens | 每題成本 |
| --- | --- | --- | --- | --- | --- |
| 無 | 0.46 | 0/12 | 0 | 22.5K | $0.063 |
| 原始軌跡（2 筆） | 0.61 | 2/12 | 7,785 字元 | 49.9K | $0.081 |
| 技能庫（2 個通用 + 2 個任務專屬） | 0.60 | 1/12 | 2,811 字元 | 42.8K | $0.080 |
| 技能庫再演化一輪後 | 0.44 | 2/12 | 2,967 字元 | 28.9K | $0.064 |
| 用「相對成功」重建的技能庫（train 執行中最好 vs 最差的三分之一） | 0.49 | 1/12 | 2,459 字元 | 28.4K | $0.075 |

最後一列是事先講好的最後一次嘗試：因為這個任務的 train 執行沒有一次完全答對，改把「成功」定義成最接近正確答案的前三分之一，只用 train 的執行重新建技能庫，也不做演化。結果一樣沒贏過原始軌跡。我就停在這裡，因為再對同一組 heldout 題目試更多做法，等於是在用它們調參數。

每列只有 12 題，太少了，分不出 0.61 和 0.60（標準差約 0.25）。所以另外用 24 題全新的 heldout 題目（之前沒用過的 seed）做了一次確認性比較，比的是原始軌跡和第一版技能庫（在看到任何 heldout 結果之前就建好的）：

| 記憶（24 題新題目） | 平均分數 | 計數準確度 | 根模型 input tokens | 每題成本 |
| --- | --- | --- | --- | --- |
| 原始軌跡 | 0.46 ± 0.05 | 0.984 | 49.5K | $0.083 |
| 技能庫 | 0.37 ± 0.06 | 0.969 | 48.4K | $0.074 |

逐題配對比較，技能庫低了 0.09 ± 0.07。所以 Phase 3 的目標沒有達成：在這裡，結構化的技能沒有比原始軌跡準；prompt 雖然比較短，但大部分 token 來自執行過程本身，整體的根模型 token 也沒有省下來。

兩種記憶都有幫助，大約高 0.15。技能庫用的 prompt 文字只有原始軌跡的三分之一左右，但準確率沒有比較高，所以 Phase 3 的目標（比原始軌跡準，而且 token 更少）只達成一半。再演化一輪反而變差：從「少算」學到的技能叫模型重新檢查負評，結果 train 上每次都多算，下一輪蒸餾又往更偏的方向走。只從失敗學、沒有成功的例子可以對照時，演化不穩定。

過程中找到兩個 bug。一是用「相似度 × 成功率」排序，會讓最先被選到的技能一直被選（每個問題都拿到同樣 4 個），現在改成相似度加上一點成效分數。二是第一次評測時用 heldout 的結果更新了技能統計，這是資料洩漏，現在要加 `--update-bank` 才會更新。

在模板產生的任務上情況不同：Haiku 不靠記憶在 100K 和 400K 就已經全對；到 1M 字元時，原始軌跡（1.00）贏過無記憶（0.66）和技能庫（0.61），因為原始軌跡裡有 Sonnet 反推模板的做法，Haiku 可以直接照抄。

## 把技能練進權重（Phase 4）

小模型能不能學會技能庫描述的拆解習慣，讓技能不必再放在 prompt 裡？

1. 老師的執行：根模型 Sonnet、子模型 Haiku，加上技能庫的提示，在 needle、aggregation、reviews 的 `train` 變體上跑（30K 到 100K 字元），117 題答對 114 題。
2. `training/build_sft_data.py` 從每次答對的執行取出根模型的對話，並把 system prompt 裡的 `<skills>` 段落拿掉，讓學生看不到提示。114 筆資料都在 4,096 tokens 以內（中位數 1,824）。
3. `training/sft.py` 用 QLoRA 微調 Qwen3-1.7B（4-bit 基底、所有 projection 掛 rank 16 的 LoRA、只對模型自己的回覆算 loss），跑 2 個 epoch。loss 從 3.48 降到 0.50，花了 17 分鐘。記憶體峰值 9.8 GB，超過顯卡的 8 GB，Windows 借用了系統記憶體，所以每步比短測試時慢。
4. 讓學生模型當 RLM 的根模型（`llm_query` 背後是 Haiku），在 `heldout` 變體上跑，30K 和 60K 字元，每一格 12 題。

```bash
uv sync --group train
uv run python -m training.build_sft_data --runs <老師的 run id> --require-guidance
uv run --group train python -m training.sft --data training/data/sft.jsonl --out training/runs/qwen3-1.7b-rlm
uv run --group train python -m evals.run_eval --root student --root-adapter training/runs/qwen3-1.7b-rlm ...
```

| 學生模型（Qwen3-1.7B） | prompt 沒有技能 | prompt 有技能 |
| --- | --- | --- |
| 訓練前 | 0.00 | 0.00 |
| 訓練後 | 0.10 | 0.17 |

訓練後依任務看：needle 沒有技能時 4 題對 1 題，有技能時對 2 題；aggregation 和 reviews 還是 0。

計畫的判斷方式是看「訓練後、沒有技能」能不能接近「訓練前、有技能」。結果是有，但只是因為後者是 0：這個模型完全沒辦法使用寫在 prompt 裡的技能。訓練把一小部分知識放進了權重，而且主要是最簡單的那部分。

從 trace 看得出的行為變化：

- 訓練前它會照格式寫程式，但不會先看資料。找 PIN 時一直用 `team zephyr\s+([0-9]+)` 搜尋，一直得到「找不到」。
- 訓練後它的第一步會先印出 `context` 的前幾行，跟老師一樣。在 aggregation 上它接著搜尋 `item: electronics`，但紀錄裡沒寫類別，所以什麼都沒找到，就沒有檢查直接回答 0。
- 學生模型從頭到尾都沒有呼叫子模型。老師在這些任務上主要用程式解，很少用子呼叫，所以訓練資料裡幾乎沒有可以學的例子。

### 選做：小規模 GRPO

`training/grpo.py` 在最簡單的任務上試強化學習（GRPO，用 TRL）。Qwen3-0.6B 會拿到問題和 `context` 的長度，但看不到內容，要寫一個印出答案的程式區塊。每個答案都在 RLM 用的同一個 REPL sandbox 裡執行。reward：答對得 1 分，再依長度扣成本分；沒有程式區塊得 −0.2。每題產生 8 個答案，用 LoRA，GPU 記憶體約 2.4 GB，每次 2 到 3 分鐘。準確率用 30 題換了問法的 heldout 題目來量。

| 版本 | 訓練前 heldout 準確率 | 訓練後 |
| --- | --- | --- |
| 1：印出的文字「包含」答案就算對 | 0% | 100% |
| 2：印出的文字要「差不多就是」答案；印出的內容也算成本 | 0% | 0% |

版本 1 是 reward hacking：10 步之內每個答案都變成 `print(context)`，把整段文字印出來，答案自然就在裡面。在真正的 RLM 裡，這些輸出會回到根模型，所以這其實是最貴的做法。版本 2 補上這個漏洞後，模型在訓練中一題都沒答對過，同一題的 8 個答案 reward 永遠一樣，GRPO 沒有東西可以偏好，模型最後收斂成同一個 12 個 token 的回答。要往下做，需要給部分分數，或是從微調過的模型開始，而不是從原始模型開始。

跑版本 1 時有一個 REPL 行程卡住：模型寫的程式自己開了一個 Python 行程，結束 REPL 時那個子行程還留著。現在執行器在 Windows 上會把整個行程樹一起結束（`taskkill /T`），也加了測試。

## Sandbox（Phase 5）

模型寫的程式可以在兩種地方執行，用設定檔的 `executor.kind`（或評測腳本的 `--executor`）選。上層的 RLM 程式碼兩種都一樣。

- `local`：獨立的 Python 行程，環境變數只留最基本的（沒有任何憑證）。隔離程度低，適合開發。
- `docker`：同一個 worker 放進容器裡跑：沒有網路、唯讀檔案系統（另給 64 MB 的 `/tmp`）、記憶體 512 MB、1 顆 CPU、最多 128 個行程、拿掉所有 Linux capabilities、用非 root 使用者。每個容器都有名字，run 結束或程式超時時會用 `docker rm -f` 刪掉，因為只砍掉 docker client 的話，容器會繼續跑。

sandbox 裡的 `llm_query` 不會自己呼叫模型，而是把 prompt 傳回主程式，由主程式呼叫並檢查各種上限。所以就算 `context` 裡有文字騙模型印出環境變數，sandbox 裡也沒有金鑰或登入資訊可以外洩。

這台電腦的 Docker 是跑在 WSL 裡，所以設定檔寫 `docker_cmd: wsl.exe -e docker`；在 Linux 或 macOS 上改成 `docker`。Kubernetes 執行器目前只有介面（`executors/k8s.py` 裡有預計使用的 Pod 設定和擋掉所有對外連線的 NetworkPolicy）。

每一步程式都開新的 sandbox，還是整個 RLM run 共用一個？`scripts/bench_sandbox.py` 對 100K 字元的 context 跑 10 段程式：

| 執行器 | 每段都開新的 sandbox | 共用 sandbox，每段 | 共用 sandbox，啟動 |
| --- | --- | --- | --- |
| local | 0.11 秒 | 0.001 秒 | 0.10 秒 |
| docker | 1.44 秒 | 0.002 秒 | 0.89 秒 |

每段都開新容器，每次要多花約 1.4 秒，而且會丟掉 RLM 迴圈需要的 REPL 變數。所以每個 RLM run（包含深度 2 的每個子 RLM）各用一個 sandbox，run 裡的每一步共用。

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
configs/             YAML 設定檔
llm/                 client、後端（claude_cli、ollama、hf）、trace 紀錄、設定讀取
rlm/                 RLM 迴圈、根模型 prompt、程式碼區塊解析
executors/           REPL sandbox：local.py、docker.py、k8s.py（只有介面）、_worker.py
evals/               任務產生器、評論池建立、評測腳本、彙整和圖表
skills/              技能庫：軌跡、蒸餾、embedding、技能庫本身（data/ 存技能庫）
training/            SFT 資料、QLoRA 訓練、GRPO 腳本（runs/ 不進 git）
tools/trace_viewer/  把 trace 印成樹狀圖
scripts/             後端煙霧測試、sandbox 測速、GPU 階段腳本
docs/                Phase 2 的圖
tests/               單元測試
traces/              JSONL 紀錄（不進 git）
```

## 參考資料

- [Recursive Language Models（arXiv 2512.24601）](https://arxiv.org/abs/2512.24601)、[程式碼](https://github.com/alexzhang13/rlm)
- [SkillRL（arXiv 2602.08234）](https://arxiv.org/abs/2602.08234)、[程式碼](https://github.com/aiming-lab/SkillRL)
