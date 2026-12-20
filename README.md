# Information Flow Analysis Between the S&P 500 and SPDR Gold Shares | S&P 500 与黄金 ETF 的信息传递

[English](#english) | [简体中文](#简体中文) | [繁體中文](#繁體中文)

## English

### Research question

How much same-session dependence do daily S&P 500 Index (SPX) and SPDR Gold Shares (GLD) returns exhibit? Does either series' previous return add information about the other's next return after conditioning on the target's own history? The study examines these questions in 2018–2019 and 2020–2021.

The input covers **2,666 paired price dates** from January 2, 2015 through August 14, 2025. The two study windows contain **501** and **505** valid paired log returns, yielding **499** and **504** transfer-entropy tuples per direction. SPX is an equity index, and GLD serves as a proxy for gold exposure. [Data source and sample construction](docs/data.md)

### Methods

Python aligns prices to an XNYS session calendar and computes log returns from consecutive sessions. JPype connects Python to JIDT's KSG-1 estimators. Same-session mutual information measures statistical dependence. Bidirectional transfer entropy uses conditional mutual information with one previous return from each series. Each primary test uses 1,000 surrogate permutations, with Holm adjustment across the six tests at a family-wise threshold of 0.05. [Estimator and test settings](docs/methodology.md)

![Research workflow. Align daily SPX and GLD prices to XNYS sessions and calculate log returns. Estimate same-session mutual information and bidirectional transfer entropy, run 1,000 permutations per test, and apply Holm adjustment across six tests.](assets/research-workflow.png)

### Historical findings

**None of the six primary tests reached significance after Holm adjustment.** Same-session MI in 2018–2019 had the smallest raw *p*-value (0.023976), which rose to 0.143856 after adjustment. Differences between directions and between periods remain descriptive. [Six-test historical table](results/historical_primary.csv)

![Historical raw and Holm-adjusted p-values for six SPX–GLD tests, with a 0.05 reference line](assets/primary-p-values.png)

The permutation screen can disrupt serial dependence and, for transfer entropy, the relationship between the source and target histories. The result applies to the study windows and estimator settings. A causal interpretation would require a different research design.

### Run the analysis

The Python workflow takes a local copy of the financial dataset and a separately supplied JIDT JAR. It writes fresh analysis outputs for comparison with the archived historical results. See the environment, input contract and commands in the [run guide](docs/data.md).

A full local run with the recorded inputs matched all six historical result rows and all 12,000 permutation and circular-shift estimates exactly. All 13 automated tests passed with JIDT enabled. [Reproduction details](docs/data.md#verified-reproduction)

## 简体中文

### 研究问题

标普 500 指数（SPX）与 SPDR Gold Shares（GLD）的日收益率在同一交易日有多强的统计依赖？在给定目标序列自身历史后，另一序列上一交易日的收益率能否为目标的下一期收益率提供额外信息？研究分别考察 2018–2019 年和 2020–2021 年。

输入数据覆盖 2015 年 1 月 2 日至 2025 年 8 月 14 日，共 **2,666 个配对价格日期**。两个研究时段分别有 **501** 和 **505** 个有效配对对数收益率，每个方向分别形成 **499** 和 **504** 个转移熵观测元组。SPX 为股票指数，GLD 用作黄金敞口的代理。 [数据来源与样本构建](docs/data.md)

### 分析方法

使用 Python 按 XNYS 交易日历对齐价格，并以相邻交易日的价格计算对数收益率。通过 JPype 调用 JIDT 的 KSG-1 估计器。同日互信息衡量统计依赖。双向转移熵采用条件互信息，分别使用两个序列前一期的收益率。每项主检验使用 1,000 次替代样本置换，对六项检验统一执行 Holm 校正，家族显著性水平为 0.05。 [估计器与检验设置](docs/methodology.md)

### 历史研究结果

**六项主检验经 Holm 校正后均未达到统计显著性。** 2018–2019 年同日互信息的原始 *p* 值最低，为 0.023976，校正后为 0.143856。方向差异与时段差异仅作描述。 [六项历史结果](results/historical_primary.csv) · [原始与校正后 p 值图](assets/primary-p-values.png)

置换筛查可能破坏序列自身的时间依赖。对转移熵而言，置换还可能破坏来源历史与目标历史之间的关联。结论适用于本次研究时段和估计器设置。因果解释需要采用不同的研究设计。

### 运行分析

Python 工作流使用本地金融数据文件和另行提供的 JIDT JAR，生成可与存档历史结果比较的分析输出。 [环境、输入格式与运行命令](docs/data.md)

使用记录中的输入完整重跑后，六项历史结果和 12,000 个随机置换及循环移位估计值全部一致。启用 JIDT 后，13 项自动化测试全部通过。 [复现记录](docs/data.md#verified-reproduction)

## 繁體中文

### 研究問題

標普 500 指數（SPX）與 SPDR Gold Shares（GLD）的日報酬率在同一交易日有多強的統計相依？在給定目標序列自身歷史後，另一序列上一交易日的報酬率是否能為目標的下一期報酬率提供額外資訊？研究分別檢視 2018–2019 年與 2020–2021 年。

輸入資料涵蓋 2015 年 1 月 2 日至 2025 年 8 月 14 日，共 **2,666 個配對價格日期**。兩個研究時段分別有 **501** 與 **505** 筆有效配對對數報酬率，每個方向分別形成 **499** 與 **504** 組轉移熵觀測值。SPX 為股票指數，GLD 用來代表黃金曝險。 [資料來源與樣本建構](docs/data.md)

### 分析方法

使用 Python 依 XNYS 交易日曆對齊價格，並以相鄰交易日的價格計算對數報酬率。透過 JPype 呼叫 JIDT 的 KSG-1 估計器。同日互資訊衡量統計相依。雙向轉移熵採用條件互資訊，分別使用兩個序列前一期的報酬率。每項主要檢定使用 1,000 次替代樣本置換，並對六項檢定統一執行 Holm 校正，家族顯著水準為 0.05。 [估計器與檢定設定](docs/methodology.md)

### 歷史研究結果

**六項主要檢定經 Holm 校正後均未達統計顯著。** 2018–2019 年同日互資訊的原始 *p* 值最低，為 0.023976，校正後為 0.143856。方向差異與時段差異僅作描述。 [六項歷史結果](results/historical_primary.csv) · [原始與校正後 p 值圖](assets/primary-p-values.png)

置換篩檢可能破壞序列自身的時間相依。對轉移熵而言，置換還可能破壞來源歷史與目標歷史之間的關聯。結論適用於本次研究時段與估計器設定。因果解釋需要採用不同的研究設計。

### 執行分析

Python 工作流程使用本機金融資料檔案和另外提供的 JIDT JAR，產生可與存檔歷史結果比較的分析輸出。 [環境、輸入格式及執行指令](docs/data.md)

使用紀錄中的輸入完整重跑後，六項歷史結果與 12,000 筆隨機置換及循環位移估計值完全一致。啟用 JIDT 後，13 項自動化測試全數通過。 [重現紀錄](docs/data.md#verified-reproduction)
