# Lagrangian Ensemble Backtracking（LBT）交接版

本資料夾是 `Lagrangian-Ensemble-Backtracking` 的交接版：核心程式、SERVER 執行鏈、現行報告圖的繪圖腳本、BayTrace v4.7.2、架構地圖與測試。本機沒有成果資料；正式執行與全部輸入、成果只在 SERVER（.203）上，本機只能跑測試與讀程式。

## 一、專案說明

### 1.1 做什麼

以中央氣象署海洋數值模式（CWA OCM）的三維海流、NWW3 波浪衍生的 Stokes 漂流、向下沉降與次網格擴散為外力，針對五個研究地點的海漂與海底廢棄物，從受體（到達地點與到達時間）往過去做三維 Lagrangian 系集逆向追蹤，得到**條件式來源足跡**（亦稱相對來源權重）。

- 質點推進用 BayTrace v4.7.2 原版 CPU 核心（Numba 批次化），本專案負責情境、受體、強迫場橋接、沉底與沉降速度抽樣、事件判定、聚合、後處理與成圖。
- 逆向系集的結果只能稱「條件式來源足跡」「相對來源權重」；未建立先驗、概似與觀測驗證前，不得稱為絕對來源機率或因果歸因。
- 正式流程只讀已驗收產品：OCM-Data-Preprocessing 的 `ocm_native`（schema 3）與 NWW-Data-Preprocessing 的 `nww3_analysis`（schema 1），不回讀 raw NetCDF 或 transfer archive。兩者路徑以環境變數 `OCM_NATIVE_ROOT`、`NWW_ANALYSIS_ROOT` 傳入，本專案從不寫入。

### 1.2 研究地點

| 順序（報告） | `study_site_id` | 名稱（設定檔） | 分析區 `analysis_region_id` | 流場區域 `flow_domain_id` |
|---|---|---|---|---|
| 1 | `guishan` | 龜山島西側（報告稱龜山島） | A | `northeast_taiwan_common_cache_v3` |
| 2 | `gongliao` | 貢寮 | A | 同上 |
| 3 | `hsinchu` | 新竹外海（報告稱新竹） | B | `hsinchu_cache_v3` |
| 4 | `nanwan` | 南灣 | C | `houwan_nmmba_cache_v3` |
| 5 | `lienchiang` | 連江 | D | `lienchiang_common_cache_v3` |

- 設定檔 `study_sites` 的排列是 gongliao、guishan、hsinchu、nanwan、lienchiang；`run_combined.sh` 的 `all` 與報告圖依上表順序。
- 每地點 5 個水平受體位置（以錨點為圓心、半徑 10 km 內，方位 × 距離等面積拉丁方格分層抽樣；龜山島西 3 東 2）× 每位置 4 個深度，共 20 種到達地點；龜山島錨點為吸附後的海上點（121.939148, 24.850326），南灣錨點由設定覆寫為（120.770675, 21.92041）。

### 1.3 十類沉降速度情境

十類海廢代理物件（`scenarios.BASELINE_BEHAVIORS`）各有 10 個候選沉降速度，逐粒子均衡抽樣（`class_candidates_balanced`，每候選各 1/10 粒子）。速度由 `data/settling_velocity_derivation/derive.py`（只用標準函式庫的力平衡推導）產生 `results.csv`，`tests/test_scenarios.py` 會核對程式內建值與該表一致。

| 表 1 次序 | `material_id` | 類別 | 代表速度（m/s，向下為負） |
|---|---|---|---|
| 1 | `oca_nonrecyclable_flexible_sheet` | 不可回收塑膠 | -0.0114 |
| 2 | `oca_wastepaper_folded_fiber` | 廢紙 | -0.0406 |
| 3 | `oca_styrofoam_porous_fragment` | 保麗龍 | -0.0482 |
| 4 | `oca_fishinggear_open_mesh_bundle` | 廢漁網漁具 | -0.0504 |
| 5 | `oca_pet_waterfilled_bottle` | 寶特瓶 | -0.0712 |
| 6 | `oca_wood_waterlogged_elongated` | 竹木 | -0.0885 |
| 7 | `oca_other_recyclable_irregular_fragment` | 可回收塑膠 | -0.0959 |
| 8 | `oca_aluminum_crushed_cylinder` | 鋁罐 | -0.108 |
| 9 | `oca_steel_rigid_cylinder` | 鐵罐 | -0.257 |
| 10 | `oca_glass_bottle_or_fragment` | 玻璃瓶 | -0.48 |

`data/settling_velocity_derivation/` 只附推導程式、結果表與兩份說明；其引用的文獻 PDF 與尺寸文獻整理未附。

### 1.4 現行正式 run09

| 項目 | 內容 |
|---|---|
| 回溯上限 | H180（180 天；輸入支援窗 270 天 = 180 + 最長沉底年齡 90 天） |
| 系集 | M = 10（每地點每類 10,000 顆，共 500,000 顆） |
| 母體 | v8（`horizon-suite-create --backtrack-days 180`），含沉底「壞時刻」排除與 OCM 日檔接縫跳動排除 |
| 回溯模式 | `full_horizon_from_deposition`（從沉底時刻起完整回溯 H 天） |
| 物理案例 | `finite_depth_stokes`（有限水深 Stokes 漂流；案例 registry 另有 `no_stokes`） |
| 擴散 | 水平 Smagorinsky、垂直常數 Kz = 3e-4 m²/s、均勻亂數，Visser 修正關閉（`v8_env.sh` 每次啟動前核對） |
| 後處理 | 方法 B（`--coast-arrival`）：回溯途中首次抵達海岸即視為找到來源，輸出 `postprocess-coastB/` |
| 執行處 | 只在 SERVER .203 |

### 1.5 資料契約與用語規則

- 缺值、陸地、乾點、域外、海底以下、時間缺口與數值失敗必須用不同狀態保存，不得以零值替代；未登錄的跨月、跨網格、跨缺口外插一律禁止，已知缺口只能由版本化重建方法處理並保存 provenance，不得以最近值或零值補齊。
- 所有物理計算在公尺制運算座標進行，經緯度只作資料交換與圖面顯示；確定性平流（RK4）與隨機擴散分開驗證，隨機位移不得插入 RK4 stage；先有純 NumPy 參考核心，Numba 版須在明定誤差內一致。
- 每個正式 run 必須保存完整設定、輸入 manifest、Git commit、dirty flag、seed、輸出 checksum、QC 與資源使用資訊；正式管線一律由 CLI 重建，不以 Notebook 為唯一實作。
- 註解與 docstring 用繁體中文白話說明資料是什麼、為何這樣做；專有名詞第一次出現寫成中文全名加括號原名；改行為、參數或回傳值時同步更新 docstring 與本 README。
- 大型資料、軌跡、server 路徑、密碼與 token 不入版控。

### 1.6 BayTrace 與上游

- `BayTrace/Baytech_BayTrace_v4.7.2/` 是原版（CPU + GPU，作者標示 wchihome / Baytech），經 `baytrace_native_cpu.py` 載入其 Numba CPU kernel；本專案不修改其內容。資料夾內只有各檔頭與 `VERSION.txt` 的作者標示，沒有 LICENSE 或授權條款檔，使用與再散布範圍請向 Baytech 確認。操作訓練與理論 PDF、驗證包、tar.gz 未附。
- 測試與執行以 `LBT_BAYTRACE_ROOT` 指向 BayTrace 根目錄；未設定時測試預設用本資料夾 `BayTrace/Baytech_BayTrace_v4.7.2`。SERVER 上為 `~/Workspace/lbt-runs/baytrace-v4.7.2`（`v8_env.sh` 寫死）。

## 二、架構

### 2.1 目錄樹

```
Lagrangian-Ensemble-Backtracking_handoff/
├── README.md  pyproject.toml  uv.lock  .python-version  .gitignore
├── src/lagrangian_backtracking/        核心套件（83 個頂層模組；native_runner/ 39 個）
├── tests/                              163 個 test_*.py，另有輔助檔 wp38_fixture.py、baytrace_scalar_reference.py、fixtures/wp51_real_ocm_gap_shape.json
├── configs/
│   ├── lagrangian_backtracking.example.yaml
│   ├── lagrangian_backtracking.formal_h30_h60_h90_m10.yaml
│   └── upstream/ocm_flow_domains_lbt_a_v4.json
├── data/settling_velocity_derivation/  derive.py  results.csv  scenario_parameters.md  README.md
├── docs/
│   ├── data/native_figures_formal_output_policy_v1.json     （測試讀取）
│   ├── source_code_architecture_map.html                    互動式模組關係圖
│   └── figures/                                             single_particle_backtracking_flow.png  source_code_module_relationship.png
├── BayTrace/Baytech_BayTrace_v4.7.2/   原版（baytrace/、main.py、manual/、examples/、scripts/）
└── scripts/                            依用途分資料夾（run09/ inputs/ postprocess_coastB/ figures/），說明見 scripts/README.md（2.4）
    ├── README.md
    ├── run09/                          正式執行鏈：v8_env.sh prep_v8.sh make_template_v8.py run_formal_v8.sh post_run09.sh check_run09_data_roots.py verify_population_v8.py check_identity_table_v7.py
    ├── inputs/                         輸入準備：build_ocm_reconstruction.py build_reviewed_native_coast.py derive_guishan_anchor.py export_isobaths.py
    ├── postprocess_coastB/             方法 B 後處理：run_coastB.sh run_coastB_figs.sh coastB_tables.py
    └── figures/                        現行報告圖：flow_domain_receptors/ arrival/ trajectory_footprint/ domain_fraction/ segprob/（含 combined/）
```

### 2.2 `src/lagrangian_backtracking/` 模組分群

| 分群 | 模組 | 說明 |
|---|---|---|
| 設定與情境 | `config`、`scenarios`、`manifests`、`models`、`geometry`、`boundaries`、`gap_policy` | YAML 契約與正式發布閘門、十類 × 五地點情境、公尺制投影與邊界穿越判定 |
| 輸入衍生 | `input_derivation`、`input_horizon`、`horizon_suite`、`arrival_times`、`receptors`、`receptor_stratified`、`bed_residence`、`bad_hour_rule`、`seam_jumps`、`deposition_labels`、`deposition_label_arrivals`、`time_axis` | 到達時刻挑選、受體抽樣、沉底時間、壞時刻與接縫排除、多 horizon 母體 |
| 強迫場與物理 | `forcing`、`forcing_window`、`mesh`、`stokes`、`diffusion`、`integrators`、`advection`、`ocm_reconstruction`、`accelerated` | OCM／NWW3 讀取、有限水深 Stokes、擴散、RK4、OCM 缺口稀疏重建 |
| BayTrace 介接 | `baytrace_native_cpu`、`baytrace_batch_advection`、`baytrace_ocm_adapter`、`baytrace_wave_frame`、`native_coast` | 載入原版 njit kernel、OCM 時間列轉 frame、模型岸界首接觸 |
| 引擎與執行 | `engine`、`runner`、`production`、`batch_state`、`checkpoint`、`run_control`、`run_locking`、`run_validation`、`dynamic_execution`、`parallel_execution`、`runtime`、`preflight`、`provenance`、`outputs` | 參考引擎、分塊執行、checkpoint、持久 worker、run workspace 與驗證 |
| 聚合 | `aggregation`、`aggregate_*`、`event_aggregation`、`streaming_aggregation`、`source_pathway_release` | 事件與來源足跡統計、aggregate release 的固定拓撲與讀寫驗證 |
| 報告層 | `report_*`（spec、records、statistics、render、release、style、font 等） | 報告統計與可重現 renderer 基礎；現行報告圖主要由 `native_runner` 出圖 |
| pilot 校準 | `pilot_calibration`、`pilot_config`、`pilot_selection`、`pilot_matrix_validation` | OCM 真資料 pilot 的校準證據與設定 |
| 入口 | `cli`（`lbt` 與 12 個單一用途 console script）、`__init__` | 見 3.2 |

`docs/source_code_architecture_map.html` 的 `engineering_window`、`pilot_preview`、`report_bootstrap` 三個節點對應的原始碼不在交接版（節點保留，畫面顯示「交接版未附此原始碼」）。

### 2.3 `native_runner/`（現行正式管線）

| 子模組 | 重點 |
|---|---|
| `backward_driver`、`hour_major`、`hour_major_provider`、`orchestrator` | 單批逆向驅動；小時主軸分段排程（run09 固定用 `hour_major_provider:make_hour_major_resource_provider`）；工作單元切分與持久 worker 動態佇列 |
| `forcing_bridge`、`grid_bridge`、`wave_bridge`、`stokes_batch`、`smagorinsky_batch`、`substep_numba`、`settling_kernels`、`settling_sampling` | ocm_native／nww3_analysis 轉 BayTrace 批次輸入、有限水深 Stokes、Smagorinsky 擴散、子步融合、逐粒子沉降速度抽樣 |
| `particle_input`、`production_wiring`、`resources`、`physics_case`、`backtrack_horizon`、`bed_no_deposition_case`、`gap_fill`、`horizon_derivation` | 粒子身分表、已核定設定接成流場區域資源、案例與回溯模式、長缺口填補、由 H180 截斷推導較短 horizon |
| `postprocess`、`coast_arrival`、`footprint`、`bathymetry` | 離開紀錄、通量、停留時數密度（條件式來源足跡）、方法 B 海岸抵達、等深線 |
| `figures`、`domain_fraction`、`segprob`、`segprob_annot`、`segprob_figures`、`arc_by_group*`、`polar_source*`、`polar_expected*`、`map_axes`、`report_style`、`display_names` | 成圖：水平軌跡總覽、足跡、仍在追蹤比例、來源分段機率、沿邊界曲線、圓形來源方位圖；`report_style` 固定 6.27 吋畫布、8 pt、Noto Sans CJK TC |

### 2.4 `scripts/` 分組

各資料夾與每支腳本的用途、執行順序、舊→新路徑對照見 [`scripts/README.md`](scripts/README.md)。

| 分組 | 檔案 | 用途 |
|---|---|---|
| `run09/` | `v8_env.sh`、`prep_v8.sh`、`make_template_v8.py`、`run_formal_v8.sh`、`post_run09.sh`、`check_run09_data_roots.py`、`verify_population_v8.py`、`check_identity_table_v7.py` | 環境與檢查函式、範本、母體與計畫、正式 native-run → 後處理 → 補充出圖 |
| `inputs/` | `build_ocm_reconstruction.py`、`build_reviewed_native_coast.py`、`derive_guishan_anchor.py`、`export_isobaths.py` | OCM 缺口重建 patch、模型岸界、龜山島海上錨點、等深線 GeoJSON |
| `postprocess_coastB/` | `run_coastB.sh`、`run_coastB_figs.sh`、`coastB_tables.py` | `postprocess-coastB/` 與結果表、圖 |
| `figures/` | `flow_domain_receptors/`、`arrival/`、`trajectory_footprint/`、`domain_fraction/`、`segprob/` | 現行報告圖，見 3.4 |

交接版只收和 run09 有關的腳本；舊版部署與通用五步入口、前版逐項比對包裝與已淘汰腳本未附。`figures/domain_fraction/render_B4.py` 取自原專案 git HEAD（工作區已刪除），其餘為工作區現況。

### 2.5 資料流程

1. **上游唯讀產品**：`ocm_native`（含 `ocm_surface`）、`nww3_analysis`、OCM 缺口重建 patch（`build_ocm_reconstruction.py` 產生，`OCM_RECONSTRUCTION_ROOT`）、海岸線 `coastline-taiwan.geojson`。
2. **輸入推導**：`make_template_v8.py` 產生範本 → `lbt horizon-suite-create --backtrack-days 180` 建母體（common-input、release-configs）→ 身分表（M = 10）與 `lbt native-plan` 計畫檔。
3. **native 逆向追蹤**：`lbt native-run`（小時主軸分段、持久 worker、checkpoint）。
4. **後處理**：`lbt native-postprocess`（含邊界分段與停留時數足跡）→ `postprocess/`；再以 `--coast-arrival --footprint-grid-km 1.0` 重跑 → `postprocess-coastB/departures.parquet`（報告資料源）。
5. **圖與表**：`native-figures`、`native-polar-source` 與 3.4 的各腳本，全部寫入新目錄、不覆蓋既有輸出。

### 2.6 設定與圖

- `configs/lagrangian_backtracking.example.yaml`：設定範例與欄位說明；`...formal_h30_h60_h90_m10.yaml`：H30／H60／H90、M = 10 共同輸入設定（run09 範本由 `make_template_v8.py` 對 SERVER 上的 v7 範本做文字替換產生）；`configs/upstream/ocm_flow_domains_lbt_a_v4.json`：上游 OCM 流場區域定義（schema 3）。
- 架構圖：`docs/source_code_architecture_map.html`（瀏覽器開啟；模組節點、import 與流程連線）、`docs/figures/source_code_module_relationship.png`、`docs/figures/single_particle_backtracking_flow.png`。

## 三、執行用法

### 3.1 安裝與測試

需要 `uv` 與 Python 3.12（`.python-version`；`requires-python >= 3.11`）。Numba 首次執行會編譯，建議指定快取目錄。

```bash
uv sync --frozen --group dev --python 3.12
export NUMBA_CACHE_DIR=/tmp/lbt-numba MPLCONFIGDIR=/tmp/lbt-mpl PYTHONDONTWRITEBYTECODE=1
ulimit -n 65536                                   # 見下方「環境差異」
export LBT_BAYTRACE_ROOT=$PWD/BayTrace/Baytech_BayTrace_v4.7.2   # 可省略，預設即此路徑
uv run pytest -q -p no:cacheprovider tests/test_scenarios.py      # 先跑單檔；全套件較久
```

- 全套件 164 個測試檔含 Numba 編譯與圖形測試，單次執行可能超過數十分鐘，建議逐檔或分批跑；`test_footprint_figures.py`、`test_input_derivation.py`、`test_native_figures.py` 各約 1 至 3 分鐘。
- 與 BayTrace 路徑相關的測試（`test_baytrace_batch_advection`、`test_baytrace_ocm_adapter`、`test_baytrace_runtime`、`test_native_coast`）讀 `LBT_BAYTRACE_ROOT`，未設定時用 `tests/` 上一層的 `BayTrace/Baytech_BayTrace_v4.7.2`。
- 交接前驗證結果（Linux aarch64、Python 3.12.16、4 GB 記憶體、4 核；逐檔執行）：收集 4,357 項，4,352 項通過、1 項 skip（`test_aggregate_release_public_writer.py` 的 macOS 專屬路徑別名測試，此平台沒有 `/var` lexical alias）、4 項失敗（皆為下列環境差異）、0 項 error。
- **環境差異（不是程式錯誤）**：
  - `test_dynamic_execution.py` 有 3 個測試在可用記憶體低於 30 GiB 的機器上會失敗（`_MIN_MEM_AVAILABLE_BYTES` 安全閘門先觸發）。
  - 檔案描述符上限預設 1024 時，`test_input_derivation.py` 會因 `Too many open files` 失敗；`ulimit -n 65536` 後全數通過。
  - `test_native_hour_major_provider.py::test_native_run_completes_all_original_units_and_writes_manifest` 要求專案是 Git repo（需取得 commit）；解壓後先 `git init && git add -A && git commit` 才會通過。
  - 圖形測試與出圖需要 Noto Sans CJK TC 字型（`report_font.py` 解析、`report_style` 閘門檢查）；缺字型時報告版出圖會被拒絕。

### 3.2 命令列

`pyproject.toml` 的 13 個 console script 都支援 `--help`：`lbt`（總入口，44 個子命令）與 `lbt-config-check`、`lbt-preflight`、`lbt-inputs-build`、`lbt-inputs-validate`、`lbt-release-config-create`、`lbt-release-config-validate`、`lbt-synthetic-smoke`、`lbt-validate-shard`、`lbt-code-provenance`、`lbt-validate-run`、`lbt-benchmark-report`、`lbt-pilot-matrix-validate`。

| 類別 | `lbt` 子命令 |
|---|---|
| 設定與輸入 | `config-check`、`preflight`、`inputs-build`、`inputs-validate`、`release-config-create`、`release-config-validate`、`horizon-suite-create`、`horizon-suite-resume`、`horizon-suite-validate`、`behavior-manifest` |
| pilot 與驗證 | `pilot-calibrate`、`pilot-calibrate-validate`、`pilot-calibration-build`、`pilot-calibration-validate`、`pilot-config-create`、`pilot-config-validate`、`pilot-matrix-validate`、`synthetic-smoke`、`validate-shard`、`code-provenance`、`validate-run`、`benchmark-report` |
| 參考引擎 run | `run-create`、`run-shard`、`run-worker`、`run-formal-parallel`、`run-reconcile` |
| 聚合與報告 | `aggregate-spec-create`、`aggregate-build`、`aggregate-validate`、`report-spec-create`、`report-validate`、`source-pathway-build`、`source-pathway-validate` |
| native 正式管線 | `native-preflight`、`native-gap-fill`、`native-plan`、`native-run`、`native-status`、`native-postprocess`、`native-derive-horizon`、`native-figures`、`native-arc-by-group`、`native-polar-source` |

不需真資料的 synthetic smoke（只驗 CLI、引擎、輸出入與 checksum，不是科學結果）：

```bash
P=$(mktemp -d)
uv run lbt synthetic-smoke --output "$P/synthetic-smoke-v1" && uv run lbt validate-shard "$P/synthetic-smoke-v1"
```

### 3.3 SERVER 部署與 run09 正式執行

SERVER 上所有腳本以 `W=$HOME/Workspace` 為根，目錄配置固定（見 3.6）。

1. **run09（H180、M10、v8、`finite_depth_stokes`）**，在 SERVER 上由 `scripts/run09/` 依序執行（輸出目錄已存在即中止，不覆蓋）：
   ```bash
   bash scripts/run09/prep_v8.sh --check        # 唯讀檢查前置條件
   bash scripts/run09/prep_v8.sh population     # 範本 + 母體（horizon-suite-create --backtrack-days 180）
   bash scripts/run09/prep_v8.sh plan           # M=10 身分表、母體核對、native-plan
   bash scripts/run09/run_formal_v8.sh --check  # 檢查並估 worker 數（記憶體條件）
   bash scripts/run09/run_formal_v8.sh          # native-run → native-postprocess → native-figures（full／none）→ post_run09.sh
   bash scripts/run09/post_run09.sh polar fraction arrival   # 補充出圖，可單獨重跑某一步
   bash scripts/postprocess_coastB/run_coastB.sh post        # 方法 B 後處理 → postprocess-coastB/（smoke 為小規模冒煙）
   bash scripts/postprocess_coastB/run_coastB_figs.sh tables|fraction|fp|polar
   ```
   `run_coastB_figs.sh` 的 `facts`（報告數字計算）、`traj` 兩步所需腳本未收入交接版，執行時直接中止並提示（`traj` 請改用 `scripts/figures/trajectory_footprint/run_traj_v37.sh`，見 3.4）。程式碼部署到 SERVER 的方式（git bundle／clone）交接版不附腳本。
2. 輸出位置：`$B=$W/lbt-runs/run09-h180-m10-v8`，案例目錄 `$B/finite_depth_stokes/`（`results/`、`checkpoints/`、`postprocess/`、`postprocess-coastB/`、`figures*/`、`logs/`）；母體在 `$W/lbt-inputs/formal/v8-run09/20261019_final-sites_h180_common_m10_v8`（`common-input/{arrival,domain,receptor}.json`、`release-configs/release-180d-full_horizon_from_deposition.yaml`）。

### 3.4 現行報告圖重繪

輸入全部在 SERVER。以下 `RUN=$HOME/Workspace/lbt-runs/run09-h180-m10-v8/finite_depth_stokes`、`POP=$HOME/Workspace/lbt-inputs/formal/v8-run09/20261019_final-sites_h180_common_m10_v8`、`<repo>` 為 SERVER 上的程式碼根。所有腳本只讀成果、不啟動粒子追蹤，輸出目錄必須是新的；使用 SERVER 環境的 Python（`$HOME/Workspace/lbt-repo/.venv/bin/python`，`run_traj_v37.sh`、`run_combined.sh` 可用 `LBT_PY` 指定），並以 `PYTHONPATH=<repo>/src` 讓 `lagrangian_backtracking` 取自該程式碼。

| 報告圖 | 指令 | 輸入 |
|---|---|---|
| 流場範圍與受體抽樣圖 | `python scripts/figures/flow_domain_receptors/make_343_figs_run09.py --coastline ~/Workspace/lbt-inputs/coastline-taiwan.geojson --domain-json $POP/common-input/domain.json --receptor-json $POP/common-input/receptor.json --release-config $POP/release-configs/release-180d-full_horizon_from_deposition.yaml --radius-km 10 --out-prefix 343_run09v5 --dpi 600 --out-dir <新目錄>` | `POP/common-input/{domain,receptor}.json`、release config、海岸線 |
| 到達時間驗證圖 | `LBT_WORKSPACE=$HOME/Workspace LBT_CODE_SRC=<repo>/src LBT_ARRIVAL_POP=$POP LBT_ARRIVAL_DATA=$RUN/../arrival-check/data LBT_ARRIVAL_PAIRED=0 LBT_FIGS_NOTEXT_ONLY=1 LBT_FIGS_KINDS=overview LBT_FIGS_VARIANTS=S python scripts/figures/arrival/run_figs.py gongliao,guishan,hsinchu,lienchiang,nanwan <新目錄>` | `RUN/../arrival-check/data`（序列快取；缺時先跑 `post_run09.sh arrival`，其 `stage1.py` 步驟會建立）、`POP` 的 arrival manifest |
| 水平軌跡總覽 | `bash scripts/figures/trajectory_footprint/run_traj_v37.sh $RUN/figures-notext-traj-v37` | `RUN/postprocess-coastB`、`RUN/../isobaths.geojson`、release config |
| 條件式來源足跡（停留時數密度） | `bash scripts/figures/trajectory_footprint/run_fs8_figs.sh fp`（`fraction`、`traj`、`polar` 為同批 fs8 版面的其他圖） | `RUN/postprocess-coastB`、`RUN/../isobaths.geojson` |
| 仍在追蹤比例 | `python scripts/figures/domain_fraction/render_B4.py $RUN/postprocess-coastB <新目錄> --rect 0.68,0.58,0.24,0.36` | `RUN/postprocess-coastB/departures.parquet` |
| 來源分段機率圖 | `bash scripts/figures/segprob/combined/run_combined.sh $RUN/figures-segprob-v37 all`（或單一地點；圖種 `all season tide class`） | `RUN/postprocess-coastB`、`RUN/../isobaths.geojson`、`POP` release config |

- **仍在追蹤比例**：十類曲線（表 1 次序、Okabe-Ito 改編色盤、各類不同虛線型、線寬 1.0 pt），右上 0–20 天放大小圖，90、180 天紅色虛線；每地點輸出 `<新目錄>/<site>/domain_fraction_vs_backtrack_time.{png,svg}` 與 `record_domain_fraction_vs_backtrack_time.json`（含小圖與曲線、圖例、刻度標籤的碰撞檢查）。以 `xb` 模式寫檔，同名檔存在會報錯。`--rect` 為小圖位置（左、下、寬、高，主圖座標軸比例），上列值對應報告採用的 0.24 × 0.36、位置 0.68／0.58；省略時用腳本預設值；`--sites` 可指定地點。
- **來源分段機率圖**：產出 `<地點>/combined_{all,season_B,tide_B,class_B}.png` 與 manifest；地點資料夾已存在時 `all` 略過、單一地點中止；`--legacy`（置於最前）只供與舊版比對。
- 方法 B 結果表：`python scripts/postprocess_coastB/coastB_tables.py $RUN/postprocess-coastB <新輸出目錄>`（`run_coastB_figs.sh tables` 已包裝）。

### 3.5 常用環境變數

| 變數 | 用途 |
|---|---|
| `OCM_NATIVE_ROOT`、`NWW_ANALYSIS_ROOT`、`OCM_SURFACE_ROOT`、`OCM_RECONSTRUCTION_ROOT` | 上游唯讀產品與重建 patch 根目錄 |
| `LBT_BAYTRACE_ROOT` | BayTrace 根目錄（測試預設用 repo 內附版） |
| `NUMBA_CACHE_DIR`、`LBT_CHECKSUM_CACHE_DIR`、`MPLCONFIGDIR` | 快取目錄（SERVER 放本機磁碟，不放 NFS） |
| `LBT_NATIVE_CONFIG`、`LBT_NATIVE_IDENTITY_TABLE`、`LBT_NATIVE_PLAN`、`LBT_NATIVE_EXPERIMENT_CASE` | 設定、身分表、計畫與案例（預設案例 `finite_depth_stokes`） |
| `LBT_CODE`、`LBT_B`、`LBT_V8ROOT`、`LBT_TEMPLATE`、`LBT_APRIME_OCM`、`LBT_APRIME_NWW` | `v8_env.sh` 可覆寫的程式碼與資料位置 |
| `LBT_WORKERS`、`LBT_MIN_FREE_GB`、`LBT_PURGE_CHECKPOINTS`、`LBT_POLAR_DPI`、`LBT_POLAR_WORKERS`、`LBT_FRACTION_DPI` | run09 腳本的 worker、磁碟下限與出圖參數 |
| `LBT_CHECKSUM_CACHE_DIR_OVERRIDE`、`LBT_NUMBA_CACHE_DIR_OVERRIDE`、`LBT_SKIP_DATA_ROOT_CHECK` | 只供小規模試跑；正式執行不得設定 |
| `LBT_PY` | `run_traj_v37.sh`、`run_combined.sh` 的 Python 路徑 |
| `LBT_WORKSPACE`、`LBT_CODE_SRC`、`LBT_ARRIVAL_POP`、`LBT_ARRIVAL_DATA`、`LBT_ARRIVAL_PAIRED`、`LBT_STAGE1_*`、`LBT_FIGS_*` | `figures/arrival/` 到達時間驗證圖 |

### 3.6 限制與注意事項

- 本機沒有任何成果資料；3.3、3.4 的指令只能在 SERVER 上跑。`v8_env.sh` 等腳本檢查 `$CODE` 是乾淨的 git clone 且含指定 commit，沒有 git 歷史的交接版不能直接當 SERVER 程式碼根。
- 腳本未附、只存在 SERVER `~/Workspace/lbt-runs/tools/` 的檔案：`prep_m10_probe.py`（`prep_v8.sh plan` 呼叫，建立 M = 10 身分表）、`run09_progress.sh`。
- **寫死的 SERVER 路徑（.203 目錄配置，未修改）**：
  - `run09/v8_env.sh`：`W=$HOME/Workspace`；`lbt-repo`（`PY`、`LBT` 指向 `lbt-repo/.venv/bin/`，不可由環境變數覆寫）、`lbt-repo-wp63`（`LBT_CODE` 預設）、`lbt-runs/run09-h180-m10-v8`、`lbt-inputs/formal/v8-run09`、`lbt-inputs/coastline-taiwan.geojson`、`lbt-local-data-v6`、`-v6-full`、`-v7-full`、`-v7-surface-fix202511-12`、`lbt-runs/baytrace-v4.7.2`、`lbt-runs/tools`、`lbt-runs/checksum-cache-v8`、`lbt-runs/numba-cache-v8`。
  - `postprocess_coastB/run_coastB*.sh`：`LBT_CODE` 預設 `~/Workspace/lbt-repo-wp72`；`coastB_tables.py` 寫死海岸線 `~/Workspace/lbt-inputs/coastline-taiwan.geojson`。
  - `figures/trajectory_footprint/render_fs8.py`、`figures/segprob/wp75_common.py`：以 `Path.home()/Workspace/...` 寫死 run09 目錄、母體 release config 與海岸線（可改 `HOME` 環境變數導向別處）；`run_fs8_figs.sh`：`LBT_CODE` 預設 `~/Workspace/lbt-repo-wp63`。
  - `figures/arrival/*.py`：`LBT_WORKSPACE`、`LBT_CODE_SRC` 未設時預設 `/home/mustlab/Workspace/...`（`lbt-repo-wp61`、`lbt-wp61`）。
- 出圖字型：報告圖要求 Noto Sans CJK TC，缺字型時 `report_style` 閘門會拒絕出圖。
- 沒附：成果資料、文獻 PDF、BayTrace 驗證包與操作 PDF、舊版文件與已淘汰腳本；`docs/data/native_figures_formal_output_policy_v1.json` 內 `rules_document_path` 指向的規則文件未附。
