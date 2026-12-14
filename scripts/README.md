# scripts/ 說明

本資料夾只收 run09（現行正式 run：H180、M10、v8、`finite_depth_stokes`，方法 B coastB 後處理）會用到的腳本，依用途分資料夾。全部在 SERVER（.203）上執行，輸入與成果資料都不在交接版內。程式碼根目錄的寫法與環境變數見根目錄 `README.md` 的 3.3–3.6。

## 一、資料夾總表

| 資料夾 | 用途 |
|---|---|
| `run09/` | 正式執行鏈：環境與檢查函式、範本、母體與計畫、native-run → 後處理 → 補充出圖 |
| `inputs/` | 輸入準備：run09 的前置產物（OCM 缺口重建 patch、模型岸界、龜山島錨點、等深線） |
| `postprocess_coastB/` | 方法 B（回溯途中首次抵達海岸即視為來源）後處理與結果表 |
| `figures/` | 現行報告圖重繪，依圖種再分 5 個子資料夾 |

## 二、執行順序

1. **輸入準備**（`inputs/`）：`build_ocm_reconstruction.py` 產生 OCM 缺口 patch；`build_reviewed_native_coast.py` 建模型岸界；`derive_guishan_anchor.py` 推導龜山島海上錨點；`export_isobaths.py` 匯出等深線 GeoJSON（`run_formal_v8.sh` 會呼叫它）。
2. **run09 正式執行**（`run09/`）：`prep_v8.sh --check` → `prep_v8.sh population` → `prep_v8.sh plan` → `run_formal_v8.sh --check` → `run_formal_v8.sh`（結尾自動呼叫 `post_run09.sh`）。
3. **方法 B 後處理**（`postprocess_coastB/`）：`run_coastB.sh post` → `run_coastB_figs.sh tables|fraction|fp|polar`。
4. **報告圖**（`figures/`）：見第四節。

輸出資料夾已存在時各腳本一律中止，不覆蓋。

## 三、每支腳本

### run09/
- `v8_env.sh`：共用環境與檢查函式，只能被 source（`W=$HOME/Workspace`、`LBT_CODE` 等）；不單獨執行。
- `prep_v8.sh`：`--check | population | plan`，輸入準備三階段。
- `make_template_v8.py`：由 v7 範本做文字替換產生 v8 範本（`--check`、`--output`）；由 `prep_v8.sh` 呼叫。
- `check_run09_data_roots.py`：資料根與母體檢查（子命令 `roots`、`population`）；由 `v8_env.sh`、`prep_v8.sh`、`run_formal_v8.sh` 呼叫。
- `verify_population_v8.py`：母體核對（`--population`、`--identity-table`、`--output`）；由 `prep_v8.sh plan` 呼叫。
- `check_identity_table_v7.py`：身分表逐粒子沉降速度均衡檢查；由 `prep_v8.sh`、`run_formal_v8.sh` 呼叫。
- `run_formal_v8.sh`：`--check` 或正式開跑（native-run → native-postprocess → native-figures → `post_run09.sh`）。
- `post_run09.sh`：補充出圖 `polar | fraction | arrival`（不給參數＝全部）。

### inputs/
- `build_ocm_reconstruction.py`、`build_reviewed_native_coast.py`、`derive_guishan_anchor.py`、`export_isobaths.py`：皆為 `python <檔名> --help` 可查參數的獨立腳本。

### postprocess_coastB/
- `run_coastB.sh`：`post`（後處理 → `postprocess-coastB/`）或 `smoke`（小規模冒煙）。
- `run_coastB_figs.sh`：`tables | fraction | fp | polar`；`facts`、`traj` 兩步所需腳本未收入，執行時直接中止並提示。
- `coastB_tables.py`：`python coastB_tables.py <postprocess-coastB> <新輸出目錄>`，產生結果表。

### figures/
- `flow_domain_receptors/`：`make_343_figs_run09.py`（流場範圍與受體抽樣圖）、`fig_audit.py`（圖資料指紋與文字稽核，被前者 import）。
- `arrival/`：`stage1.py`（序列快取）、`arrival_check.py`（驗證計算）、`arrival_figs.py`（繪圖）、`run_figs.py`（入口）。
- `trajectory_footprint/`：`render_fs8.py`（`traj|fp|traj_old|fp_old`）、`run_fs8_figs.sh`（`fraction|fp|traj|polar|cmp`）、`run_traj_v37.sh`（水平軌跡總覽，五地點一次畫完）。
- `domain_fraction/`：`domain_fraction_figure.py`（仍在追蹤比例，由 `post_run09.sh`、`run_coastB_figs.sh` 呼叫）、`render_B4.py`（報告版 B4）。
- `segprob/`：`wp75_common.py`（資料準備）、`wp75_make.py`（單地點全部圖）、`run_v3.py`（五地點分段機率圖與統計表）；`combined/`：`run_combined.sh`（邊界＋海岸合併版入口）、`cp_run.py`／`cp_lib.py`（合併圖）、`fp_run.py`／`fp_lib.py`／`fp_lib2.py`／`fp_lib4.py`（整頁版多面板）。

## 四、報告圖對應

| 報告圖 | 資料夾 | 入口 |
|---|---|---|
| 流場範圍與受體抽樣圖 | `figures/flow_domain_receptors/` | `python make_343_figs_run09.py ...` |
| 到達時間驗證圖 | `figures/arrival/` | `python run_figs.py <地點,...> <新目錄>`（需先有 `stage1.py` 的快取） |
| 水平軌跡總覽 | `figures/trajectory_footprint/` | `bash run_traj_v37.sh <新目錄>` |
| 條件式來源足跡 | `figures/trajectory_footprint/` | `bash run_fs8_figs.sh fp` |
| 仍在追蹤比例 | `figures/domain_fraction/` | `python render_B4.py <postprocess-coastB> <新目錄>` |
| 來源分段機率圖 | `figures/segprob/combined/` | `bash run_combined.sh <輸出根目錄> all` |
| 方法 B 結果表 | `postprocess_coastB/` | `bash run_coastB_figs.sh tables` |

完整指令與輸入見根目錄 `README.md` 3.4。

## 五、注意事項

- 所有腳本都在 .203 執行；本機沒有成果資料。`v8_env.sh` 要求 `$CODE` 是乾淨的 git clone。
- 路徑寫死 `~/Workspace/...`（`lbt-repo`、`lbt-repo-wp63`、`lbt-repo-wp72`、`lbt-runs/run09-h180-m10-v8`、`lbt-inputs/...`、`lbt-local-data-*`），未修改。
- 可覆寫的環境變數：`LBT_CODE`（程式碼根）、`LBT_PY`（`run_traj_v37.sh`、`run_combined.sh` 的 Python）、`LBT_WORKSPACE`、`LBT_CODE_SRC`（`figures/arrival/`）、`LBT_B`、`LBT_V8ROOT`、`LBT_TEMPLATE`、`LBT_WORKERS`、`LBT_MIN_FREE_GB` 等，列在各腳本檔頭與根目錄 `README.md` 3.5。
- 腳本內以 `$CODE/scripts/...` 呼叫其他腳本，路徑已改為本結構；若 SERVER 上的程式碼根仍是舊目錄結構，請對照下表，或整份換成本交接版的 `scripts/`。
- 未收入：`prep_m10_probe.py`、`run09_progress.sh`（只在 SERVER `lbt-runs/tools/`）、`run_coastB_figs.sh` 的 `facts`／`traj` 所需腳本、與前版逐項比對的包裝與舊版部署腳本。

## 六、舊 → 新路徑對照

| 舊路徑（SERVER 上的舊目錄） | 新路徑 |
|---|---|
| `wp63_deploy/{v8_env.sh,prep_v8.sh,make_template_v8.py,run_formal_v8.sh,post_run09.sh,check_run09_data_roots.py,verify_population_v8.py}` | `run09/` |
| `wp54_deploy/check_identity_table_v7.py` | `run09/check_identity_table_v7.py` |
| `build_ocm_reconstruction.py`、`build_reviewed_native_coast.py`、`derive_guishan_anchor.py`、`export_isobaths.py` | `inputs/` |
| `wp72_deploy/` | `postprocess_coastB/` |
| `wp74_343/{make_343_figs_run09.py,fig_audit.py}` | `figures/flow_domain_receptors/` |
| `wp61/` | `figures/arrival/` |
| `wp73_deploy/` | `figures/trajectory_footprint/` |
| `domain_fraction_B4/render_B4.py`、`wp63_deploy/domain_fraction_figure.py` | `figures/domain_fraction/` |
| `wp75_segprob/`（含 `combined/`） | `figures/segprob/`（含 `combined/`） |
