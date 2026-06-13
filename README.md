
# Kaggle 信用違約預測 (Give Me Some Credit) 🚀

本專案為參與 Kaggle "Give Me Some Credit" 競賽之機器學習預測模型。目標為透過客戶的歷史財務與信用資料，預測其未來兩年內發生嚴重違約的機率。透過特徵工程與模型調參，最終在 Private Leaderboard 取得顯著的分數提升。

## 🛠️ 環境與套件版本 (Dependencies)

- Python 3.12.x
- pandas >= 2.0.0
- numpy >= 1.26.0
- scikit-learn >= 1.5.3
- lightgbm >= 4.0.0

*(可透過 `pip install -r requirements.txt` 快速建立環境)*

## 🧠 使用模型 (Model Selection)

本專案經歷了多種模型的迭代與測試：

1. **Baseline Model:** `RandomForestClassifier` (搭配 GridSearchCV 尋找基礎參數)
2. **Advanced Model:** `LightGBM` (處理不平衡資料與缺失值表現更佳，訓練速度大幅提升)
3. **Final Approach:** **LightGBM + 5-Fold Stratified Cross-Validation**
   - 採用 `StratifiedKFold` 確保每次切分的違約比例一致。
   - 透過 5 個模型集成 (Ensemble) 預測，有效降低 Overfitting to Public LB 的風險，大幅提升模型在未知資料上的泛化能力。

## 🔄 程式流程說明 (Workflow)

1. **資料前處理 (Data Preprocessing):**
   - 讀取訓練集與測試集，保留缺失值交由 LightGBM 原生演算法處理。
   - 剔除無預測價值的流水號 (`Unnamed: 0`)。
2. **特徵工程 (Feature Engineering):**
   - 針對遲繳紀錄相關欄位 (`30-59Days`, `60-89Days`, `90DaysLate`) 進行加總，衍生出 `TotalLateTimes` (總遲交次數) 特徵，強化模型對信用不良行為的辨識度。
3. **模型訓練與驗證 (Training & Validation):**
   - 設定低學習率 (`learning_rate=0.01`) 與高迭代次數 (`n_estimators=3000`)。
   - 搭配 Early Stopping 防止過擬合。
4. **結果產出 (Submission):**
   - 將 5-Fold 產生的預測機率取平均，輸出最終的 CSV 提交檔。

## 🏆 成果展示 (Results & Proof)

透過特徵工程與 K-Fold 交叉驗證的加持，模型在最終的 Private Score 取得了 **0.86814** 的成績。

![Kaggle Leaderboard Score](kaggle_score.png)

**本地端 5-Fold OOF (Out-of-Fold) 驗證分數:**

- CV Score: `0.86605`

![Local CV Score](vscode_score.png)
