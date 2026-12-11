# 環境建置教學（Windows + VS Code + NVIDIA GPU）

從一台乾淨的電腦開始，一步一步建好能用 GPU 訓練深度學習模型（PyTorch / YOLO）的環境，最後把專案從 GitHub 抓下來執行。

> **關於 `project`**：本文件是通用版，凡是需要專案名稱或網址的地方，都用 `project` 代替。使用前請把它換成你自己的專案，例如：
>
> - 專案資料夾名稱：`project` → 你的專案名稱
> - 專案網址：`https://github.com/你的帳號/project.git` → 你的 GitHub 專案網址

## 目錄

1. [開始前確認](#1-開始前確認)
2. [安裝 Python](#2-安裝-python)
3. [安裝 VS Code](#3-安裝-vs-code)
4. [安裝 Git](#4-安裝-git)
5. [從 GitHub Clone 專案](#5-從-github-clone-專案)
6. [建立虛擬環境](#6-建立虛擬環境)
7. [NVIDIA 驅動與 CUDA](#7-nvidia-驅動與-cuda)
8. [安裝 PyTorch（CUDA 版）](#8-安裝-pytorchcuda-版)
9. [安裝其他套件](#9-安裝其他套件)
10. [驗證 GPU 是否可用](#10-驗證-gpu-是否可用)
11. [資料集與程式執行](#11-資料集與程式執行)
12. [日常 Git 操作](#12-日常-git-操作)
13. [常見問題](#13-常見問題)
14. [附錄：需要準備的圖片清單](#14-附錄需要準備的圖片清單)

---

## 1. 開始前確認

- 作業系統：Windows 10 / 11（64 位元）
- 顯示卡：NVIDIA GPU（沒有的話也能用 CPU 跑，只是訓練會慢很多）
- 硬碟空間：至少 10 GB（PyTorch 約 2～3 GB，加上資料集與訓練結果）
- 網路：安裝與第一次訓練（可能會自動下載預訓練模型）都需要連網

---

## 2. 安裝 Python

1. 開啟 <https://www.python.org/downloads/>，點 **Download Python**。版本請以 [PyTorch 官網](https://pytorch.org/get-started/locally/) 支援的範圍為準（本教學以 3.12 為例）。

   ![Python 下載頁面](images/01-python-download.png)

2. 執行安裝程式，**第一個畫面最下方務必勾選 `Add python.exe to PATH`**，再按 **Install Now**。

   ![安裝時勾選 Add python.exe to PATH](images/02-python-add-path.png)

3. 安裝完成後，**重新開啟**終端機（PowerShell 或命令提示字元），輸入：

   ```
   python --version
   ```

   看到版本號（例如 `Python 3.12.x`）就成功了。

   ![確認 Python 版本](images/03-python-version.png)

> 如果輸入 `python` 沒有任何輸出，或跳出 Microsoft Store，請看 [常見問題 Q1](#q1-python-指令沒有反應或跳出-microsoft-store)。
> 如果電腦上裝了多個 Python，請看 [Q3](#q3-明明裝了套件卻-no-module-named-xxx)。

---

## 3. 安裝 VS Code

1. 開啟 <https://code.visualstudio.com/>，下載 Windows 版並安裝。

   ![VS Code 下載頁面](images/04-vscode-download.png)

2. 安裝時建議勾選「**加入 PATH**」與「**將 Code 註冊為支援的檔案類型編輯器**」，之後可以在終端機用 `code .` 開啟資料夾。
3. 開啟 VS Code，按 `Ctrl+Shift+X` 開啟擴充功能，搜尋並安裝：
   - **Python**（Microsoft）
   - **Jupyter**（Microsoft，要執行 `.ipynb` 才需要）

   ![安裝 Python 與 Jupyter 擴充功能](images/05-vscode-extensions.png)

---

## 4. 安裝 Git

1. 開啟 <https://git-scm.com/download/win>，下載 64-bit 安裝程式。

   ![Git 下載頁面](images/06-git-download.png)

2. 安裝過程中所有選項保持預設，一路按 **Next** 到 **Install** 即可。
3. 安裝完成後，**重新開啟**終端機，確認安裝成功：

   ```
   git --version
   ```

4. 設定你的名字與 Email（只需做一次，之後 commit 會用到）：

   ```
   git config --global user.name "你的名字"
   git config --global user.email "你的Email@example.com"
   ```

   ![確認 Git 版本與設定](images/07-git-version.png)

---

## 5. 從 GitHub Clone 專案

### 方法 A：用終端機（推薦）

1. 先決定專案要放在哪裡（例如 `C:\js`），並切換過去（資料夾不存在就先建立）：

   ```
   mkdir C:\js
   cd C:\js
   ```

2. 執行 clone：

   ```
   git clone https://github.com/你的帳號/project.git
   ```

   完成後會出現 `C:\js\project` 資料夾。

   ![git clone 成功畫面](images/08-git-clone-terminal.png)

3. 用 VS Code 開啟這個資料夾：

   ```
   cd project
   code .
   ```

   或在 VS Code 選單 **File → Open Folder**，選擇 `project`。

   ![用 VS Code 開啟 project 資料夾](images/09-vscode-open-folder.png)

### 方法 B：直接在 VS Code 裡 Clone

1. 按 `Ctrl+Shift+P`，輸入並選擇 **Git: Clone**。
2. 貼上 `https://github.com/你的帳號/project.git`，選擇要存放的位置，完成後按提示開啟即可。

> 如果出現 `404` 或要求登入，代表專案可能是私人的，需要用有權限的 GitHub 帳號登入（會跳出瀏覽器視窗授權）。

---

## 6. 建立虛擬環境

虛擬環境可以讓這個專案的套件獨立存放，不會影響其他專案，也不會被電腦上其他 Python 搞混，建議建立。以下指令都在 `project` 資料夾的 VS Code 終端機（`` Ctrl+` ``）裡執行。

1. 建立環境（會產生 `.venv` 資料夾）：

   ```
   python -m venv .venv
   ```

2. 啟用環境：

   ```
   .venv\Scripts\activate
   ```

   成功後，終端機最前面會出現 `(.venv)`。

   ![虛擬環境啟用成功](images/10-venv-activated.png)

   > 如果 PowerShell 出現「執行原則」錯誤，先執行一次：
   > `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`，再重新啟用。

3. 讓 VS Code 使用這個環境：按 `Ctrl+Shift+P`，選 **Python: Select Interpreter**，選擇路徑含 `.venv` 的那一項。若使用 notebook，右上角的 kernel 也要選同一個環境。

   ![選擇 Python Interpreter](images/11-select-interpreter.png)

4. 升級 pip：

   ```
   python -m pip install --upgrade pip
   ```

建議在專案根目錄建立 `.gitignore`，避免把環境與訓練結果上傳到 GitHub：

```
.venv/
__pycache__/
runs/
```

---

## 7. NVIDIA 驅動與 CUDA

**重點：不需要另外安裝 CUDA Toolkit。** 用 `pip` 安裝的 PyTorch 已經內含所需的 CUDA 執行環境，你只需要有**夠新的 NVIDIA 驅動程式**。

1. 在終端機輸入：

   ```
   nvidia-smi
   ```

2. 輸出表格右上角會有 **CUDA Version**（例如 `12.8`），這是你的驅動最高支援的 CUDA 版本。安裝 PyTorch 時要選**小於或等於**這個版本的 CUDA。

   ![nvidia-smi 輸出，標出 CUDA Version](images/12-nvidia-smi.png)

3. 如果指令找不到，或 CUDA 版本太舊，請更新驅動：到 <https://www.nvidia.com/drivers>，選擇你的顯示卡型號下載安裝，或使用 NVIDIA App 更新，完成後重新開機。

---

## 8. 安裝 PyTorch（CUDA 版）

這一步最容易出錯：**一定要先裝 PyTorch，再裝其他深度學習套件（例如 ultralytics）**，否則可能裝成只能用 CPU 的版本。

1. 開啟 <https://pytorch.org/get-started/locally/>。
2. 依序選擇：**Stable** → **Windows** → **Pip** → **Python** → **CUDA（選不超過 nvidia-smi 顯示的版本）**。
3. 複製網頁最下方產生的安裝指令，貼到已啟用 `(.venv)` 的終端機執行。

   ![PyTorch 官網選擇器](images/13-pytorch-selector.png)

指令格式大致如下（**版本號請以官網為準**）：

```
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

下載約 2～3 GB，請耐心等待。想中途取消，按 `Ctrl+C` 即可（連按兩三次），之後重新執行同一行指令就會繼續。

---

## 9. 安裝其他套件

如果專案裡有 `requirements.txt`，先裝它：

```
pip install -r requirements.txt
```

沒有的話，依專案需求手動安裝，例如 YOLO 影像分類常用的：

```
pip install ultralytics matplotlib pillow
```

若要在 VS Code 執行 `.ipynb`，再加裝：

```
pip install ipykernel
```

---

## 10. 驗證 GPU 是否可用

```
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

看到 `True` 就代表成功，版本號結尾會是 `+cu128` 之類（代表 CUDA 版）。想看顯卡名稱，可再執行：

```
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

![GPU 驗證成功畫面](images/14-cuda-check.png)

| 輸出結果 | 可能原因與處理 |
| --- | --- |
| `False`，版本號結尾是 `+cpu` | 裝到 CPU 版 PyTorch。先 `pip uninstall torch torchvision`，再用官網指令重新安裝。 |
| `False`，版本號結尾是 `+cuXXX` | 驅動太舊或沒裝好。更新 NVIDIA 驅動並重新開機。 |
| `ModuleNotFoundError: No module named 'torch'` | 還沒安裝 PyTorch、沒有啟用 `(.venv)`，或裝到別的 Python，見 [Q3](#q3-明明裝了套件卻-no-module-named-xxx)。 |
| 完全沒有輸出 | `python` 指到 Microsoft Store 假捷徑，見 [Q1](#q1-python-指令沒有反應或跳出-microsoft-store)。 |

---

## 11. 資料集與程式執行

專案資料夾結構會依專案而不同，以下以常見的影像分類為例（請依你的專案調整）：

```
project/
├── main.py                 # 主程式（檔名依專案而定）
└── data/
    ├── train/類別名稱/圖片   # 訓練資料
    ├── val/類別名稱/圖片     # 驗證資料
    └── test/                # （選用）測試圖片
```

![專案資料夾結構](images/15-folder-structure.png)

> - 資料集很大時通常不會放進 GitHub，如果 clone 下來沒有資料，請依專案說明另外取得並放到對應位置。
> - YOLO 分類只認 `val`（或 `validation`）資料夾，如果資料集提供的是 `valid`，請改名為 `val`。

### 執行

在已啟用 `(.venv)` 的終端機，位於 `project` 資料夾內執行：

```
python main.py
```

- 第一次執行可能會自動下載預訓練模型，需要網路。
- 訓練結果通常存放在 `runs/` 底下，最佳權重為 `weights/best.pt`。

![執行結果範例](images/16-run-result.png)

---

## 12. 日常 Git 操作

```
git pull                      # 下載遠端最新內容
git status                    # 查看哪些檔案有變更
git add .                     # 加入所有變更
git commit -m "說明這次改了什麼"
git push                      # 上傳到 GitHub
```

> 第一次 `git push` 會跳出瀏覽器視窗要求登入 GitHub，授權一次之後就不用再登入。

---

## 13. 常見問題

### Q1. `python` 指令沒有反應，或跳出 Microsoft Store

Windows 的「應用程式執行別名」會攔截 `python`。

1. 到 **設定 → 應用程式 → 進階應用程式設定 → 應用程式執行別名**。
2. 關閉 `python.exe` 與 `python3.exe` 兩個項目。
3. 重新開啟終端機，再試一次 `python --version`。

也可以改用 `py` 指令（例如 `py --version`、`py -m pip install ...`）。

### Q2. `pip` 不是內部或外部命令

改用 `python -m pip install ...`。

### Q3. 明明裝了套件，卻 `No module named 'xxx'`

電腦上同時裝了多個 Python 時，`pip` 可能把套件裝到另一個 Python，跟你執行的 `python` 不是同一個。

1. 查看有哪些 Python：`py -0p`，以及目前 `python` 是哪一個：`python -c "import sys; print(sys.executable)"`。
2. 之後一律用 `python -m pip install ...` 安裝，才會裝進同一個 Python。
3. 想指定版本時用 `py -3.12 -m pip install ...`（版本號換成你要的）。
4. 最根本的做法是使用[虛擬環境](#6-建立虛擬環境)，並在 VS Code 用 **Python: Select Interpreter** 選到 `.venv`。

### Q4. VS Code 找不到剛安裝的套件

多半是 Interpreter 或 kernel 選錯了。重新執行 **Python: Select Interpreter** 選 `.venv`，notebook 則在右上角選同一個 kernel。

### Q5. 找不到資料集（`FileNotFoundError` / `does not exist`）

- 如果程式用「終端機目前所在的資料夾」當基準（`Path.cwd()`），終端機位置不同就會找錯，請先 `cd` 到專案資料夾再執行。
- 更穩的寫法是用程式檔案自己的位置當基準：`BASE_DIR = Path(__file__).resolve().parent`。
- 確認資料夾名稱與大小寫完全一致，並且有 `train` 與 `val`。

### Q6. 訓練時出現 DataLoader / multiprocessing 錯誤

Windows 上執行 `.py` 時，訓練程式必須放在 `if __name__ == "__main__":` 裡面。自己改寫程式時請注意。

### Q7. 顯示 CUDA out of memory

把 `batch` 調小（例如 16 或 8），或把影像大小 `imgsz` 調小。

### Q8. `git clone` 失敗

- 確認網路與網址正確。
- 出現 `404` 或要求登入，代表專案可能是私人的，需要有權限的帳號。

### Q9. 如何中斷正在執行的安裝或訓練

在終端機按 `Ctrl+C`（沒反應就多按幾次），或按終端機右上角的垃圾桶圖示關掉它，再開新的終端機。

---

## 14. 附錄：需要準備的圖片清單

請在專案根目錄建立 `images/` 資料夾，把截圖依下列檔名存放（PNG 格式）。

| 檔名 | 對應步驟 | 要截什麼 |
| --- | --- | --- |
| `01-python-download.png` | 2. 安裝 Python | python.org 下載頁，要看得到 Download 按鈕 |
| `02-python-add-path.png` | 2. 安裝 Python | 安裝程式第一個畫面，`Add python.exe to PATH` 已勾選 |
| `03-python-version.png` | 2. 安裝 Python | 終端機執行 `python --version` 的結果 |
| `04-vscode-download.png` | 3. 安裝 VS Code | VS Code 官網下載頁 |
| `05-vscode-extensions.png` | 3. 安裝 VS Code | 擴充功能面板，顯示 Python 與 Jupyter 已安裝 |
| `06-git-download.png` | 4. 安裝 Git | git-scm.com 的 Windows 下載頁 |
| `07-git-version.png` | 4. 安裝 Git | 終端機執行 `git --version` 與 `git config` 的結果 |
| `08-git-clone-terminal.png` | 5. Clone 專案 | 終端機執行 `git clone` 成功的畫面 |
| `09-vscode-open-folder.png` | 5. Clone 專案 | VS Code 開啟 `project`，左側檔案總管可見專案內容 |
| `10-venv-activated.png` | 6. 虛擬環境 | 終端機最前面出現 `(.venv)` |
| `11-select-interpreter.png` | 6. 虛擬環境 | Select Interpreter 選單，已選擇 `.venv` 那一項 |
| `12-nvidia-smi.png` | 7. 驅動與 CUDA | `nvidia-smi` 輸出，圈出右上角的 CUDA Version |
| `13-pytorch-selector.png` | 8. 安裝 PyTorch | pytorch.org 選擇器，選好 Windows / Pip / CUDA，並顯示產生的指令 |
| `14-cuda-check.png` | 10. 驗證 GPU | 執行驗證指令後顯示 `True`（與版本號） |
| `15-folder-structure.png` | 11. 資料集 | 檔案總管顯示專案內的資料夾結構（含 `train`、`val` 等） |
| `16-run-result.png` | 11. 程式執行 | 程式執行結果，例如預測網格圖或終端機輸出的準確率 |

**截圖小技巧**

- 按 `Win + Shift + S` 可以框選區域截圖，貼到小畫家或相簿後另存成 PNG。
- 截圖前確認沒有露出個人資訊（例如 Email、帳號、不想公開的路徑）。
- 圖片寬度建議不超過 1200 像素，避免檔案太大。
