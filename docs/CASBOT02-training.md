# CASBOT02 训练

从仓库根目录运行。先按主 README 安装依赖，设置 `PYTHON` 为该环境的 Python，设置 `SUPERMIMIC_ROOT` 为保存 CASBOT02 动作数据的目录。

```bash
export PYTHON="$PWD/.venv/bin/python"
export SUPERMIMIC_ROOT="$HOME/Desktop/SuperMimic-Reproduced"
bash scripts/train_casbot02_bones.sh --prepare-only
bash scripts/train_casbot02_bones.sh logs/casbot02_bones_cpu9_x1_yellow
```

训练脚本使用 4,096 个仿真环境和 CPU 动作库，物理频率 200 Hz，策略频率 50 Hz。每个控制步的动作时延从 0、5、10 ms 中采样，回合首步立即执行。默认训练 12,000 轮。在新目录从零训练 100,000 轮可运行：

```bash
bash scripts/train_casbot02_bones.sh logs/casbot02_bones_cpu9_x1_yellow_100k --iterations 100000
```

## 准备动作

需要自行准备已重定向、采样为 50 Hz 的 CASBOT02 数据。冻结清单选中 126,090 条 BONES，另加 X1 和 YELLOW，共 126,092 条动作、46,111,007 帧。训练缓存由脚本生成，已有匹配缓存可直接复用。

- BONES 首选 `$SUPERMIMIC_ROOT/data/npz/bones_seed_casbot02_3mm_shared_npz`。完整旧版库可放在同级 `bones_seed_casbot02_3mm`。如果共享库缺片，可把对应 NPZ 放在本仓库的 `data/casbot02_bones_cpu9_shared_fallback`，或从同级完整旧版库补齐。
- X1 使用 `$SUPERMIMIC_ROOT/data/npz/lafan1_casbot02_codex/X1_1000HZ.npz`。这个文件的实际采样率是 50 Hz。
- YELLOW 使用 `$SUPERMIMIC_ROOT/data/npz/casbot02_band/YELLOW双键盘版_100hz.npz`。脚本自动补齐四个根节点字段、校验哈希并入库。如当前工作区有配套部署目录，脚本也可直接使用其中相同的已转换文件。

准备完成后，库位于 `data/casbot02_bones_cpu9_tracking_x1_yellow`。用下列命令核对清单与 YELLOW：

```bash
cd data/casbot02_bones_cpu9_tracking_x1_yellow
echo 'ab8d7a4bd8b438c3c4d088312da1795dcb174d52ed13c30c484d678fd3b52d9b  manifest.csv' | sha256sum -c -
echo '48c2b415b9c3fc6a2af2def2cdf65949f90bfc99799a96a5d76049cd00a10899  supplements/YELLOW双键盘版_100hz.npz' | sha256sum -c -
```
