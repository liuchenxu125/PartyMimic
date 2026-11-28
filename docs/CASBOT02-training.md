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

## SuperMimic 兼容训练

训练沿用 PartyMimic 的世界模型和优化流程。兼容模式使用复现版的 10 帧观测历史、10 个未来参考帧，以及 NPZ 保存的关节和根节点速度。策略按复现版的布局和固定倍率处理输入。目标角使用默认关节角加缩放后的策略动作，MuJoCo 每 5 ms 求一次位置 PD 并施加逐关节力矩上限。动作时延为 0、5 或 10 ms，每个环境在回合开始时抽取一次。

从零训练 12,000 轮，使用同一份 BONES + X1 + YELLOW 清单、4,096 个环境和 CPU 动作库：

```bash
bash scripts/train_casbot02_bones.sh --supermimic logs/casbot02_bones_x1_yellow_sm_12000 \
  --iterations 12000
```

要关闭接触奖励，并把质心扰动从骨盆 `base_link` 移到躯干 `waist_yaw_link`，使用独立日志目录：

```bash
bash scripts/train_casbot02_bones.sh --supermimic logs/casbot02_sm_12000_contact0_torso \
  --iterations 12000 --contact_reward 0 --com_body waist_yaw_link
```

省略 `--com_body` 时保留骨盆质心扰动。接触奖励开启时，当前 CASBOT02 默认中点为 6.48 cm。权重设为 0 会同时关闭接触匹配和支撑脚防滑两项奖励。续训使用同一控制模式和质心连杆生成的 `last.pt`。
