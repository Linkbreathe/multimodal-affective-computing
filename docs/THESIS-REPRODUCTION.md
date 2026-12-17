# 毕业论文实验复现

适用于《Toward Adaptive VR for Relaxation: Exploring Multimodal Sensing and Response Estimation》2026-10-26 的 92 页 PDF。命令从仓库根目录执行，使用 `python -m` 和已安装的 `mac` 包，或在 WSL 先执行 `export PYTHONPATH="$PWD/src:$PWD"`。输入取自本地授权副本。所有新输出都留在 Git 忽略的 `artifacts/thesis/<run>/` 下。输出含参与者级数据和本地路径，请勿上传或强制暂存。

## 实验边界

| 论文位置 | 代码与输出 |
| --- | --- |
| 图 5.1、表 5.2、C.1 | `analysis/thesis/rq1_subjective_analysis.py` 计算 15 × 9 组主观评分，拟合 REML 随机截距模型，按主效应、交互和单调感分组做 BH 校正。输出在 `rq1/`。 |
| 表 5.3、C.2 | 从 PDF 附录的人工编码核对每组独立贡献人数。此步骤不能独立复核访谈编码质量。 |
| 表 5.4、5.5、图 5.2 | `scripts/rq2_pipeline.py` 和 `analysis/thesis/{median_baselines,diagnostics}.py`。按条件平均三个种子，再按参与者等权汇总。训练组 7 人，验证和测试各 1 人。MAE 从归一化误差乘 6 转回原始评分单位。 |
| 表 5.6、C.3–C.5、图 C.1 | `scripts/run_rq2_{modality_ablation,single_modality}.py` 和 `analysis/thesis/full_five_vs_single_modality.py`。依次生成删模态、单模态、完整模型配对差、权重及逐人剔除敏感性。输出在 `combined/`、`diagnostics/` 和 `baselines/`。 |
| 表 5.7、图 5.3、C.6–C.7 | `analysis/thesis/run_*audit.py` 与独立的 `verify_*audit.py` 输出 `rq3/`。3 类表征 × 5 组来源 × 4 项任务，验证集选择正则化强度，排除无共同有效窗口的一次观测。`combined/stimulus_probe_results.csv` 只用于历史固定 C 视频诊断。 |
| 表 5.8–5.9、C.8–C.15 | `mac.analysis.participant_exploration` 从录制提取特征，`residuals.py` 按训练折调整目标或同时调整特征。至少 6 个有效条件，常量相关保留缺失，整数评分残差避免并列秩漂移。个人均值与偏移校正使用其他 8 个条件，只作回顾分析。 |

## 依赖和输入

下列是复核时的环境。GPU 为 RTX 5080，CUDA 12.8。复现精度对系统和库版本敏感。

- WSL 评测与冻结编码器使用 Python 3.11、PyTorch 2.10.0、NumPy 1.26.4、pandas 2.2.3、SciPy 1.15.2、scikit-learn 1.6.1、Matplotlib 3.10.1、pyxdf 1.16.8、Transformers 5.1.0、einops 0.8.2、OpenCV 4.11。比对论文需要 Poppler 的 `pdftotext`。
- 特征提取和时序训练使用 PyTorch 2.11.0、NumPy 2.4.6、pandas 2.3.3、SciPy 1.17.1、OpenCV 4.13。补充分析还使用 NeuroKit2 0.2.13、pyxdf 1.17.5。原版时序训练运行于原生 Windows。
- `SHARED` 包含锁定的 `contract/`、`windows_results/`，逐条比对还需要 `combined/combined_oof_predictions.csv`。`CACHE` 包含 `condition_embeddings.pt` 和五模态 `window_embeddings/`。
- `SOURCE` 指向保留 `artifacts/cross_project_alignment_2026-07-16/` 的本地工程。`eeg_eligible_ablation/contract/` 内需要 `condition_labels.csv`、`windows.csv` 和 `common_valid_window_masks.csv`，另需 `eeg_eligible_ablation/project_a/inputs/project_a_window_features_common.csv`。重提冻结嵌入另需 `alignment_contract/` 内的标签、窗口、共享掩码及 `project_a_window_features_masked.csv`。
- `LABELS` 指向问卷目录，`RAW` 指向录制目录，默认 `data/waterlilies`。`THESIS` 指向有 `chapters/` 和 `derived/` 的论文分析工程，供补充分析核对队列、折和标签。`FEATURES_PYTHON` 是生理分析解释器的绝对路径。仅回放补充分析时可用 `--feature-file` 传入既有 `participant_condition_features.csv` 代替 `--thesis-root`。
- 所有权重、缓存、对齐表与问卷均需另行保存在本机。只加载可信来源的模型文件。保留对齐表的来源校验，不能从裸 XDF 单独推导出全部冻结输入。

## 一次运行归档复现

先在本地设置上述环境变量和 `PDF`，再为每轮选新名称。旧输入作为只读来源。以下命令重建实验契约，复用归档的三个表征族，重拟合所有下游模型和探针，并重提参与者补充特征。

```bash
python -m analysis.thesis.reproduce --run replay-01 \
  --source-root "$SOURCE" --shared-root "$SHARED" --cache-root "$CACHE" \
  --raw-root "$RAW" --labels-root "$LABELS" --thesis-root "$THESIS" \
  --features-python "$FEATURES_PYTHON" --paper "$PDF"
```

`rebuilt/equivalence.json` 分别记录原契约和重建契约。4 份 CSV 要逐字节相同。JSON 只允许工程目录名和两个已审查版本的动态纹理模块摘要发生变化。原始契约 SHA-256 及所有输入清单仍按锁定值验证。不能把新哈希写回历史目录。

## 重提嵌入与跨系统重训

单一环境可在上面命令中增加 `--retrain` 重算动态纹理并拟合 135 个时序编码器。要重新执行冻结编码器，移除 `--cache-root`，改传 `--extract-embeddings --ecg-weights "$ECG" --eye-weights "$EYE"`。需本地缓存 REVE Large、REVE Positions、VideoMAEv2-Base 及 ECGFounder 单导联、InceptionTime 眼动权重。预训练权重保持冻结。重新提取与重新训练是两个独立选项。

如需按原实验拆分运行，先在 WSL 用特征环境执行下行。`prepare` 读取原始录制并生成带校验和的跨系统输入，`fit` 在同一检出目录下使用原生 Windows 的 CUDA 环境。

```bash
"$FEATURES_PYTHON" -m analysis.thesis.reproduce --run native-01 --stage prepare \
  --source-root "$SOURCE" --shared-root "$SHARED" --raw-root "$RAW" --labels-root "$LABELS"
```

```powershell
$root = (Get-Location).ProviderPath
$env:PYTHONPATH = "$root\src;$root"
python -m analysis.thesis.reproduce --run native-01 --stage fit --reference-texture "$env:SHARED\windows_results\cache\dynamic_texture_v1_window.csv"
```

Windows 的 $env:SHARED 应指向同一份归档的本机路径。上面的 `--reference-texture` 是显式的跨平台复现选项。程序先核查 545 个窗口的键、有效性和每个动态纹理描述符，最大绝对差须不超过 1e-12，才使用归档的小数值。原始重算结果保存在 `prepared/`，两份哈希和误差写入 `windows_results/cache/texture_check.json`。如要独立测量平台漂移，去掉这个参数。重建时使用 round-trip 精度读取 CSV。近零斜率和标准差的末位变化可能在标准化时被放大，即使描述符只差 1e-15 也可能改变探针结果。

在 WSL 评测环境中继续。复用归档表征的分阶段执行可以用 `--stage inputs` 取代 `prepare` 和 `fit`。已完成的训练目录拒绝混入新预测。

```bash
set -e
python -m analysis.thesis.reproduce --run native-01 --stage encoders \
  --source-root "$SOURCE" --raw-root "$RAW" --ecg-weights "$ECG" --eye-weights "$EYE"
python -m analysis.thesis.reproduce --run native-01 --stage verify-encoders \
  --shared-root "$SHARED" --cache-root artifacts/thesis/native-01/encoders --reference-cache "$CACHE"
for stage in rq1 rq2 ablation single diagnostics rq3 posthoc verify; do
  python -m analysis.thesis.reproduce --run native-01 --stage "$stage" \
    --source-root "$SOURCE" --shared-root "$SHARED" --cache-root artifacts/thesis/native-01/encoders \
    --raw-root "$RAW" --labels-root "$LABELS" --thesis-root "$THESIS" \
    --features-python "$FEATURES_PYTHON" --paper "$PDF"
done
```

## 验收

`verify-encoders` 将 5 份手工表征、135 份时序表征和冻结编码器窗口与条件级的 20 组向量及掩码逐一对齐。该独立检查要求逐元素相同。它在 `encoder_verification.json` 中记录差异。

查看每轮 `verification.json`。五个主模型的 2,430 条预测按模型、种子、目标、参与者和条件对齐，最大误差容限为 0.00001 个评分点。提供 PDF 后，核对固定版式中的表格、区间、计数和缺失标记，按印刷精度验收。更改 PDF 排版后需重新核对解析规则。任何已检查差异都会使验证阶段以非零状态结束，并保留计算结果。没有 PDF 时仅检查归档与审计，不声称通过论文逐表核对。

复核发现第 40 页两项心电中位数与本地重算值不一致。`posthoc/physiology.csv` 给出有效样本数和原尺度中位数。核对时保留该差异，未替换为正文数值。原始特征来自各自有效掩码，不能只取五模态共同有效的 80 次曝光。

```bash
python -m pytest -m 'not external and not integration and not slow'
MAC_ALIGNMENT_ROOT="$SOURCE" MAC_LABELS_ROOT="$LABELS" MAC_AUDIT_ROOT="$PWD/artifacts/thesis/replay-01/rq3" \
  python -m pytest tests/test_{data_contracts,eeg_eligible_ablation,project_a_eeg_eligible_ablation,representation_audit,source_group_audit}.py
```

## 独立的十秒实时模型

旧模型需要当前电极不提供的字段，兼容性检查会拒绝它。下面命令从已按 M2、TP9、TP10、M1 采集并采用双乳突平均参考的十秒窗口特征表训练本地模型。标签必须在 [0,1] 内。`PROFILE` 指向 Unity 导出的 `adaptive-control-v1.json`。在运行控制服务的同一平台生成配置，或通过 `MAC_UNITY_PROFILE` 指定本机路径。

```bash
python -m scripts.build_local_control_bundle --features "$WINDOW_FEATURES" --profile "$PROFILE" \
  --output artifacts/thesis/control-01
python -m mac.cli adaptive-model verify --bundle realtime_multimodal_window_v1 \
  --control-config artifacts/thesis/control-01/adaptive-control.local.yaml
```

启动脚本支持 `-ControlConfig`。离线预检只确认输入架构与模型匹配，不验证在线控制效果。论文按 70 秒条件评估，不能据此推断实时服务性能。
