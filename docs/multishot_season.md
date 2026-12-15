# 连续镜头生产

所有剧集都从仓库根目录执行 `tools/multishot/run_season.py`。配置文件只选择素材、场景、输出和运行环境。主入口依次按集和时间连续性分组，拼接原片，整段运行一次 SAM3 人物跟踪，测量身体，关联局部轨迹，处理裁切及进出画，验证证据，再执行本地渲染或导出。头部和边缘补检可以额外调用 SAM3。独立镜头只列入 singletons，截取片段不参与跨切点关联。

## 运行

在 Linux 上使用 Python 3.10 以上版本、FFmpeg、ffprobe、现有 SAM3 和 FlowHMR 环境以及 Blender。预设配置位于 `tools/multishot/configs`，包括 elr、frasier、seinfeld 和 himym。示例在仓库根目录运行。

```sh
unset MULTISHOT_OUTPUT MULTISHOT_EXPORT
python tools/multishot/run_season.py --config tools/multishot/configs/elr.json --plan
python tools/multishot/run_season.py --config tools/multishot/configs/frasier.json --plan
CUDA_VISIBLE_DEVICES=0 python tools/multishot/run_season.py --config tools/multishot/configs/frasier.json --group-index 375
```

先核对 plan.json。索引从 0 开始，仅对该计划有效。去掉 --group-index 可运行全部连续组。分片时设置 MULTISHOT_SHARDS 和从零开始的 MULTISHOT_SHARD。各分片重建计划并在锁内比对，禁止分片同时指定单组。运行失败返回非零状态，查看组目录 last_error.json。修复后重试同一命令。

## 添加剧集

复制一个配置并使用新的 output。路径默认相对仓库根，--root 可指定数据根目录，绝对路径保持不变。manifest 的 eligible 格式是完整镜头键到已核准包目录的映射。batch 格式从 clips 中选 status 为 completed 的 output_dir。clips 是按镜头键拼接的原始视频目录。scene 指向相机标定时的 blend 文件。exclude_episodes 为可选集号数组。旧版 Seinfeld 的 S09E17 排除规则只保留在它的配置中。可覆盖 sam_python、body_python、blender 路径。模型权重和外部依赖沿用各工具在 H100 上的安装约定。

## 导出与恢复

--export 将同一流程的验证结果打包到 dispatch。使用独立的输出目录区分本地和导出任务。农场每个配置使用单独的 root，将对应场景按原字节放到 base.blend。生产端和农场端必须部署同一版代码。旧 tar 缺少 tracking.json 和 association_input.json 时会被拒绝，须重新生产。

tracking.json 记录整段跟踪产物、输入和交付文件的校验信息。恢复时会复核场景、输入、关联证据和成片。计划或源数据有变动时选择新目录。每次未完成的尝试使用全新的临时目录。使用正常 Python 模式执行，禁止 -O。

校验能发现整段跟踪缺失、某镜头无人物证据、帧数不匹配、文件被替换等问题。镜头中的人物身份是否正确仍需单独复核。完整跟踪无法保证硬切后人物一定没有交换。审核台旧版 ID 修改建议依赖旧的局部轨迹，不能直接套到新轨迹上。

## 跨镜头身份复核

人物补检和轨迹修复结束后，统一入口通过 FlowHMR 的 Python 环境在 CPU 上运行 DINOv2 ViT-S/14 reg。配置项 identity_hub 默认指向数据根目录的 ../torch_cache/hub。此目录须具备本地 facebookresearch_dinov2_main 和 checkpoints/dinov2_vits14_reg4_pretrain.pth。权重必须匹配代码中的 SHA256。模型不可用时任务失败，不会跳过检查。

每个镜头按 SAM 观测分段抽取最多五帧，要求分数至少 0.75、裁剪短边至少 32 像素、至少三份有效样本。使用人物框上半部外观向量两两余弦相似度的中位数。未与其他角色同镜的 ID 连续性低于 0.68、同镜有其他角色时低于 0.31 均送复核。双人互换可使相似度总和提高至少 0.20 时也需复核。其他检查覆盖更优候选和疑似跨镜断号。这些是筛查阈值，不能证明人物身份。转身、遮挡和相似服装都可能产生误判。

cut_identity.json 中 links 依次记录从零起算的镜头编号、段内 ID 和 SAM ID。samples 是对应的段内帧号。scores 和 issues 中的索引指向 links。issues 非空时任务在渲染和导出前停止，按原片核对并修正轨迹后重跑。请勿直接清空 issues。渲染端会复算校验结果。

生产端和农场端同步更新后使用新输出目录。旧版 tracking.json 不含 v2 的身份校验凭据，不能续用于本版。保留原片和历史人工审核记录。
