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

## 恢复和重渲染

整段 SAM3 仍是必经步骤。关联时综合观察帧覆盖率和框重叠，重新求解排除最优边后的全局指派，保留有歧义的结果供复核。已有局部轨迹缺少分割证据时，对相应镜头补分割并保留原始编号，新增轨迹使用独立编号。

* --prepare 只准备证据，保存在组目录 evidence 下。--resume-evidence 检查场景、素材、镜头、掩码清单和测量文件后继续。中间文件需保留在原路径。失败时保留工作目录供排查。
* --reuse-tracking 仅用于指定 --group-index，源参数为先前组目录。要求新输出目录，核对旧跟踪的场景、文件摘要、输入和机位，再重新执行身份校验与渲染。旧成片不能充当新成片。
* --assignment 指向单组复核文件，shots 是原镜头键，links 是原始关联列表，ids 依关联顺序指定修正后的段内 ID。同镜不能合并两个角色。facing 可按镜头修正冻结的头朝向，用相机坐标系下的帧、水平角和俯角关键点插值。
* 自动校验告警不会消失。外观变化造成的误报可通过明确的 visual_review 给出逐镜复判。记录修正后的 links、镜头键、观察帧、复核者、原因、复核图及关联输入摘要。缺少观测证据时不可用标签放行。记录在 cut_identity.json，tracking.json 中的 disposition 区分自动和视觉复核，统计时分别列出。保留对应复核图供独立查验。
* 渲染时隐藏未出场的跨镜占位姿态。持续遮挡会生成 visibility_report.json，记录沿相机射线校正的比例和遮挡资产。对正反打、边缘入画和复杂遮挡仍须抽查成片。

### 逐镜人工复判

当两个候选有歧义时，可在 --resume-evidence 下用 --bindings 指定该镜局部轨迹对应的 SAM3 轨迹。文件需提供 shots、association_sha256、reviewer、sheet_sha256 和 choices，每项记录 cut、local、raw、frame、reason。只接受具有足够重叠的分割候选。首帧局部框与次帧开始的连续分割匹配时也须复判。

对已逐帧核实的道具误检，可以在 --assignment 中将对应 ids 项设为 null，另附 excluded 记录（index、frame、reason）及 visual_review。每个镜头必须仍有真实演员。原始分割、排除原因和映射保留在组目录中。

对已分割且有独立人体测量支持的漏显角色，--resume-evidence 和 --assignment 可配合 restore 列表使用。每项给出镜头 cut、分割轨迹 raw 和修正前的段内 actor。新增关联按顺序追加到 links。裁边或背对镜头时可附 head_keys（段内帧号、像素中心 x 和 y、像素半径），头部旋转不可测时须提供 facing。校验保留原始图像证据摘要，拒绝覆盖同镜已有角色、缺少分割和人体支持的新增项。

同镜头内出现身份跳动时，可在绑定原始关联文件和复核图的 --assignment 里增加 positions。每项包含 cut、actor 和 keys。cut 为从零起算的镜头序号，actor 使用修正后的段内 ID。每个关键点依次为段内帧序号、头部中心 x、中心 y、水平半径，位置与半径均以原片像素为单位。关键点须有该人物的 SAM3 观测，区间不能跨镜或重叠。仅在指定区间内插值，保留原有景深和朝向。

### 画面下沿的局部人头

前景只露出头顶时，先用局部 SAM3 跟踪，与原图的头部跟踪逐帧核对。复核确认后可在 restore 条目中指定 clipped_head 为原图头部轨迹编号，并提供 head_keys 和同镜头 facing。两次跟踪至少有 12 帧且至少 85% 的观测贴近下边界、位置相符，框的交并比至少为 0.75。保留图像摘要、段内帧号和复核理由。该模式只处理下沿裁切，其他人物仍需身体观测。所有修订都要重新执行跨镜头检查并渲染。

### 镜头前的静态遮挡

每个镜头最多抽取 9 个时刻，使用 9 × 5 条视线检查靠近镜头的静态物件，或明显位于已观测头部之前的静态表面。多数时刻挡住过半画面，或单次遮挡至少八成画面时，按镜头隐藏占据画面的主要遮挡物，最多检查三层。角色仅有推算位置时，不用该位置判断遮挡。保留物件本身已有的动画。

渲染目录内的 camera_cutaways.json 按段内起始帧记录每镜头隐藏的物件，帧号从 0 开始。渲染时会与 import.json 中从 1 开始的 near_camera_cutaways 合并。如果导入时检测到墙壁在镜头内短暂穿过近裁面，该镜头内会持续隐藏这面墙。重新写入可见性关键帧后，下个镜头恢复原有可见性。复核时可用这两个文件核对切换位置。

如果同一物件同时挡住头部内侧和头部下沿，且同一镜头内多次检测到遮挡，会沿视线调整该镜头内的角色深度，并同步缩放以保留原画面中的投影位置和大小。单次边缘命中不会触发这一修正。

### 复核后校正异常俯视机位

确认原片为固定机位、估计相机却朝向地面或天花板时，可在 --assignment 中填写 render_views。需填写原始 camera_track.json 的 camera_sha256、reviewer、reason 和 views。views 每项使用从 0 开始的镜头编号 cut、原始镜头键 shot、Blender 场景坐标中的相机位置 eye 与目标点 target。用同场全景与已知家具位置估算，只允许在整镜视轴竖直分量绝对值大于 0.65 时启用。

修订记录随 actor_tracks.json 保存在校验包内。渲染阶段保留逐帧内参，将镜头和角色一起变换，保持身体直立。可见头部投影的中心或半径偏移超过半像素时停止。原始 camera_track.json、SAM3 证据和身份关联可独立复查。机位为复核估计值。
