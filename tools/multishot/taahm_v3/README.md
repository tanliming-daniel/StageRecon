# TAAHM S10 批量预演 v3

这份代码用于 H100 上的 StageRecon 项目。此目录保存该季独立的渲染和复核脚本。安装器从上级目录复用通用几何和轨迹工具。仓库不包含原片、分割掩膜、模型权重或 Blender 场景。

## 安装到新的批次目录

在 StageRecon 仓库根目录执行以下命令。批次目录需有原始 plan.json、dispatch、S10E 开头的输入目录和上一级的 TAAHM_living_refined.blend。补算依赖原始的 bundle 绝对路径。脚本使用 H100 现有的 Blender 5.1.1、FFmpeg、OpenCV、NumPy、SciPy 和 SAM3 环境。

```sh
batch=outputs/TAAHM-kitchen/previs_s10_colmap/multishot_s10
python tools/multishot/taahm_v3/install.py "$batch"
cd "$batch"
python v3/features.py
python v3/screen.py
python v3/audit.py
python v3/check4.py
python v3/metrics.py
python v3/regression.py
```

安装脚本拒绝覆盖已存在的 v3 目录。回归断言针对本季原始的 459 个导出包。无需数据集的测试可在仓库根目录运行 `python -m unittest discover -s tests -p 'test_multishot_taahm_v3.py'`。

## 查看结果

在 multishot_s10 目录运行 python v3/manager.py --report 更新 v3/status.json。final 下的每个片段包含 preview.mp4、comparison.mp4、identity.json、visibility_check.json、quality.json 和校验记录。旧 renders 不被覆盖。passed 表示通过文件和启发式画面检查，review 是需要查看的成片，unresolved 是未能可靠关联的人物片段。

## 运行方式

使用服务器已有的 /opt/conda/bin/python 和 Blender 5.1.1。恢复生产需要原有的 sm3r 环境。已有任务无需再启动。若进程中断，可以在 multishot_s10 下再次运行 python v3/manager.py 7。管理进程及片段都有锁，会跳过已验证的结果和已有错误记录。创建 v3/stop 可在当前片段完成后停止派发。重新运行前需确认停止标志已移除。

原先失败的片段由 python v3/screen.py 计算加权关联分数，recovery.json 中 accepted 的片段再由 sm3r 环境的 v3/rebuild.py 提取头部。运行补算前须为进程选择有足够空闲显存的设备。补算启动后，可用 python v3/manager.py 7 调度。补算依赖同一台机器上保留的 staging 文件。

## 检查口径

metrics.json 对比原始 459 个数据包和重新求解后的轨迹。分析对象为同一分镜中同一人物相邻且可见的帧对，按每条轨迹最大值计数。不跨切点。x70 和 y40 分别指投影头部中心横向超过 70 像素、纵向超过 40 像素。radius25 统计头部投影半径单帧变化超过 25 像素的轨迹。box140 表示投影超出检测框左右或上边界超过 140 像素。测量采用 1280×720 原片坐标。平滑器包含限幅，指标只用于检查稳定性，不能证明 ID 或位置正确。

遮挡检查先对场景做分镜内射线检测，再对最终解码画面逐帧检测异常纯色画面和头部区域持续缺色。画外、部分遮挡和低置信度观测无法由颜色完全判断。人物编号在同一多分镜段落内统一，跨段落不保证全季唯一。服装近似、复杂交叉和背景海报仍可能造成误匹配。
