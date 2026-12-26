# 如何验收声音

## 分开记录三个层次

| 层次 | 如何验证 | 能说明什么 |
| --- | --- | --- |
| 自动回归 | [开发说明](../CONTRIBUTING.md) 中的 pytest 和浏览器用例 | 协议、存储、状态、模拟部署和操作页面 |
| 真实 GPU | 空闲主机执行下文的命令行与浏览器验收 | 安装、推理、音频、资源和异常恢复 |
| 打包游戏 | 在独立存档中用两个真实服务试听、对话、回放和切换 | 客户端实际出声、口型、会话和关闭释放 |

CI 不下载推理模型，也不借用个人录音。不要把第一项当作第二、三项的结论。

## 新机器和旧环境

1. 在未安装过服务的 Linux 账号按[快速开始](../README.md#三步启动)执行。记录安装管理服务前后的 `nvidia-smi`。不打开游戏，确认此时没有推理进程。
2. 用管理页准备一个引擎，通过终端准备另一个。用自己有权使用的参考录音。记录设备、驱动、模型版本与磁盘空间。中途一次下载失败后，检查重试能否复用已校验的资源。
3. 两个引擎都分别执行保存参考音、验证发布、试听、停止、启动、重启、升级和回滚。运行 `make status` 确认当前版本。更新前备份，在受控环境核对密钥和参考音是否保持不变。勿将录音、密钥或其摘要附在公开报告。
4. 自动化[浏览器验收脚本](../tests/integration/test_console_ui.py)会更换参考音并可能发布引擎。只能使用专用的临时部署和测试目录。先执行 `PYTHONPATH=src python tests/integration/test_console_ui.py --help` 查看参数。

## 真实推理 A/B

在部署主机的仓库根目录运行。事先在当前目录准备授权的 `voice.wav` 和 `transcript.txt`，后者为该录音原话。新建的输出目录保存基准结果。不要指定已有目录。

```sh
python3 tests/benchmarks/speech.py \
  --base http://127.0.0.1:19890/gpt \
  --key-file "$HOME/.config/momo-gpt/api-key" \
  --reference voice.wav --transcript transcript.txt --language zh \
  --output measurements-gpt --compare --repeat 3
```

再对 `/index` 运行同一命令，密钥路径改为 `$HOME/.config/momo-index/api-key`，输出改为 `measurements-index`。非默认路径通过 `make keys` 查询。基准脚本只接受 HTTPS 或回环 HTTP。

- 先记录冷加载、首次实际合成和空闲显存，再交替执行同一台词的两条路径。`legacy` 表示当前服务的原协议与默认参数，`v1` 包含语音意图、读音表和流式输出。两者共享当前引擎二进制，不能据此推断历史版本速度。
- `report.json` 给出各路径中位数和出错数。逐条数据包含首块、总耗时、生成时长、采样率和缓冲缺口。实时率 RTF 为合成总耗时除以生成时长，低于 1 表示平均快于播放。拖音也可能让 RTF 下降，因此还要核对台词和时长。
- `--save-audio` 仅用于私下听评。保持同一段参考音，放大到相同听感响度，再打乱顺序听。记录漏字、复读、停顿、名字、中英切换、底噪、齿音、爆音和情绪。短句和长句分开看，识别软件只能辅助定位。
- `memory_before_mib`、`resident_mib`、`memory_after_mib` 采样整张卡。其他工作负载会影响读数，缺少工具时为空。服务下线与驱动释放显存可能相隔几秒。对比时保持机器空闲，并将高负载压力测试另列。

## GPT-SoVITS 流式解码检查

在已安装的 Linux 主机上，等引擎休眠后执行。使用有权使用的绝对路径。省略第二组录音和原话即可只测一种音色。

```sh
PYTHONPATH=src python3 tests/benchmarks/gpt_decode.py \
  --reference "$VOICE_A" --transcript "$WORDS_A" \
  --second "$VOICE_B" --second-transcript "$WORDS_B" --seed 1537
```

脚本使用安装配置里的显卡、独立环境和模型。它交替更换参考音，在相同随机种子下比较原生解码和加速解码，测量首个非静音块、整句耗时、实时率和峰值张量占用。它还强制触发容量上限、建图失败和中间层执行失败。逐采样比较采用预热后的结果，输出不含台词和录音。不同平台或模型版本需要重新测量，这组数据不含网络、播放设备和冷启动。

当前固定的 v2 使用原模型的声学分块。上游的语义流式路径要求另一组模型版本。直接填充注意力缓存或改用变长内核会改变部分长句的结果。加速器只捕获层间固定计算，让 PyTorch 以真实长度计算注意力，保留上游的预填充、采样与停止规则。参见 [GPT-SoVITS 流式约束](https://github.com/RVC-Boss/GPT-SoVITS/blob/1d9fe63d2875238bc240bd5e7b8dacaee73f8396/GPT_SoVITS/TTS_infer_pack/streaming.py) 和 [CUDA Graph](https://docs.pytorch.org/docs/2.8/notes/cuda.html#cuda-graphs)。

只有引擎加载后才会预热计算图，使用空张量，不需要玩家录音。管理服务不会因此导入 PyTorch。单条 FP16 推理超过缓存容量或显存不足时继续走原生解码。遇到可恢复的建图或重放错误，本次进程停用图加速。驱动或设备失联需在控制台重启引擎。

## IndexTTS 解码检查

在支持 BF16 的独占测试卡上，等待推理服务休眠，在仓库根目录执行以下命令。`$VOICE_A` 和 `$VOICE_B` 为两段授权录音的绝对路径。只有一段录音时可以省略 `--second`。测试使用已安装的 IndexTTS 运行环境，合成音频放入私有临时目录，结束后清除。

```sh
PYTHONPATH=src python3 tests/benchmarks/index_decode.py --reference "$VOICE_A" --second "$VOICE_B"
```

脚本用相同随机种子交替运行原解码器与 CUDA Graph 解码器，逐条核对 PCM，并分别强制触发容量上限和捕获失败。它比较进程内合成耗时，不含 HTTP 和设备播放延迟。可用 `--seed` 检查另一组采样。自动路径保留原模型的提示输入、采样与停止条件，只复用单个语义 token 的计算图。其他批量、非 BF16、显存紧张或环境不兼容时使用原路径。

### 冷启动与权重一致性

在同一台独占设备上，给上面的命令加 `--startup`。每轮会依次启动两个独立进程，分别用原加载器和当前加载器合成同一批中文、英文和日文测试句。使用连续的种子交换先后顺序。

```sh
for seed in 1537 1538 1539; do
  PYTHONPATH=src python3 tests/benchmarks/index_decode.py --startup \
    --reference "$VOICE_A" --second "$VOICE_B" --seed "$seed"
done
```

同时检查 GPT 参数、非持久缓冲区与每句 PCM。任一不一致即失败。最终报告不含音频摘要。比较 `ready_seconds` 时从测试进程入口计到 GPU 同步完成，包含导入与初始化，不含监听端口、参考音和网络。Linux 下 `peak_process_mib` 是进程驻留内存峰值，`peak_allocated_mib` 是 PyTorch 已分配的显存峰值。两者都测到就绪为止。单独记录系统缓存和高负载影响，启动耗时不能代表每句合成速度。

[固定版本](https://github.com/index-tts/index-tts/blob/d9e41aac89fd00b3d71497fddb287b7f24613712/indextts/infer_v2_5.py#L139-L146)在载入前会初始化一整套随后被替换的 GPT 权重。仅当推理入口和模型配置匹配时，独立工作进程跳过这一步，按 [PyTorch 的直接加载方式](https://docs.pytorch.org/tutorials/recipes/recipes/module_load_state_dict_tips.html)用内存映射读取权重并严格核对键、形状、精度和步幅。文件系统无法映射时改用普通读取，仍严格匹配。不同版本保留上游原加载流程。升级上游时需重新审核入口并通过逐样本测试，避免盲目更新摘要。

2026-12-26 在一台 8 GiB CUDA 设备的 Linux 环境实测。上面三轮各核对 504 个张量和 12 段音频，全部一致。模型就绪用时中位数由 29.79 秒降到 15.15 秒，进程驻留内存峰值中位数由 6,978 降到 4,442 MiB，已分配显存峰值维持 5,099 MiB。原版各轮为 30.39、21.46、29.79 秒，当前版为 15.15、16.37、14.57 秒。结果取决于磁盘缓存、负载和运行库。

## 游戏检查

保持服务待命，用游戏启动并确认模型加载。试听、发一条简短台词和两句连续台词，确认声音跟随字幕、背景音乐在说话时自动降低。验证打断立即安静、旧句不会串入下一句。切换引擎后检查原地址与密钥分别保留，后台无旧会话。主动关闭应用，确认租约和显存都得到释放。再测中断网络、重启网关、失效参考音和无语音模式。
