# momo-tts

为 [momo](https://momoyeyu.github.io/momo/) 和其他语音客户端提供自托管语音合成。在浏览器上传一段授权录音，就能试听、切换引擎、发布服务。**平时只运行管理页和网关**，游戏启动时预热，使用期间保留模型，最后一位玩家退出后释放显存。

## 选择引擎

| | GPT-SoVITS v2 | IndexTTS 2.5 |
| --- | --- | --- |
| 适合 | 边生成边播、日常短对话 | 完整台词、语气变化 |
| 参考音 | 管理台需填写录音原话 | 不需要原话 |
| 输出 | 32 kHz 单声道，声学分块 | 22.05 kHz 单声道，按短句返回 |
| 自动加速 | 单句逐层 CUDA Graph | 双束语义解码 CUDA Graph |
| 表演 | 调整停顿和语速 | 中日文情绪控制，三种语言均可调语速 |
| 实测安装占用 | 约 11 GiB | 约 13 GiB |
| 建议空闲显存 | 至少 3 GiB | 至少 6 GiB |

两者都有独立的 Python 环境、模型目录和 API 密钥，可以一起安装。中文、英语、日语均可请求，跨语种的读音与相似度受参考音和模型支持影响。单卡空间有限时请轮流使用。表中数值用于规划，长句和并发需要更多空间。建议为单引擎预留 20 GiB 磁盘，双引擎预留 40 GiB。

首次安装 IndexTTS 会用 CPU 编译中文读音规则，建议留出 8 GiB 可用系统内存。长句和游戏同时运行时建议给 IndexTTS 留出至少 7 GiB 空闲显存。[性能和回退实测](docs/testing.md#只比较声学解码)

[比较两种引擎的表演](docs/console.md#同一段录音试听两种引擎)时，先听录音原本的语言，再换台词语言。日语录音可以直接说中文，无需另找中文版。

## 三步启动

使用普通用户登录 Linux x86_64 主机。管理服务需要 Git、Make、Bash、Python 3.11+ 和可用的用户级 systemd。推理还需要 NVIDIA GPU、支持 CUDA 12.8 的驱动、curl 和 FFmpeg。无需自己创建 Python 环境或安装 PyTorch。

```sh
git clone https://github.com/Momoyeyu/momo-tts.git
cd momo-tts
make deploy
```

1. **登录管理页。** 打开命令打印的地址。在主机上私下读取 `~/.config/momo-tts/admin-key`，或用 `make keys` 确认文件位置。管理密钥不要发给游戏或其他人。
2. **安装和试听。** 检查主机环境，选择引擎并安装。默认自动选卡。要换数据盘，请在首次安装前选择数据目录，或首次部署时使用 `make deploy DATA_ROOT=/path/to/data`。准备一段有使用权的 3–10 秒单声道 PCM16 WAV，保存参考音、验证发布，再点「生成试听」。[管理页使用说明](docs/console.md)
3. **连接游戏。** 在「接入 momo」复制引擎地址与 API 密钥，粘贴到「设置 → 模型 → 语音合成」。选择同一引擎，上传角色参考音并试听。地址保留 `/gpt` 或 `/index`。[游戏操作指南](https://momoyeyu.github.io/momo/help/voice.html)

## 命令行

也可用终端完成全部操作。以下示例从管理服务已启动、当前目录有 `voice.wav` 开始。

```sh
make doctor
make install ENGINE=index
make set-reference ENGINE=index REFERENCE=voice.wav LANGUAGE=zh
make deploy ENGINE=index
make probe ENGINE=index OUTPUT=preview.wav
make status
```

用 `make help` 查看常用命令。另一引擎的完整步骤、GPU 选择与直连 CLI 见[终端部署](docs/operations.md#终端完成首次合成)。

## 网络和维护

- **可信局域网**默认提供本机入口和一处私有网卡入口。HTTP 不加密。仅本机使用时执行 `make deploy ADMIN_BIND=loopback`。跨网访问使用[受控 HTTPS 入口](docs/operations.md#首次安装)，请勿把管理端口直接映射到公网。
- **更新前**先 `make backup`，再用 `git pull --ff-only` 更新项目。用 `make upgrade` 更新管理服务，`make upgrade ENGINE=index` 更新对应引擎。可用 `make rollback` 或 `make rollback ENGINE=index` 回到上一版本。[迁移、恢复与卸载](docs/operations.md#备份与卸载)
- **遇到问题**先查看管理页「操作记录」和 `make status`，再查[故障排除](docs/operations.md#故障排除)。已有单独的 GPT-SoVITS 容器请参考[兼容部署](docs/gpt-sovits.md)。

## 开发与许可

- [语音协议、参考音、流式播放和取消](docs/api.md)
- [目录分工、开发与测试](CONTRIBUTING.md) · [实机性能与听评](docs/testing.md) · [发声质量对照](docs/voice-quality.md)
- 本仓库原创代码采用 [MIT](LICENSE)。使用前请阅读 [IndexTTS 模型使用许可及第三方声明](THIRD_PARTY_NOTICES.md)。上游代码、模型、字典及录音各有适用条款。本项目不附带角色音色或参考录音。
