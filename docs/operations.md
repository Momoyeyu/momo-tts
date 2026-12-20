# 自托管运维

管理页和终端使用同一份用户配置。以下操作在服务器上用同一普通用户执行，保留部署时的 Git 工作目录。

## 首次安装

```sh
git clone https://github.com/Momoyeyu/momo-tts.git
cd momo-tts
make deploy
```

管理服务需要 Linux、能连接的用户级 systemd、Python 3.11 以上、Git、Make 和 Bash。首次安装会创建专用运行环境。启动时优先使用已有的 uv。Linux x86_64 没有 uv 时会下载 [PyPI 的固定版本](https://pypi.org/project/uv/0.9.22/)，校验 SHA-256 后安装到服务账号的私有目录。服务不修改系统 Python。

部署完成后终端会给出管理页地址和管理密钥文件位置。用 `make keys` 再次查看位置。管理密钥只用于管理页，每个引擎有独立的合成密钥。首次部署管理页不会下载推理模型，也不需要已安装显卡。

| 需要 | 操作 |
| --- | --- |
| 单独的数据盘 | 首次部署用 `make deploy DATA_ROOT=/path/to/data`，也可在首次配置引擎前从管理页选择 |
| 本机访问 | `make deploy ADMIN_BIND=loopback` |
| 可信内网 | 默认 `ADMIN_BIND=auto` 选择本机默认路由所在的内网 IPv4。多网卡可用 `ADMIN_BIND` 指定本机的私有 IPv4 |
| HTTPS 入口 | 在同机部署 HTTPS 反向代理，保留 Host 并转发到 `http://127.0.0.1:19890`，再执行 `make deploy ADMIN_BIND=loopback ADMIN_ORIGIN=https://console.example.com` |
| 移除代理来源 | `make deploy ADMIN_ORIGIN=off` |

内网地址使用明文 HTTP。非可信局域网和跨网访问请用 HTTPS。自动选择失败时仅提供本机入口。重装会保留先前指定的绑定方式。切换网络后，重新运行部署命令以刷新监听地址。

`make doctor` 输出 JSON，列出工具状态、可用 GPU、数据根目录和剩余空间。无 GPU 的主机仍可使用管理页。准备引擎前需要正常的 NVIDIA 驱动、Git、curl、ffmpeg 和 ffprobe。检查项失败时按 `detail` 提示补齐依赖，再执行原命令。若缺少用户级总线，请先在服务账号的登录会话中检查 `systemctl --user status`。希望退出登录后服务继续运行，可按主机管理策略为该用户启用 [linger](https://www.freedesktop.org/software/systemd/man/latest/loginctl.html)。

## 终端完成首次合成

准备一段有使用权的 3–10 秒单声道 PCM16 WAV，采样率 8–192 kHz。示例使用当前目录下的 `voice.wav`。

```sh
make gpus
make install ENGINE=index
make set-reference ENGINE=index REFERENCE=voice.wav LANGUAGE=zh
make deploy ENGINE=index
make probe ENGINE=index OUTPUT=sample.wav
```

GPT-SoVITS 使用 `ENGINE=gpt`，设置参考音时还需附上录音原话。

```sh
make install ENGINE=gpt
make set-reference ENGINE=gpt REFERENCE=voice.wav LANGUAGE=zh PROMPT='这里填录音原话'
make deploy ENGINE=gpt
make probe ENGINE=gpt OUTPUT=sample-gpt.wav OUTPUT_LANGUAGE=zh TEXT='Hi，我是 momo'
```

- `install ENGINE=…` 依次配置、准备模型、安装网关，重试会跳过已经完成的模型准备。无引擎参数的 `make install` 和 `make console` 保留原有管理页安装用途。
- `GPU=auto` 默认按剩余显存、总显存选择设备。可指定 `make gpus` 列出的编号或 UUID。首次配置后设备选择会保存，重复配置不自动迁移到其他卡。
- `LANGUAGE` 是录音语言，`OUTPUT_LANGUAGE` 是合成语言，均支持 `zh`、`en`、`ja`。默认台词为「Hi，我是 momo」。自定义台词为 1–200 个可打印字符。未给出 `OUTPUT` 时只验音，指定后会写入通过校验的 WAV，已有文件不会被覆盖。
- 参考音供发布验证和试听使用。只有验证通过的版本才会接收新请求。引擎在线且 `resident=false` 表示正在休眠。管理和状态查询不需要加载模型。
- 可从另一终端执行 `make status ENGINE=index` 查看阶段、进度、会话数、显存驻留和回滚版本。未能估计进度时 `percent` 为空。

也可直接用 `./scripts/momo-tts` 执行同名命令，参数使用小写和连字符。例如 `./scripts/momo-tts probe --engine index --output sample-next.wav --output-language zh`。从任意工作目录调用该入口时，相对路径以当前目录为准。

## 更新和维护

| 命令 | 行为 |
| --- | --- |
| `make status` | 检查管理服务和两个引擎。加 `ENGINE=index` 或 `ENGINE=gpt` 只查一个引擎 |
| `make logs [ENGINE=index] [LINES=80]` | 本机查看当前账号的 systemd 日志，默认显示管理服务。行数范围为 1–5000 |
| `make start` / `make stop` / `make restart` | 管理服务启停或重启。加引擎参数时操作对应引擎 |
| `make upgrade` | 用当前检出的管理代码和依赖更新管理服务，旧运行环境保留 |
| `make rollback` | 切回上个管理代码快照，保留当前密钥、存储和监听配置。需有之前的快照 |
| `make configure ENGINE=index` | 单独配置。旧版已有的目录、密钥和有效配置保持原样 |
| `make prepare ENGINE=index` | 重试下载或更新共享依赖。需等待会话结束且模型休眠 |
| `make bootstrap ENGINE=index` | 更新或修复网关和用户级服务单元，已有相同版本在线时直接复用 |
| `make deploy ENGINE=index` / `make reload ENGINE=index` | 发布当前 Git HEAD 的推理进程。未提交的文件不会进入发布包 |
| `make restart ENGINE=index` | 用当前在线版本重新启动推理进程并试合成 |
| `make upgrade ENGINE=index` | 先更新网关，再发布当前 Git HEAD 的推理进程 |
| `make rollback ENGINE=index` | 切换回上一份通过验证的推理代码，再次试合成。共享 Python 环境和模型不会随版本倒退 |

更新前先备份，再拉取希望运行的提交。命令不会自动修改 Git 工作区。

```sh
make backup
git pull --ff-only
make upgrade
make upgrade ENGINE=index
make status
```

显存充裕时，发布会先启动候选版本，通过试合成后切换，再等待旧请求完成。显存不足以并行启动时走单槽维护流程，等待所有会话结束后重试。该流程会暂时阻止新请求，验证失败时保留原版本入口，旧模型可由下次请求重新唤醒。共享环境变更、管理服务重启、网关升级和卸载也应选在空闲时执行。

## 备份与卸载

`make backup OUTPUT=private-backup.tar.gz` 保存用户配置、已配置的密钥、验证参考音、服务单元和发布指针。省略 `OUTPUT` 时文件保存在数据根目录的 `backups/` 内。备份文件只允许服务账号读写，**其中包含密钥和录音**，请加密保管。模型、上游代码、推理环境和历史发布目录需按需单独备份。

恢复前先停止相关服务，将归档解压到私有暂存目录。核对 `manifest.json` 中的原数据位置和版本，仅恢复对应的配置、密钥与参考音。原机上的运行环境和版本目录仍存在时，重新运行 `make deploy` 和对应引擎的 `make bootstrap`。新主机应先重新配置引擎、安装模型并验证可用的 GPU，再恢复密钥和参考音、发布引擎。

`make uninstall` 停用并移除管理服务单元，保留配置、模型、验证音、密钥、发布历史和两个引擎的服务。需要一并停止引擎时先执行各自的 `make stop ENGINE=…`。

## 故障排除

| 现象 | 处理 |
| --- | --- |
| 找不到 Python 或用户服务总线 | 在登录的普通账号执行 `python3 --version` 和 `systemctl --user status`。可给 Make 传入 `PYTHON` 选择 3.11 以上解释器。容器和未启用 systemd 的环境不能直接使用这条部署路径 |
| 另一台设备打不开页面 | 先在主机打开本机地址。检查管理页输出的内网地址、防火墙、虚拟网络和路由。网卡改变后重跑 `make deploy`。代理应保留 Host 和 Origin，允许上传参考音并关闭响应缓冲 |
| 401、无法试听 | 检查引擎的地址后缀与 API 密钥是否成对。管理密钥仅用于管理页。参考音必须可解码且有人声，GPT-SoVITS 录音原话应与音频匹配 |
| 下载中断或校验失败 | 确认磁盘可写且空间充足，检查 GitHub、PyPI、模型仓库和 PyTorch 下载源是否可达。点「重试安装」或用 `make prepare ENGINE=gpt` 重试。不要跳过文件校验 |
| 429 或提示资源繁忙 | 用 `make gpus` 查看整张卡的剩余空间。冷启动会短暂等待上一个进程退出。显存仍不足时保留其他进程并拒绝新启动。等待显存释放后重试，避免反复重启 |
| 合成中断或模型未就绪 | 查看 `make status ENGINE=index` 与 `make logs ENGINE=index`。核对驱动和推理环境，再用 `make probe ENGINE=index`。必要时回滚到上个验证过的版本 |
| 提示配置已锁定 | 检查是否已设置 GPU 或目录。更新服务会沿用旧值，不会自动搬迁模型。不要手工删除已有配置 |
| 找不到可回滚版本 | 第一次发布尚无上一版。检查上一次可用提交，备份后切到所需 Git 版本，再升级管理服务和对应引擎 |

如果使用 HTTPS 反向代理，请为基址保留原路径，包括 `/gpt`、`/index` 和 `/api`。上传上限至少 15 MiB，读取超时留出 180 秒以上。可信代理应在本机终结 TLS，使用与 `ADMIN_ORIGIN` 一致的主机名。不要在代理日志里记录认证头、表单正文或音频。
