# 参与 momo-tts

管理、发布、合成协议和两套推理引擎都在这里维护。游戏负责角色表演、播放和回放，见 [momo](https://github.com/Momoyeyu/momo)。请勿把真实录音、生成的角色语音、操作日志或个人配置提交到仓库。

## 本地开发

在 Linux 或 macOS 上准备 Python 3.11+ 和 Node.js。用 **Git 检出目录**运行管理与发布命令。发布读取已提交的 Git 版本，控制台快照同时需要 `web/` 和 `deploy/`。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test,browser,quality]' ruff==0.17.7
python -m playwright install chromium
ruff check src tests
ruff format --check src tests
node --check web/admin.js
node --check web/preview.js
MOMO_TEST_CONSOLE_UI=1 python -m pytest -q -rs
```

没有浏览器的最小环境可以只装 `.[test]`，运行 `python -m pytest -q`。合并前仍需完成浏览器验证。Linux CI 另做 Compose 解析和 GPT 容器的离线协议测试。涉及模型、音质或延迟的修改，附上[真实 GPU 结果](docs/testing.md)。处理音质问题时用同一批音频[对照发声和试听](docs/voice-quality.md)，保留变差的片段。只有离线分析工具和相应测试需要 `quality` 依赖。

## 代码分工

| 位置 | 职责 |
| --- | --- |
| `src/momo_tts/contracts/` | 公共消息、错误、鉴权边界和引擎标识 |
| `core/` | 设备发现、数据根目录、私有文件和运行时快照 |
| `gateway/` | 请求调度、会话、超时、取消和推理进程生命周期 |
| `audio/` | 有界参考音解码、口语文本、元音平滑和 PCM 流检查 |
| `engines/index_tts/`、`engines/gpt_sovits/` | 独立准备脚本、模型清单、依赖、推理、能力和表演映射 |
| `management/`、`web/` | 管理接口、任务进度和操作页面 |
| `cli/`、`scripts/momo-tts`、`Makefile` | 复用同一套部署逻辑的命令行入口 |
| `deploy/systemd/`、`deploy/containers/` | 用户服务单元及现有 GPT-SoVITS 容器 |
| `tests/` | 单元、集成、上游兼容与实机基准 |

引擎包顶层和能力声明必须可在不安装 CUDA 的机器上导入。把模型依赖放在引擎的私有运行环境，在推理进程中加载。扩展能力时先定义数据和降级行为，再接引擎。不要向游戏暴露采样器参数或上游目录名。

## 提交前

在测试配置中覆盖未安装、运行、失败重试、升级和回滚。现有客户端仍需可用。网络变更要覆盖监听范围、管理与合成密钥隔离、超时和取消。管理界面的用户文字用简洁中文，协议、异常码和机器可读输出保持稳定。引用新模型或素材时请补充来源和许可。
