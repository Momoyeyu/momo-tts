# 上游与资源许可

momo-tts 原创代码使用 [MIT](LICENSE)。引擎安装时从上游获取代码、模型和字典。安装、商用、再分发和输出内容可能受不同条款约束。请保留随附的完整声明，并取得语音录音与音色的使用许可。本仓库不附带用户的参考音、个人模型或私有配置。

## IndexTTS 2.5

- [index-tts/index-tts 固定版本](https://github.com/index-tts/index-tts/tree/d9e41aac89fd00b3d71497fddb287b7f24613712) 和 [IndexTeam/IndexTTS-2.5 权重](https://modelscope.cn/models/IndexTeam/IndexTTS-2.5) 附带 **bilibili Model Use License Agreement**。使用前请阅读[协议原文](https://github.com/index-tts/index-tts/blob/d9e41aac89fd00b3d71497fddb287b7f24613712/LICENSE)及[中文版](https://github.com/index-tts/index-tts/blob/d9e41aac89fd00b3d71497fddb287b7f24613712/LICENSE_ZH.txt)，包括使用限制、再分发和商业授权条件。安装程序验证权重目录中的 LICENSE。
- 配套模型包括 [w2v-BERT 2.0](https://modelscope.cn/models/AI-ModelScope/w2v-bert-2.0)、[CAM++](https://modelscope.cn/models/iic/speech_campplus_sv_zh-cn_16k-common) 和 [NVIDIA BigVGAN v2](https://huggingface.co/nvidia/bigvgan_v2_22khz_80band_256x/tree/fede455c2532b4f611fcef720825137b405af776)。各自的模型卡和许可继续适用。
- 见[文件来源、版本及 SHA-256](src/momo_tts/engines/index_tts/checkpoints.py)和[安装入口](src/momo_tts/engines/index_tts/prepare)。

## GPT-SoVITS v2

- [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS/tree/1d9fe63d2875238bc240bd5e7b8dacaee73f8396) 代码使用 MIT，Copyright © 2024 RVC-Boss。保留其 [LICENSE](https://github.com/RVC-Boss/GPT-SoVITS/blob/1d9fe63d2875238bc240bd5e7b8dacaee73f8396/LICENSE) 与各子目录中的许可。
- GPT、SoVITS v2、中文 BERT 与 HuBERT 权重来自 [lj1995/GPT-SoVITS](https://huggingface.co/lj1995/GPT-SoVITS/tree/8f8857563c040d542de108a2c18b0425abd6c9c5)。G2PW 来自 [XXXXRT/GPT-SoVITS-Pretrained](https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/tree/0c47645e02a7bc3688d7b263b0042c81e3cd82cd)。权重按各自来源的条款使用。
- 英语语言资源来自 [NLTK data](https://github.com/nltk/nltk_data/tree/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a)。日语词典来自 [Open JTalk 1.11](https://github.com/r9y9/open_jtalk/releases/tag/v1.11.1)。保留压缩包中的许可与 COPYING 文件。
- [fastText lid.176](https://fasttext.cc/docs/en/language-identification.html) 语言识别模型按 CC BY-SA 3.0 提供。
- 见[资源下载清单](src/momo_tts/engines/gpt_sovits/resources.lock.json)与[引擎依赖锁文件](src/momo_tts/engines/gpt_sovits/)。可选容器基于 [Debian bookworm-slim 官方镜像](https://github.com/docker-library/repo-info/blob/master/repos/debian/remote/bookworm-slim.md)，摘要固定在 [Dockerfile](deploy/containers/gpt-sovits.Dockerfile)。

## 管理服务

- [momo-ui](https://github.com/Momoyeyu/momo-ui) 0.3.0 的界面样式使用 MIT，完整许可见 [web/momo-ui.LICENSE](web/momo-ui.LICENSE)。
- Python、uv、PyTorch、CUDA、FFmpeg、FastAPI、HTTPX、Uvicorn 等依赖保留各自的许可。安装脚本会使用上游包源，分发安装镜像前请核对随附动态库、模型和工具的要求。

## 语音分析

- 两个推理环境使用各自依赖清单中的 [NumPy](https://numpy.org/doc/stable/license.html) 处理波形。网关和管理服务无需为此增加依赖。
- 离线对照脚本通过可选的 [Praat-Parselmouth 0.4.7](https://pypi.org/project/praat-parselmouth/0.4.7/) 调用 Praat。其[上游许可](https://github.com/YannickJadoul/Parselmouth/blob/master/LICENSE)为 GPLv3。游戏、服务和引擎均不加载或分发该分析工具的二进制文件。
