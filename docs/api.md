# momo-tts/v1

客户端只需保存管理页给出的引擎地址和合成密钥。下文用 `BASE` 表示完整引擎地址，例如 `http://127.0.0.1:19890/index`。跨网请用 HTTPS。不要将管理密钥传给合成接口。

## 接口

管理入口的 `GET /v1/engines` 可匿名读取引擎名称和相对路径。它不报告安装或运行状态。以下路由都相对 `BASE`，使用请求头 `Authorization: Bearer <合成密钥>`。POST 正文均为 JSON。

| 请求 | 内容 | 响应 |
| --- | --- | --- |
| `GET /v1/health` | 无 | `alive`、`ready`、`resident`、`sessions`、`engine` 和 `protocol` |
| `GET /v1/engines` | 无 | 两种适配器的静态能力 |
| `GET /v1/capabilities` | 无 | 当前引擎能力与实时就绪状态 |
| `POST /v1/references` | 文件名、音频、可选原话和语言 | 不透明的 `reference_id` |
| `DELETE /v1/references/{id}` | 无 | 204，清除本次注册 |
| `PUT /v1/sessions/{uuid}` | 无 | 创建或续租，返回 `expiresIn` 秒和 `resident` |
| `POST /v1/warmup` | `{"session_id":"<uuid>"}` | 加载后返回就绪状态 |
| `DELETE /v1/sessions/{uuid}` | 无 | 204，释放客户端租约 |
| `POST /v1/speech` | 见下文 | 单声道 PCM 字节流 |
| `DELETE /v1/requests/{uuid}` | 无 | 204，取消在途请求。已结束的请求也可安全调用 |

`ready` 表示已有可接收请求的发布版本。`resident` 表示当前推理进程已加载。健康检查、能力发现和单独续租都不会加载模型。

## 首次合成

可以直接运行 [CLI 试听](operations.md#终端完成首次合成)。开发客户端时按以下顺序访问服务。

1. 检查 `protocol` 为 `momo-tts/v1`，核对 `engine` 为 `index` 或 `gpt`，再看 `ready`。
2. 生成一个客户端会话 UUID。启动时调用预热或一次短试听，期间每 10 秒用同一个 UUID 续租。服务 45 秒未收到续租会让租约过期。不要等待耗时的预热完成才续租。
3. 注册用户选定的录音。以下尖括号表示待替换的值。

```json
{
  "filename": "reference.wav",
  "audio_base64": "<不带 data URL 前缀的 base64>",
  "language": "zh",
  "transcript": "<录音中实际说出的原话>"
}
```

仅传文件名，不支持路径和网络 URL。原始录音最大 10 MiB。支持 WAV、MP3、FLAC、OGG、M4A、AAC。优先选择 3–10 秒的单声道 PCM16 WAV。GPT-SoVITS 支持 3–10 秒，推荐填写原话。IndexTTS 允许 1–15 秒，忽略原话。`language` 可选 `zh`、`en`、`ja`，默认 `auto` 根据原话文字判断。

**参考音语言和台词语言分别指定。** 用日语参考音说中文时，向 `/v1/references` 提交 `language="ja"`。GPT-SoVITS 填录音的日语原文，IndexTTS 省略 `transcript`。随后向 `/v1/speech` 提交 `language="zh"` 和中文台词。换回日语沿用同一个参考标识。只有汉字的日语原文请显式选 `ja`。

4. 每个请求使用新的 UUID，重用上一步返回的标识。

```json
{
  "request_id": "96ced82e-ac2a-43b8-8873-f7c762ac934d",
  "reference_id": "<注册返回的标识>",
  "text": "Lili，雨停了。",
  "language": "zh",
  "intent": {"mood": "comfort", "pace": "natural", "scene": "evening"},
  "pronunciations": {"Lili": "莉莉"},
  "timeout_ms": 120000
}
```

`text` 最多 2000 字，`language` 取 `zh`、`en`、`ja`。后三个字段可省略。读音表最多 16 项，每项的词与读法分别不超过 64 字，仅改变口头读法，保留原文字。时限为 1000–180000 毫秒，默认 120000，涵盖等待、模型启动、合成和输出。

| 表演提示 | 可选值 |
| --- | --- |
| `mood` | `neutral`、`bright`、`quiet`、`comfort` |
| `pace` | `natural`、`faster`、`slower` |
| `scene` | `chat`、`morning`、`day`、`evening`、`night`、`intro`、`preview`、`replay` |

中性台词在夜间采用安静的语气。IndexTTS 依据中文、日语分别调整表演强度，英语沿用参考声线。GPT-SoVITS 通过节奏和分句表达。日语参考音合成带重复短语的中文短句时，服务可对这一句只使用音频引导，保留注册时的原文供后续请求使用。两条路径都不额外调用对话模型。

5. 成功响应的 `Content-Type` 为 `audio/pcm`，`X-Momo-Protocol` 为 `momo-tts/v1`。按 `X-Sample-Rate` 指定的采样率播放**单声道 16 位有符号小端**数据。没有 WAV 头。HTTP 分块与采样点无关，接收奇数字节时保留末尾一字节，拼入下一块。GPT-SoVITS 支持声学分块，IndexTTS 每段完成后交付。服务按表演提示收短过长的近静音区段。需要保留较长停顿时，可传 `pace="slower"` 或保留原文中的省略号。最终流不完整应停止播放，不把残片缓存成回放。
6. 打断时关闭流并删除请求。服务停止转发，当前不可中断的设备推理可能仍需完成。退出时删除会话。最后一份租约释放且在途流结束后回收模型。仅试听、无租约时有约 12 秒的空闲期。

## 失败与升级

```json
{"error":{"code":"busy","message":"Engine is busy","retryable":true}}
```

| 状态或错误码 | 处理 |
| --- | --- |
| 401 `unauthorized` | 使用所选引擎的密钥。不要重试其他密钥 |
| 404 `reference_missing` | 重新注册录音，再用新请求 ID 重试一次 |
| 409 `duplicate_request`、`cancelled` | 检查 UUID 或结束已取消的台词 |
| 413、422 | 检查大小、时长、语言、文件格式和允许的字段 |
| 429 `busy`、503 `busy` | 等待空闲显存或现有任务结束。避免并发重试 |
| 502 `synthesis_failed`、503 `engine_unavailable`、504 `timeout` | 查看发布状态和操作记录，确认模型与依赖可用 |

网关只在内存保留最近 16 个注册，每次使用续期 30 分钟。重启、过期或淘汰后重新注册。用户更换录音、原话、引擎或密钥时不要沿用旧标识。首次发出音频后出错，连接会中断，音频中不会混入错误 JSON。不要盲目重发可能已经播放的句子。

现有客户端仍可调用 GPT-SoVITS 的 `POST /tts` 和 IndexTTS 的 `POST /v1/audio/speech`，沿用原请求和 WAV 返回格式。对接第三方时只在服务未提供 v1 能力发现时选用兼容适配器。认证失败、网络错误和合成失败都不能触发跨协议重发。
