# Pyannote Speaker Diarization Integration for Buzz

## 概述

本文档详细描述了三种将 pyannote.audio 说话人分离功能集成到 Buzz 转录器中的策略设计、实现和性能评估。

## 环境要求

- **操作系统**: Ubuntu 22.04 LTS
- **Python**: 3.12
- **GPU**: NVIDIA GPU with CUDA 12+ (推荐，用于更快的推理)
- **内存**: 16GB+ RAM (推荐 32GB+ 用于并行策略)
- **HuggingFace Token**: 用于下载 pyannote 模型

---

## 快速开始

### 1. 安装依赖

```bash
cd /path/to/buzz6

# 创建虚拟环境
python3.12 -m venv venv
source venv/bin/activate

# 安装基础依赖
pip install -U pip
pip install uv

# 使用 uv 安装项目依赖
uv sync

# 安装 pyannote.audio (额外依赖)
pip install pyannote.audio>=3.3.0

# 安装测试脚本可选依赖
pip install psutil  # 可选，用于更准确的内存测量

# 验证安装
python -c "import pyannote.audio; print('pyannote.audio version:', pyannote.audio.__version__)"
```

**验证安装是否正确**:
```bash
# 运行验证脚本
python scripts/verify_pyannote_setup.py
```

这将检查：
- pyannote.audio 是否安装
- HuggingFace token 是否设置
- Buzz 的 pyannote_integration 模块是否可用
- Segment 类是否已扩展

### 2. 获取 HuggingFace Token

pyannote 模型需要 HuggingFace 认证：

1. 访问 https://huggingface.co/settings/tokens 创建 token
2. 接受以下模型的使用条款：
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0

3. 设置环境变量：
```bash
export PYANNOTE_AUTH_TOKEN="your-huggingface-token"
# 或者
export HF_TOKEN="your-huggingface-token"
```

### 3. 应用补丁

```bash
cd /path/to/buzz6

# 应用通用修改 (Segment 扩展、输出格式等)
patch -p1 < patches/00_common_modifications.diff

# 选择一种策略应用 (三选一):

# 策略 A: 预分析 (推荐用于内存受限环境)
patch -p1 < patches/01_strategy_a_pre_analysis.diff

# 或策略 B: 逐段分析 (仅用于演示)
# patch -p1 < patches/02_strategy_b_per_segment.diff

# 或策略 C: 并行执行 (推荐用于性能优先)
# patch -p1 < patches/03_strategy_c_parallel.diff
```

### 4. 运行测试

```bash
# 设置环境变量启用 diarization
export BUZZ_ENABLE_DIARIZATION="true"

# 可选: 指定说话人数目 (如果已知)
export BUZZ_NUM_SPEAKERS="2"

# 可选: 设置说话人映射重叠阈值
export BUZZ_SPEAKER_OVERLAP_THRESHOLD="0.5"

# 运行测试脚本
python scripts/test_diarization_strategies.py \
    --audio /path/to/audio1.wav \
    --audio /path/to/audio2.mp3 \
    --strategies "A,C" \
    --model tiny \
    --language en \
    --output-dir ./results
```

---

## 三种策略详细说明

### 策略 A: 预分析 + 反向投影

**代码位置**: `buzz/transcriber/whisper_file_transcriber.py` 中的 `transcribe_whisper` 方法

**执行流程**:
```
┌─────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Audio File │ ──▶ │  Pyannote    │ ──▶ │   Whisper    │ ──▶ │ Map Speakers │
│  (Loaded)   │     │ Diarization  │     │ Transcription│     │ to Segments  │
└─────────────┘     └──────────────┘     └──────────────┘     └──────────────┘
                         串行执行                          
```

**插入点详情**:
- **文件**: `buzz/transcriber/whisper_file_transcriber.py`
- **方法**: `transcribe_whisper` (类方法)
- **行号范围**: 约 183-220 行 (在 `check_file_has_audio_stream` 之后，各转录方法调用之前)

**核心代码**:
```python
# 在 transcribe_whisper 方法中插入:
if os.getenv("BUZZ_ENABLE_DIARIZATION", "false").lower() == "true":
    sys.stderr.write("Running speaker diarization (Strategy A)...\n")
    
    # 运行 pyannote 获取说话人时间戳
    speaker_turns = run_pyannote_pre_analysis(task)
    
    # Whisper 转录完成后...
    # 将说话人映射到 segments
    segments = map_speakers_to_segments(segments, speaker_turns)
```

**时间戳对齐算法**:
```python
def map_speakers_to_segments(segments, speaker_turns, overlap_threshold=0.5):
    """
    基于时间重叠将说话人标签分配给 segment
    
    算法:
    1. 对每个 segment，计算与所有 speaker_turns 的时间重叠
    2. 选择重叠比例最高的 speaker
    3. 如果重叠比例超过阈值，则分配该 speaker
    """
    for segment in segments:
        segment_duration = segment.end - segment.start
        
        best_speaker = None
        best_overlap = 0
        
        for turn in speaker_turns:
            overlap_start = max(segment.start, turn.start_ms)
            overlap_end = min(segment.end, turn.end_ms)
            overlap_duration = max(0, overlap_end - overlap_start)
            
            overlap_ratio = overlap_duration / segment_duration
            
            if overlap_ratio > best_overlap:
                best_overlap = overlap_ratio
                best_speaker = turn.speaker
        
        if best_speaker and best_overlap >= overlap_threshold:
            segment.speaker = best_speaker
        else:
            segment.speaker = "Unknown"
    
    return segments
```

---

### 策略 B: 逐段分析

**代码位置**: 各转录方法的返回语句之前

**执行流程**:
```
┌─────────────┐     ┌──────────────┐     ┌──────────────────────────────┐
│  Audio File │ ──▶ │   Whisper    │ ──▶ │ For Each Segment:            │
│  (Loaded)   │     │ Transcription│     │   1. Extract audio slice    │
└─────────────┘     └──────────────┘     │   2. Run pyannote on slice  │
                                          │   3. Assign dominant speaker │
                                          └──────────────────────────────┘
```

**插入点详情**:

| 转录后端 | 文件 | 方法 | 行号范围 |
|---------|------|------|---------|
| OpenAI Whisper | `whisper_file_transcriber.py` | `transcribe_openai_whisper` | ~385-394 |
| Faster Whisper | `whisper_file_transcriber.py` | `transcribe_faster_whisper` | ~325-332 |
| HuggingFace | `whisper_file_transcriber.py` | `transcribe_hugging_face` | ~244-252 |

**核心代码**:
```python
# 在 transcribe_openai_whisper 中:
segments = result.get("segments")
base_segments = [
    Segment(
        start=int(segment.get("start") * 1000),
        end=int(segment.get("end") * 1000),
        text=segment.get("text"),
        translation=""
    )
    for segment in segments
]

# 策略 B: 逐段运行 pyannote
if os.getenv("BUZZ_ENABLE_DIARIZATION", "false").lower() == "true":
    base_segments = run_pyannote_per_segment(
        base_segments, 
        task.file_path,
        device=device
    )

return base_segments
```

**逐段处理逻辑**:
```python
def run_pyannote_per_segment(segments, file_path, device):
    diarizer = PyannoteDiarizer(device=device)
    
    for i, segment in enumerate(segments):
        # 跳过太短的片段
        if segment.end - segment.start < 500:
            segment.speaker = "Unknown"
            continue
        
        # 提取该时间段的音频
        audio_slice = extract_audio_segment(
            file_path, segment.start, segment.end
        )
        
        # 运行 pyannote (设置 num_speakers=2 作为提示)
        speaker_turns = diarizer.diarize_array(
            audio_slice, num_speakers=2
        )
        
        # 选择主导说话人
        segment.speaker = get_dominant_speaker(speaker_turns, 0, segment_duration)
    
    return segments
```

---

### 策略 C: 并行执行

**代码位置**: `transcribe_whisper` 方法完整重构

**执行流程**:
```
                    ┌──────────────┐
           ┌───────▶│  Pyannote   │───────┐
           │        │ Diarization │       │
           │        └──────────────┘       │
           │                               ▼
┌──────────┴──────┐               ┌──────────────────┐
│   Audio File    │               │  Wait + Merge    │
│   (Loaded)      │               │  Speaker Labels  │
└──────────┬──────┘               └──────────────────┘
           │                               ▲
           │        ┌──────────────┐       │
           └───────▶│   Whisper    │───────┘
                    │ Transcription│
                    └──────────────┘
                    
                    并行执行 (多进程)
```

**插入点详情**:
- **文件**: `buzz/transcriber/whisper_file_transcriber.py`
- **方法**: `transcribe_whisper`
- **改动范围**: 完整控制流重构

**核心代码**:
```python
def transcribe_whisper(cls, stderr_conn, task):
    diarization_manager = None
    speaker_turns = None
    
    with pipe_stderr(stderr_conn):
        # 策略 C: 启动 pyannote 并行进程
        if os.getenv("BUZZ_ENABLE_DIARIZATION", "false").lower() == "true":
            diarization_manager = ParallelDiarizationManager(
                file_path=task.file_path,
                device=device
            )
            diarization_manager.start()  # 不阻塞
        
        # 同时运行 Whisper 转录
        if model_type == WHISPER_CPP:
            segments = cls.transcribe_whisper_cpp(task)
        elif model_type == HUGGING_FACE:
            segments = cls.transcribe_hugging_face(task)
        # ... 其他后端
        
        # 等待 pyannote 完成并合并结果
        if diarization_manager and diarization_manager._started:
            speaker_turns = diarization_manager.wait_for_result()
            
            if speaker_turns:
                segments = map_speakers_to_segments(
                    segments, speaker_turns
                )
    
    return segments
```

**多进程管理器**:
```python
class ParallelDiarizationManager:
    def __init__(self, file_path, device):
        self.file_path = file_path
        self.device = device
        self.queue = None
        self.process = None
    
    def start(self):
        # 使用 multiprocessing.Queue 进行进程间通信
        self.queue = multiprocessing.Queue()
        
        self.process = multiprocessing.Process(
            target=_pyannote_worker_process,
            args=(
                self.file_path,
                self.queue,
                self.device,
                get_pyannote_auth_token(),
                num_speakers
            )
        )
        self.process.start()
    
    def wait_for_result(self, timeout=None):
        self.process.join(timeout=timeout)
        
        if not self.queue.empty():
            result = self.queue.get_nowait()
            if result["status"] == "success":
                return [SpeakerTurn(*t) for t in result["speaker_turns"]]
        return None
```

---

## 策略对比总表

| 维度 | 策略 A | 策略 B | 策略 C |
|------|--------|--------|--------|
| **执行顺序** | Pyannote → Whisper → Map | Whisper → Per-Segment Pyannote | Whisper ∥ Pyannote → Merge |
| **代码侵入性** | 中等 | 低 | 高 |
| **UI 阻塞风险** | 无 (子进程运行) | 无 | 无 |
| **内存峰值** | 中 (串行加载) | 高 (反复加载) | 最高 (同时加载) |
| **显存需求** | ~4-6GB | ~4-6GB | ~8-12GB |
| **总处理时间** | 长 (串行) | 最长 (N次调用) | 短 (并行) |
| **Diarization 准确度** | 高 (完整音频) | 低 (短片段) | 高 (完整音频) |
| **时间戳对齐复杂度** | 中等 | 低 | 中等 |
| **需要修改 Pyannote 参数** | 否 | 是 (短片段需调整) | 否 |
| **推荐场景** | 内存受限、追求准确度 | 演示用途 | 性能优先、显存充足 |

---

## 详细评估

### 1. UI 响应影响

**所有策略都不会阻塞 PyQt 主线程**，原因如下：

```
架构层次:
┌─────────────────────────────────────────────────────────────┐
│                    PyQt 主线程 (UI)                          │
│  - 处理用户输入、绘制界面、信号槽                              │
│  - 不会被任何转录操作阻塞                                      │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼ 信号/槽
┌─────────────────────────────────────────────────────────────┐
│              FileTranscriberQueueWorker (QThread)           │
│  - 管理任务队列                                                │
│  - 语音提取 (demucs) 在此线程同步执行                         │
│  - 启动 WhisperFileTranscriber                                │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼ moveToThread
┌─────────────────────────────────────────────────────────────┐
│              WhisperFileTranscriber (QThread)               │
│  - 在此线程中运行                                              │
│  - 创建 multiprocessing.Process 执行实际转录                   │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼ multiprocessing.Process
┌─────────────────────────────────────────────────────────────┐
│              transcribe_whisper (子进程)                     │
│  - 实际的转录和 diarization 代码在此执行                      │
│  - 策略 A/B/C 的修改都在此层                                  │
└─────────────────────────────────────────────────────────────┘
```

**结论**: 三种策略的代码都在**子进程**中执行，不会影响 UI 响应。

---

### 2. 内存/显存占用分析

```
策略 A 内存时序:
GPU Memory
    ▲
    │     ┌─────────┐
    │     │ Pyannote│
    │     │  ~4GB   │
    │     └─────────┘
    │              ┌──────────┐
    │              │  Whisper │
    │              │  ~4-6GB  │
    │              └──────────┘
    └─────────────────────────────▶ Time

峰值: ~6GB (串行加载)


策略 C 内存时序:
GPU Memory
    ▲
    │     ┌──────────────────┐
    │     │ Pyannote + Whisper │
    │     │     ~8-12GB        │
    │     └──────────────────┘
    └─────────────────────────────▶ Time

峰值: ~12GB (同时加载)
```

**显存估算表** (使用 tiny 模型):

| 组件 | GPU 显存 (估算) |
|------|----------------|
| pyannote/speaker-diarization-3.1 | ~3-4 GB |
| Whisper tiny | ~1 GB |
| Whisper base | ~1 GB |
| Whisper small | ~2 GB |
| Whisper medium | ~5 GB |
| Whisper large | ~10 GB |

---

### 3. 时间戳对齐复杂度

**策略 A 和 C 的对齐逻辑**:
```
输入:
  - Whisper segments: [(start=0ms, end=5000ms, text="Hello"), ...]
  - Pyannote turns:  [(start_ms=0, end_ms=3000, speaker="Speaker_0"),
                      (start_ms=2800, end_ms=5500, speaker="Speaker_1")]

对齐过程:
  Segment 0-5000ms:
    - 与 Speaker_0 重叠: 3000ms (60%)
    - 与 Speaker_1 重叠: 2200ms (44%)
    - 选择: Speaker_0 (重叠比例更高)
```

**策略 B 无需复杂对齐**:
- 每个 segment 单独处理
- 直接将该片段的主导说话人分配给 segment
- 但准确性依赖于片段长度

---

### 4. Pyannote 参数修改需求

**策略 A 和 C (推荐默认参数)**:
```python
# 使用默认 pipeline 参数即可
pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1",
    use_auth_token=token
)

# 可选: 如果已知说话人数目
diarization = pipeline(audio_path, num_speakers=2)
# 或
diarization = pipeline(audio_path, min_speakers=1, max_speakers=5)
```

**策略 B (需要调整参数)**:
```python
# 短片段需要调整 VAD 和聚类参数
# 但 pyannote 默认参数针对长音频优化

# 问题: 1秒的片段可能:
# 1. VAD 检测不到语音活动
# 2. 说话人嵌入不足以为聚类提供信息
# 3. 连续同说话人的片段被分配不同标签

# 可能的调整 (但效果有限):
from pyannote.audio import Audio
audio = Audio(sample_rate=16000, mono=True)

# 对于策略 B，通常建议:
# - 限制最小片段长度 (如 <500ms 跳过)
# - 使用更简单的方法 (如能量阈值) 而不是完整 diarization
```

---

## 数据结构修改

### Segment 扩展

```python
# 修改前 (transcriber.py:30)
@dataclass
class Segment:
    start: int  # start time in ms
    end: int    # end time in ms
    text: str
    translation: str = ""

# 修改后
@dataclass
class Segment:
    start: int  # start time in ms
    end: int    # end time in ms
    text: str
    translation: str = ""
    speaker: Optional[str] = None  # 新增: 说话人标识
```

### 输出格式修改

**TXT 格式**:
```
# 修改前
Welcome to Buzz. This is a test.

# 修改后 (带说话人)
[Speaker_0]: Welcome to Buzz. 

[Speaker_1]: This is a test.
```

**VTT 格式**:
```vtt
# 修改前
WEBVTT

00:00:00.000 --> 00:00:05.000
Welcome to Buzz.

# 修改后
WEBVTT

00:00:00.000 --> 00:00:05.000
 <v Speaker_0>Welcome to Buzz.
```

**SRT 格式**:
```srt
# 修改前
1
00:00:00,000 --> 00:00:05,000
Welcome to Buzz.

# 修改后
1
00:00:00,000 --> 00:00:05,000
(Speaker_0) Welcome to Buzz.
```

---

## 环境变量配置

```bash
# 必填
export PYANNOTE_AUTH_TOKEN="hf_xxx"  # 或 HF_TOKEN

# 启用 diarization
export BUZZ_ENABLE_DIARIZATION="true"

# 选择策略 (根据应用的补丁)
# 策略 A: 预分析 (默认行为)
# 策略 B: 逐段分析
# 策略 C: 并行执行

# 可选配置
export BUZZ_NUM_SPEAKERS="2"              # 已知说话人数目
export BUZZ_SPEAKER_OVERLAP_THRESHOLD="0.5"  # 说话人映射阈值 (0.0-1.0)
export BUZZ_INCLUDE_SPEAKERS="true"        # 输出文件包含说话人信息
export BUZZ_FORCE_CPU="false"              # 强制使用 CPU

# 测试脚本使用
python scripts/test_diarization_strategies.py \
    --audio /path/to/audio.wav \
    --strategies "A,C" \
    --model tiny \
    --language en
```

---

## 性能评估建议

### 测试音频选择

推荐使用以下类型音频进行测试：

| 音频类型 | 时长 | 场景 | 预期说话人数 |
|---------|------|------|-------------|
| 短音频 | 30秒 | 单人朗读 | 1 |
| 对话音频 | 2-5分钟 | 两人访谈 | 2 |
| 会议音频 | 10-30分钟 | 多人会议 | 3-5 |

### 性能指标采集

使用提供的测试脚本自动采集：

```python
# 测试脚本输出的 TestResult 数据结构
@dataclass
class TestResult:
    strategy: str                    # 策略标识 (A/B/C)
    audio_file: str                  # 音频文件路径
    audio_duration_sec: float        # 音频时长(秒)
    total_time_sec: float            # 总处理时间(秒)
    memory_peak_mb: float            # 内存峰值(MB)
    gpu_memory_peak_mb: Optional[float]  # 显存峰值(MB)
    num_segments: int                # 生成的 segment 数目
    num_speakers_detected: int       # 检测到的说话人数目
    error_message: Optional[str]     # 错误信息
```

### Diarization 错误率评估

如果有标注数据（RTTM 格式），可以计算 DER：

```python
from pyannote.metrics.diarization import DiarizationErrorRate
from pyannote.database.util import load_rttm

# 加载参考标注
reference = load_rttm("reference.rttm")["audio_name"]

# 假设我们的结果
hypothesis = ...  # pyannote Annotation 对象

# 计算 DER
metric = DiarizationErrorRate(collar=0.25)
der = metric(reference=reference, hypothesis=hypothesis)
print(f"Diarization Error Rate: {der:.2%}")
```

DER 组成：
- **False Alarm (FA)**: 错误检测的语音
- **Missed Detection (MD)**: 漏检的语音
- **Confusion (Conf)**: 说话人标签错误

---

## 常见问题排查

### 1. Pyannote 模型下载失败

```
错误: 401 Unauthorized
解决: 
- 确保 PYANNOTE_AUTH_TOKEN 正确设置
- 登录 HuggingFace 并接受模型使用条款
- 检查网络连接 (可能需要代理)
```

### 2. CUDA 显存不足

```
错误: CUDA out of memory
解决:
- 策略 C 改用策略 A (串行加载，显存需求低)
- 改用更小的 Whisper 模型 (tiny/base)
- 设置 BUZZ_FORCE_CPU="true" 使用 CPU
```

### 3. 说话人检测不准确

```
问题: 检测到的说话人数目不对或标签混乱
解决:
- 策略 B 改用策略 A 或 C (短片段影响准确性)
- 设置 BUZZ_NUM_SPEAKERS 提示已知数目
- 检查音频质量 (噪声、回声等)
- 尝试不同的 BUZZ_SPEAKER_OVERLAP_THRESHOLD 值
```

### 4. 子进程通信问题

```
问题: 策略 C 中 multiprocessing 进程无法正常通信
解决:
- 确保使用 spawn 启动方式 (代码已设置)
- 检查传递给子进程的数据是否可序列化
- 避免在子进程中使用 GUI 相关对象
```

---

## 推荐部署配置

### 生产环境建议

1. **首选策略**: **策略 A** (平衡性能和准确性)
   - 显存需求: ~6GB
   - 代码改动: 中等
   - 维护性: 好

2. **高性能场景**: **策略 C**
   - 显存需求: ~12GB+
   - 代码改动: 高
   - 适用: 批量处理、实时性要求高

3. **避免使用**: **策略 B**
   - 仅用于演示和学习
   - 生产环境准确性不足

### 硬件配置建议

| 配置级别 | CPU | 内存 | GPU | 适用策略 |
|---------|-----|------|-----|---------|
| 入门 | 4核+ | 8GB | 无/核显 | 策略 A (CPU) |
| 标准 | 8核+ | 16GB | NVIDIA 4GB+ | 策略 A/C |
| 高性能 | 16核+ | 32GB | NVIDIA 12GB+ | 全部策略 |

---

## 文件清单

```
patches/
├── 00_common_modifications.diff      # 通用修改 (Segment 扩展、输出格式等)
├── 01_strategy_a_pre_analysis.diff   # 策略 A: 预分析
├── 02_strategy_b_per_segment.diff    # 策略 B: 逐段分析
└── 03_strategy_c_parallel.diff       # 策略 C: 并行执行

buzz/transcriber/
└── pyannote_integration.py           # 新增: pyannote 集成辅助模块

scripts/
├── test_diarization_strategies.py    # 新增: 性能测试脚本
└── verify_pyannote_setup.py          # 新增: 安装验证脚本

docs/
└── PYANNOTE_INTEGRATION_GUIDE.md     # 本文档
```

---

## 参考资料

1. **pyannote.audio 文档**: https://pyannote-audio.readthedocs.io/
2. **HuggingFace pyannote 模型**: https://huggingface.co/pyannote
3. **Buzz 项目源码**: https://github.com/chidiwilliams/buzz
4. **Diarization Error Rate (DER)**: https://pyannote-metrics.readthedocs.io/

---

## 总结

| 策略 | 推荐度 | 适用场景 |
|------|--------|---------|
| **策略 A** | ⭐⭐⭐⭐⭐ | 大多数生产场景，平衡性能和准确性 |
| **策略 C** | ⭐⭐⭐⭐ | 显存充足、追求极致性能 |
| **策略 B** | ⭐⭐ | 仅用于学习演示，不推荐生产使用 |

**核心建议**: 从策略 A 开始，如果性能瓶颈明显且硬件条件允许，再迁移到策略 C。
