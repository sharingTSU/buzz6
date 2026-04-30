#!/usr/bin/env python3
"""
Performance comparison script for pyannote integration strategies.

This script:
1. Runs Buzz transcription with each strategy
2. Records total time, memory usage, and diarization quality
3. Generates a comparison report

Environment: Ubuntu 22.04, Python 3.12
"""

import os
import sys

# Add project root to Python path
# Script is in scripts/, so parent directory is project root containing buzz/
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

if project_root not in sys.path:
    sys.path.insert(0, project_root)
    print(f"Added project root to Python path: {project_root}")

import time
import json
import subprocess
import tracemalloc
from dataclasses import dataclass, asdict
from typing import List, Optional
from pathlib import Path
from datetime import datetime

import torch
import numpy as np

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    print("psutil not installed, using tracemalloc for memory measurements")


@dataclass
class TestResult:
    strategy: str
    audio_file: str
    audio_duration_sec: float
    total_time_sec: float
    memory_peak_mb: float
    gpu_memory_peak_mb: Optional[float]
    num_segments: int
    num_speakers_detected: int
    error_message: Optional[str] = None
    timestamp: str = ""


class StrategyTestRunner:
    def __init__(self, project_root: str, output_dir: str):
        self.project_root = project_root
        self.output_dir = output_dir
        self.results: List[TestResult] = []
        
        os.makedirs(output_dir, exist_ok=True)
        
        self.pyannote_token = os.getenv("PYANNOTE_AUTH_TOKEN") or os.getenv("HF_TOKEN")
        if not self.pyannote_token:
            print("WARNING: PYANNOTE_AUTH_TOKEN or HF_TOKEN not set. "
                  "Pyannote diarization may fail.")
    
    def get_audio_duration(self, file_path: str) -> float:
        try:
            import torchaudio
            info = torchaudio.info(file_path)
            return info.num_frames / info.sample_rate
        except Exception:
            try:
                import subprocess
                result = subprocess.run(
                    ["ffprobe", "-v", "quiet", "-print_format", "json", 
                     "-show_format", "-show_streams", file_path],
                    capture_output=True, text=True
                )
                data = json.loads(result.stdout)
                return float(data["format"]["duration"])
            except Exception:
                return 0.0
    
    def measure_memory(self) -> float:
        if PSUTIL_AVAILABLE:
            process = psutil.Process(os.getpid())
            return process.memory_info().rss / (1024 * 1024)
        else:
            current, peak = tracemalloc.get_traced_memory()
            return peak / (1024 * 1024)
    
    def measure_gpu_memory(self) -> Optional[float]:
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024 * 1024)
        return None
    
    def run_with_strategy(
        self,
        audio_file: str,
        strategy: str,
        model_type: str = "tiny",
        language: str = "en"
    ) -> TestResult:
        print(f"\n{'='*60}")
        print(f"Testing Strategy: {strategy}")
        print(f"Audio: {audio_file}")
        print(f"{'='*60}")
        
        start_time = time.time()
        tracemalloc.start()
        memory_peak = 0
        
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        
        env_vars = os.environ.copy()
        env_vars["BUZZ_ENABLE_DIARIZATION"] = "true"
        
        if strategy == "A":
            env_vars["BUZZ_DIARIZATION_STRATEGY"] = "A"
        elif strategy == "B":
            env_vars["BUZZ_DIARIZATION_STRATEGY"] = "B"
        elif strategy == "C":
            env_vars["BUZZ_DIARIZATION_STRATEGY"] = "C"
        
        if self.pyannote_token:
            env_vars["PYANNOTE_AUTH_TOKEN"] = self.pyannote_token
        
        result = TestResult(
            strategy=strategy,
            audio_file=audio_file,
            audio_duration_sec=self.get_audio_duration(audio_file),
            total_time_sec=0,
            memory_peak_mb=0,
            gpu_memory_peak_mb=None,
            num_segments=0,
            num_speakers_detected=0,
            timestamp=datetime.now().isoformat()
        )
        
        try:
            from buzz.transcriber.transcriber import (
                FileTranscriptionTask, TranscriptionOptions, 
                FileTranscriptionOptions, Task
            )
            from buzz.model_loader import TranscriptionModel, ModelType, WhisperModelSize
            from buzz.transcriber.whisper_file_transcriber import WhisperFileTranscriber
            
            model_size_map = {
                "tiny": WhisperModelSize.TINY,
                "base": WhisperModelSize.BASE,
                "small": WhisperModelSize.SMALL,
                "medium": WhisperModelSize.MEDIUM,
            }
            
            transcription_model = TranscriptionModel(
                model_type=ModelType.FASTER_WHISPER,
                whisper_model_size=model_size_map.get(model_type, WhisperModelSize.TINY)
            )
            
            transcription_options = TranscriptionOptions(
                language=language,
                task=Task.TRANSCRIBE,
                word_level_timings=False,
                model=transcription_model
            )
            
            file_transcription_options = FileTranscriptionOptions(
                file_paths=[audio_file]
            )
            
            from buzz.model_loader import get_model_path
            model_path = get_model_path(transcription_model)
            
            task = FileTranscriptionTask(
                transcription_options=transcription_options,
                file_transcription_options=file_transcription_options,
                file_path=audio_file,
                model_path=model_path
            )
            
            transcriber = WhisperFileTranscriber(task=task)
            
            def progress_callback(p):
                nonlocal memory_peak
                current_mem = self.measure_memory()
                if current_mem > memory_peak:
                    memory_peak = current_mem
            
            transcriber.progress.connect(progress_callback)
            
            print(f"Starting transcription at {datetime.now().strftime('%H:%M:%S')}")
            
            segments = transcriber.transcribe()
            
            elapsed = time.time() - start_time
            result.total_time_sec = elapsed
            result.memory_peak_mb = max(memory_peak, self.measure_memory())
            result.gpu_memory_peak_mb = self.measure_gpu_memory()
            result.num_segments = len(segments)
            
            speakers = set()
            for seg in segments:
                speaker = getattr(seg, 'speaker', None)
                if speaker and speaker != "Unknown":
                    speakers.add(speaker)
            result.num_speakers_detected = len(speakers)
            
            print(f"Completed in {elapsed:.2f} seconds")
            print(f"Segments: {len(segments)}")
            print(f"Speakers detected: {len(speakers)}")
            if speakers:
                print(f"Speakers: {sorted(speakers)}")
            
            output_file = os.path.join(
                self.output_dir, 
                f"{Path(audio_file).stem}_strategy_{strategy}.json"
            )
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump([
                    {
                        "start": s.start,
                        "end": s.end,
                        "text": s.text,
                        "speaker": getattr(s, 'speaker', None)
                    }
                    for s in segments
                ], f, indent=2, ensure_ascii=False)
            
            print(f"Results saved to: {output_file}")
            
        except Exception as e:
            result.error_message = str(e)
            print(f"ERROR: {e}")
            import traceback
            traceback.print_exc()
        
        finally:
            tracemalloc.stop()
        
        self.results.append(result)
        return result
    
    def generate_report(self):
        report_file = os.path.join(self.output_dir, "comparison_report.md")
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("# Pyannote Integration Strategy Comparison Report\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("## Summary Table\n\n")
            f.write("| Strategy | Audio | Duration | Total Time | Memory Peak | GPU Memory | Segments | Speakers |\n")
            f.write("|----------|-------|----------|------------|-------------|------------|----------|----------|\n")
            
            for r in self.results:
                audio_name = Path(r.audio_file).name
                gpu_mem = f"{r.gpu_memory_peak_mb:.1f} MB" if r.gpu_memory_peak_mb else "N/A"
                status = "✓" if not r.error_message else f"✗ ({r.error_message[:30]}...)"
                
                f.write(f"| {r.strategy} | {audio_name} | {r.audio_duration_sec:.1f}s | "
                       f"{r.total_time_sec:.2f}s | {r.memory_peak_mb:.1f} MB | {gpu_mem} | "
                       f"{r.num_segments} | {r.num_speakers_detected} |\n")
            
            f.write("\n## Detailed Results\n\n")
            
            for r in self.results:
                f.write(f"### Strategy {r.strategy}\n\n")
                f.write(f"- **Audio File**: {r.audio_file}\n")
                f.write(f"- **Audio Duration**: {r.audio_duration_sec:.1f} seconds\n")
                f.write(f"- **Total Transcription Time**: {r.total_time_sec:.2f} seconds\n")
                f.write(f"- **Memory Peak**: {r.memory_peak_mb:.1f} MB\n")
                if r.gpu_memory_peak_mb:
                    f.write(f"- **GPU Memory Peak**: {r.gpu_memory_peak_mb:.1f} MB\n")
                f.write(f"- **Segments Generated**: {r.num_segments}\n")
                f.write(f"- **Speakers Detected**: {r.num_speakers_detected}\n")
                
                if r.error_message:
                    f.write(f"- **Error**: {r.error_message}\n")
                
                f.write("\n")
            
            f.write("## Strategy Comparison\n\n")
            
            f.write("### Strategy A: Pre-analysis (Serial)\n")
            f.write("- **Best for**: Memory-constrained systems, highest accuracy\n")
            f.write("- **How it works**: Runs pyannote first, then Whisper, then maps speakers\n")
            f.write("- **Pros**: Lower memory usage, full audio context for diarization\n")
            f.write("- **Cons**: Longer total time (serial execution)\n\n")
            
            f.write("### Strategy B: Per-segment Analysis\n")
            f.write("- **Best for**: Demonstration purposes only (not recommended for production)\n")
            f.write("- **How it works**: Runs Whisper first, then pyannote on each segment\n")
            f.write("- **Pros**: Simple integration, minimal code changes\n")
            f.write("- **Cons**: Poor accuracy (short segments lose speaker context), high overhead\n\n")
            
            f.write("### Strategy C: Parallel Execution\n")
            f.write("- **Best for**: Performance-critical systems with sufficient GPU memory\n")
            f.write("- **How it works**: Runs pyannote and Whisper simultaneously in separate processes\n")
            f.write("- **Pros**: Fastest total time, full audio context\n")
            f.write("- **Cons**: Highest memory usage (both models in GPU memory)\n\n")
            
            f.write("## Recommendations\n\n")
            f.write("1. **Use Strategy A** if: You have limited GPU memory (<8GB) or want the most accurate diarization\n")
            f.write("2. **Use Strategy C** if: You have ample GPU memory (>12GB) and want the fastest processing\n")
            f.write("3. **Avoid Strategy B** in production: The accuracy limitations outweigh any benefits\n\n")
        
        print(f"\nReport generated: {report_file}")
        
        json_file = os.path.join(self.output_dir, "results.json")
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump([asdict(r) for r in self.results], f, indent=2, default=str)
        
        print(f"Raw results: {json_file}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Test pyannote integration strategies")
    parser.add_argument("--audio", "-a", action="append", required=True,
                        help="Audio file(s) to test (can specify multiple)")
    parser.add_argument("--strategies", "-s", default="A,B,C",
                        help="Strategies to test (comma-separated: A,B,C)")
    parser.add_argument("--model", "-m", default="tiny",
                        help="Whisper model size (tiny, base, small, medium)")
    parser.add_argument("--language", "-l", default="en",
                        help="Language code (en, fr, de, etc.)")
    parser.add_argument("--output-dir", "-o", default="diarization_results",
                        help="Output directory for results")
    
    args = parser.parse_args()
    
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.abspath(args.output_dir)
    
    runner = StrategyTestRunner(project_root, output_dir)
    
    strategies = [s.strip() for s in args.strategies.split(",")]
    
    for audio_file in args.audio:
        audio_file = os.path.abspath(audio_file)
        if not os.path.exists(audio_file):
            print(f"WARNING: Audio file not found: {audio_file}")
            continue
        
        for strategy in strategies:
            runner.run_with_strategy(
                audio_file=audio_file,
                strategy=strategy,
                model_type=args.model,
                language=args.language
            )
    
    runner.generate_report()


if __name__ == "__main__":
    main()
