import os
import logging
from typing import List, Optional, Tuple
from dataclasses import dataclass

import torch
import numpy as np

from buzz.transcriber.transcriber import Segment

PYANNOTE_AVAILABLE = False
try:
    from pyannote.audio import Pipeline
    PYANNOTE_AVAILABLE = True
except ImportError:
    logging.warning("pyannote.audio not installed. Speaker diarization will be disabled.")


@dataclass
class SpeakerTurn:
    start_ms: int
    end_ms: int
    speaker: str


def get_pyannote_auth_token() -> Optional[str]:
    return os.getenv("PYANNOTE_AUTH_TOKEN", os.getenv("HF_TOKEN"))


def check_pyannote_available() -> bool:
    if not PYANNOTE_AVAILABLE:
        return False
    token = get_pyannote_auth_token()
    return token is not None and len(token) > 0


class PyannoteDiarizer:
    def __init__(self, device: str = "cuda", auth_token: Optional[str] = None):
        if not PYANNOTE_AVAILABLE:
            raise ImportError("pyannote.audio is not installed")
        
        self.device = device
        self.auth_token = auth_token or get_pyannote_auth_token()
        self._pipeline: Optional[Pipeline] = None
    
    def _load_pipeline(self):
        if self._pipeline is None:
            logging.debug(f"Loading pyannote diarization pipeline on {self.device}")
            self._pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=self.auth_token
            )
            if self.device == "cuda" and torch.cuda.is_available():
                self._pipeline.to(torch.device("cuda"))
    
    def diarize(
        self, 
        audio_path: str,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None
    ) -> List[SpeakerTurn]:
        self._load_pipeline()
        
        logging.debug(f"Running pyannote diarization on: {audio_path}")
        
        diarization_kwargs = {}
        if num_speakers is not None:
            diarization_kwargs["num_speakers"] = num_speakers
        if min_speakers is not None:
            diarization_kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            diarization_kwargs["max_speakers"] = max_speakers
        
        diarization = self._pipeline(audio_path, **diarization_kwargs)
        
        speaker_turns = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            speaker_turns.append(SpeakerTurn(
                start_ms=int(turn.start * 1000),
                end_ms=int(turn.end * 1000),
                speaker=f"Speaker_{speaker}"
            ))
        
        logging.debug(f"Diarization complete: {len(speaker_turns)} speaker turns")
        return speaker_turns
    
    def diarize_array(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16000,
        num_speakers: Optional[int] = None,
    ) -> List[SpeakerTurn]:
        self._load_pipeline()
        
        audio_input = {
            "waveform": torch.from_numpy(waveform).unsqueeze(0),
            "sample_rate": sample_rate
        }
        
        diarization_kwargs = {}
        if num_speakers is not None:
            diarization_kwargs["num_speakers"] = num_speakers
        
        diarization = self._pipeline(audio_input, **diarization_kwargs)
        
        speaker_turns = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            speaker_turns.append(SpeakerTurn(
                start_ms=int(turn.start * 1000),
                end_ms=int(turn.end * 1000),
                speaker=f"Speaker_{speaker}"
            ))
        
        return speaker_turns
    
    def cleanup(self):
        if self._pipeline is not None:
            del self._pipeline
            self._pipeline = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def map_speakers_to_segments(
    segments: List[Segment],
    speaker_turns: List[SpeakerTurn],
    overlap_threshold: float = 0.5
) -> List[Segment]:
    if not speaker_turns:
        return segments
    
    for segment in segments:
        segment_duration = segment.end - segment.start
        if segment_duration <= 0:
            continue
        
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


def get_dominant_speaker(
    speaker_turns: List[SpeakerTurn],
    segment_start_ms: int,
    segment_end_ms: int
) -> Optional[str]:
    if not speaker_turns:
        return None
    
    segment_duration = segment_end_ms - segment_start_ms
    if segment_duration <= 0:
        return None
    
    speaker_durations = {}
    
    for turn in speaker_turns:
        overlap_start = max(segment_start_ms, turn.start_ms)
        overlap_end = min(segment_end_ms, turn.end_ms)
        overlap_duration = max(0, overlap_end - overlap_start)
        
        if overlap_duration > 0:
            speaker_durations[turn.speaker] = speaker_durations.get(turn.speaker, 0) + overlap_duration
    
    if not speaker_durations:
        return None
    
    return max(speaker_durations.items(), key=lambda x: x[1])[0]


def format_segments_with_speakers(segments: List[Segment]) -> str:
    lines = []
    current_speaker = None
    
    for segment in segments:
        speaker = getattr(segment, 'speaker', None) or "Unknown"
        
        if speaker != current_speaker:
            if lines:
                lines.append("")
            lines.append(f"[{speaker}]:")
            current_speaker = speaker
        
        lines.append(segment.text.strip())
    
    return "\n".join(lines)
