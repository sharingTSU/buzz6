#!/usr/bin/env python3
"""
Simple verification script to check if pyannote integration is set up correctly.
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


def check_imports():
    print("=" * 60)
    print("Checking pyannote integration setup...")
    print("=" * 60)
    
    issues = []
    
    print("\n1. Checking pyannote.audio...")
    try:
        import pyannote.audio
        print(f"   ✓ pyannote.audio version: {pyannote.audio.__version__}")
    except ImportError as e:
        print(f"   ✗ pyannote.audio not installed: {e}")
        issues.append("pyannote.audio not installed")
    
    print("\n2. Checking HuggingFace token...")
    token = os.getenv("PYANNOTE_AUTH_TOKEN") or os.getenv("HF_TOKEN")
    if token:
        print(f"   ✓ Token found (length: {len(token)} chars)")
    else:
        print("   ✗ Token not found")
        print("   Set PYANNOTE_AUTH_TOKEN or HF_TOKEN environment variable")
        issues.append("HuggingFace token not set")
    
    print("\n3. Checking Buzz imports...")
    try:
        from buzz.transcriber.pyannote_integration import (
            PyannoteDiarizer, map_speakers_to_segments, check_pyannote_available
        )
        print("   ✓ buzz.transcriber.pyannote_integration imported successfully")
    except ImportError as e:
        print(f"   ✗ Failed to import pyannote_integration: {e}")
        issues.append("pyannote_integration module import failed")
    
    print("\n4. Checking Segment class extension...")
    try:
        from buzz.transcriber.transcriber import Segment
        seg = Segment(start=0, end=1000, text="test")
        if hasattr(seg, 'speaker'):
            print("   ✓ Segment class has 'speaker' attribute")
        else:
            print("   ⚠ Segment class missing 'speaker' attribute (common patch may not be applied)")
    except ImportError as e:
        print(f"   ✗ Failed to import Segment: {e}")
        issues.append("Segment import failed")
    
    print("\n" + "=" * 60)
    if issues:
        print("⚠ Issues found:")
        for i, issue in enumerate(issues, 1):
            print(f"   {i}. {issue}")
        print("\nRecommended fixes:")
        print("   - Install pyannote.audio: pip install pyannote.audio>=3.3.0")
        print("   - Set token: export PYANNOTE_AUTH_TOKEN='your-token'")
        print("   - Apply patches from patches/ directory")
        return False
    else:
        print("✓ All checks passed!")
        print("\nNext steps:")
        print("   1. Apply the desired strategy patch")
        print("   2. Set BUZZ_ENABLE_DIARIZATION=true")
        print("   3. Run transcription tests")
        return True


if __name__ == "__main__":
    success = check_imports()
    sys.exit(0 if success else 1)
