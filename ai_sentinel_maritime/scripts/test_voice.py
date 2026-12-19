from pathlib import Path
import sys
from dotenv import load_dotenv

# Ensure ai_sentinel_maritime root is on sys.path when executed as a script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / '.env', override=True)

from services.voice import get_livekit_voice_config, synthesize_speech


def main() -> None:
    '''Run basic smoke checks for TTS synthesis and LiveKit configuration.'''
    tts_result = synthesize_speech('Cabotage compliance check ready.')
    livekit_cfg = get_livekit_voice_config()

    print('TTS Provider:', tts_result.get('provider'))
    print('TTS Spoken Text:', tts_result.get('text'))
    print('LiveKit Configured:', livekit_cfg.get('configured'))
    print('LiveKit URL:', livekit_cfg.get('url'))


if __name__ == '__main__':
    main()