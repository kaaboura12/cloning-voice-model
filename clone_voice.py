"""
Simple voice cloning script using OpenVoice.
Takes a reference .wav audio file and generates speech with the cloned voice.
"""

import os
import torch
import argparse
from openvoice import se_extractor
from openvoice.api import BaseSpeakerTTS, ToneColorConverter


def clone_voice(
    reference_audio: str,
    text: str,
    output_path: str = "output_cloned.wav",
    language: str = "English",
    style: str = "default",
    speed: float = 1.0,
    device: str = None
):
    """
    Clone a voice from a reference audio file and generate speech.
    
    Args:
        reference_audio: Path to the reference .wav audio file
        text: Text to generate speech from
        output_path: Path to save the generated audio
        language: Language of the text ('English' or 'Chinese')
        style: Voice style ('default', 'whispering', 'cheerful', etc.)
        speed: Speech speed (1.0 is normal speed)
        device: Device to use ('cuda' or 'cpu'). Auto-detects if None.
    """
    
    # Auto-detect device
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Check if reference audio exists
    if not os.path.exists(reference_audio):
        raise FileNotFoundError(f"Reference audio file not found: {reference_audio}")
    
    # Setup paths
    if language.lower() == "chinese":
        ckpt_base = 'checkpoints/base_speakers/ZH'
        if style != 'default':
            print(f"Warning: Chinese only supports 'default' style. Using 'default' instead.")
            style = 'default'
    else:
        ckpt_base = 'checkpoints/base_speakers/EN'
    
    ckpt_converter = 'checkpoints/converter'
    output_dir = 'outputs'
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if checkpoints exist
    if not os.path.exists(ckpt_base):
        raise FileNotFoundError(
            f"Base speaker checkpoint not found at {ckpt_base}. "
            "Please download checkpoints from: https://myshell-public-repo-host.s3.amazonaws.com/openvoice/checkpoints_1226.zip"
        )
    
    if not os.path.exists(ckpt_converter):
        raise FileNotFoundError(
            f"Converter checkpoint not found at {ckpt_converter}. "
            "Please download checkpoints from: https://myshell-public-repo-host.s3.amazonaws.com/openvoice/checkpoints_1226.zip"
        )
    
    print("Loading models...")
    # Load base speaker TTS
    base_speaker_tts = BaseSpeakerTTS(f'{ckpt_base}/config.json', device=device)
    base_speaker_tts.load_ckpt(f'{ckpt_base}/checkpoint.pth')
    
    # Load tone color converter
    tone_color_converter = ToneColorConverter(f'{ckpt_converter}/config.json', device=device)
    tone_color_converter.load_ckpt(f'{ckpt_converter}/checkpoint.pth')
    
    print("Extracting speaker embedding from reference audio...")
    # Extract speaker embedding from reference audio
    target_se, audio_name = se_extractor.get_se(
        reference_audio, 
        tone_color_converter, 
        target_dir='processed', 
        vad=True
    )
    
    # Load source speaker embedding
    if language.lower() == "chinese":
        source_se_path = f'{ckpt_base}/zh_default_se.pth'
    else:
        if style == 'default':
            source_se_path = f'{ckpt_base}/en_default_se.pth'
        else:
            source_se_path = f'{ckpt_base}/en_style_se.pth'
    
    source_se = torch.load(source_se_path).to(device)
    
    print(f"Generating speech with text: '{text}'...")
    # Generate speech using base speaker
    src_path = f'{output_dir}/tmp.wav'
    base_speaker_tts.tts(text, src_path, speaker=style, language=language, speed=speed)
    
    print("Converting tone color to cloned voice...")
    # Convert tone color to cloned voice
    encode_message = "@MyShell"
    tone_color_converter.convert(
        audio_src_path=src_path,
        src_se=source_se,
        tgt_se=target_se,
        output_path=output_path,
        message=encode_message
    )
    
    print(f"✓ Generated audio saved to: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Clone a voice from a .wav audio file and generate speech"
    )
    parser.add_argument(
        "reference_audio",
        type=str,
        help="Path to the reference .wav audio file to clone"
    )
    parser.add_argument(
        "text",
        type=str,
        help="Text to generate speech from"
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default="output_cloned.wav",
        help="Output path for generated audio (default: output_cloned.wav)"
    )
    parser.add_argument(
        "-l", "--language",
        type=str,
        default="English",
        choices=["English", "Chinese"],
        help="Language of the text (default: English)"
    )
    parser.add_argument(
        "-s", "--style",
        type=str,
        default="default",
        choices=["default", "whispering", "shouting", "excited", "cheerful", "terrified", "angry", "sad", "friendly"],
        help="Voice style (default: default). Note: Chinese only supports 'default'"
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Speech speed (default: 1.0, normal speed)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu", "cuda:0", "cuda:1"],
        help="Device to use (default: auto-detect)"
    )
    
    args = parser.parse_args()
    
    try:
        clone_voice(
            reference_audio=args.reference_audio,
            text=args.text,
            output_path=args.output,
            language=args.language,
            style=args.style,
            speed=args.speed,
            device=args.device
        )
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())

