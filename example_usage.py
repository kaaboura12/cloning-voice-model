"""
Example usage of the voice cloning script.
This shows how to use the clone_voice function programmatically.
"""

from clone_voice import clone_voice

# Example 1: Basic usage
if __name__ == "__main__":
    # Use your reference audio file
    reference_audio = "parent_sample.wav"
    
    # Text to generate with the cloned voice
    text = "Hello! This is a test of the voice cloning system using the parent sample voice."
    
    # Clone the voice and generate speech
    output_file = clone_voice(
        reference_audio=reference_audio,
        text=text,
        output_path="output_example.wav",
        language="English",
        style="default",
        speed=1.0
    )
    
    print(f"Generated audio saved to: {output_file}")

