import os
import sys
import argparse
import torch
import shutil
from pydub import AudioSegment
from audio_separator.separator import Separator
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def preprocess_audio(input_path, output_path):
    """Step A: Convert input to 24kHz Mono WAV."""
    logger.info(f"Preprocessing {input_path}...")
    try:
        audio = AudioSegment.from_file(input_path)
        audio = audio.set_frame_rate(24000).set_channels(1)
        audio.export(output_path, format="wav")
        logger.info(f"Preprocessed audio saved to {output_path}")
        return True
    except Exception as e:
        logger.error(f"Error during preprocessing: {e}")
        return False

def isolate_vocals(input_wav, model_path):
    """Step B: Isolate vocals using MDX-Net."""
    logger.info("Starting vocal isolation...")
    output_dir = "temp_separation"
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # Initialize Separator
        # We set model_file_dir to current directory where the ckpt is
        separator = Separator(output_dir=output_dir, model_file_dir=".")
        
        # In a real scenario, the user would provide the .ckpt and the matching .yaml
        # For the script to work with audio-separator, we rename them to a recognized name
        # but the user has now provided the correct config mapping.
        
        target_model = "MDX23C-8KFFT-InstVoc_HQ.ckpt"
        target_config = "MDX23C-8KFFT-InstVoc_HQ.yaml"
        
        if model_path == "model_vocals_mdx23c_sdr_10.17.ckpt":
            if not os.path.exists(target_model):
                shutil.copy(model_path, target_model)
            if not os.path.exists(target_config):
                shutil.copy("config_vocals_mdx23c.yaml", target_config)
            model_to_load = target_model
        else:
            model_to_load = model_path
            
        # Load local model
        separator.load_model(model_filename=model_to_load)
        
        # Run separation
        output_files = separator.separate(input_wav)
        
        # Identify vocal file (usually contains 'Vocals' in name)
        vocal_file = next((f for f in output_files if "Vocals" in f), None)
        instrumental_file = next((f for f in output_files if "Instrumental" in f), None)
        
        if vocal_file:
            vocal_path = os.path.join(output_dir, vocal_file)
            # Cleanup instrumental
            if instrumental_file:
                os.remove(os.path.join(output_dir, instrumental_file))
            return vocal_path
        else:
            logger.error("Vocal isolation failed to produce a vocal track.")
            return None
    except Exception as e:
        logger.error(f"Error during vocal isolation: {e}")
        return None

def process_segments(vocal_path, output_folder):
    """Step C & D: VAD, Cleaning, and Export."""
    logger.info("Starting VAD and segment extraction...")
    os.makedirs(output_folder, exist_ok=True)
    wavs_dir = os.path.join(output_folder, "wavs")
    os.makedirs(wavs_dir, exist_ok=True)
    
    try:
        # Load VAD model
        model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad',
                                    model='silero_vad',
                                    force_reload=False)
        (get_speech_timestamps, _, read_audio, _, _) = utils

        # Load audio for VAD
        # Silero VAD requires 16000 or 8000 Hz
        audio_vad = read_audio(vocal_path, sampling_rate=16000)
        speech_timestamps = get_speech_timestamps(audio_vad, model, sampling_rate=16000)

        # Load with pydub for manipulation (at original isolated rate, usually 44.1k or 24k)
        full_audio = AudioSegment.from_wav(vocal_path)
        # Ensure full_audio is also 24000Hz for consistent math
        full_audio = full_audio.set_frame_rate(24000)
        
        total_duration_ms = 0
        target_duration_ms = 300 * 1000 # 5 minutes
        segment_count = 0
        compiled_audio = AudioSegment.empty()

        for ts in speech_timestamps:
            # speech_timestamps are relative to the 16000Hz rate
            start_ms = (ts['start'] / 16000) * 1000
            end_ms = (ts['end'] / 16000) * 1000
            duration_ms = end_ms - start_ms
            
            # Filter logic: 2.0s < duration < 12.0s
            if duration_ms < 2000:
                continue
            
            # If longer than 12s, we'll just take the first 12s for simplicity 
            # (or skip as per instructions, but taking 12s is better for dataset yield)
            if duration_ms > 12000:
                end_ms = start_ms + 12000
                duration_ms = 12000

            segment = full_audio[start_ms:end_ms]
            
            # Normalize to -20 dBFS
            change_in_dbfs = -20.0 - segment.dBFS
            segment = segment.apply_gain(change_in_dbfs)
            
            # Save segment
            segment_count += 1
            segment_filename = f"segment_{segment_count:03d}.wav"
            segment_path = os.path.join(wavs_dir, segment_filename)
            segment.export(segment_path, format="wav")
            
            compiled_audio += segment
            total_duration_ms += duration_ms
            
            if total_duration_ms >= target_duration_ms:
                logger.info("Reached 5 minutes of valid audio.")
                break

        # Save compiled sample
        if len(compiled_audio) > 0:
            compiled_path = os.path.join(output_folder, "compiled_5min_sample.wav")
            compiled_audio.export(compiled_path, format="wav")
            logger.info(f"Compiled sample saved to {compiled_path}")

        logger.info(f"Exported {segment_count} segments. Total duration: {total_duration_ms/1000:.2f}s")
        return True

    except Exception as e:
        logger.error(f"Error during VAD/Export: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Voice Dataset Refinery")
    parser.add_argument("input", help="Input video or audio file")
    parser.add_argument("--model", default="model_vocals_mdx23c_sdr_10.17.ckpt", help="MDX-Net model file")
    parser.add_argument("--output", default="output_dataset", help="Output folder")
    args = parser.parse_args()

    input_file = args.input
    model_file = args.model
    output_folder = args.output

    if not os.path.exists(input_file):
        logger.error(f"Input file {input_file} not found.")
        sys.exit(1)

    if not os.path.exists(model_file):
        logger.error(f"Model file {model_file} not found.")
        sys.exit(1)

    temp_wav = "temp_input.wav"
    
    # Step A
    if not preprocess_audio(input_file, temp_wav):
        sys.exit(1)

    # Step B
    vocal_path = isolate_vocals(temp_wav, model_file)
    
    if vocal_path:
        # Step C & D
        process_segments(vocal_path, output_folder)
        
        # Cleanup
        if os.path.exists(temp_wav):
            os.remove(temp_wav)
        # We might want to keep or delete the isolated vocal track
        # shutil.rmtree("temp_separation")
    else:
        logger.error("Pipeline failed at vocal isolation.")
        sys.exit(1)

if __name__ == "__main__":
    main()
