import sys
import os
import subprocess
import asyncio
import time
import threading
from pynput import keyboard

# ==============================================================================
#  USER CONFIGURATION (EDIT THIS!)
# ==============================================================================

# 1. CUSTOM VOCABULARY
# Add words here that the AI often gets wrong. It will prioritize these.
#MY_VOCABULARY = [
#    "Water", "Project", "Dashboard", "Deployment", "Kubernetes", 
#    "Python", "Algorithm", "Director", "Engineering"
#
#]
MY_VOCABULARY = []

# 2. CONTINUOUS MODE
# If True: It records in 4-second loops automatically (Live Subtitles).
# If False: You press 'Option' to Start/Stop manually (Push-to-Talk).
CONTINUOUS_MODE = False  
#CONTINUOUS_MODE = True

# ==============================================================================
#  SETUP
# ==============================================================================
try:
    import mediapipe as mp
    import mediapipe.python.solutions as hidden_solutions
    mp.solutions = hidden_solutions
    sys.modules['mediapipe.solutions'] = hidden_solutions
except ImportError:
    pass # Assume bridge is active from previous runs or not needed

# Switch context
current_dir = os.getcwd()
chaplin_dir = os.path.join(current_dir, "chaplin")
if os.path.exists(chaplin_dir):
    os.chdir(chaplin_dir)
    sys.path.append(chaplin_dir)

import torch
import hydra
from omegaconf import DictConfig
import cv2
from chaplin import Chaplin, ChaplinOutput
from pipelines.pipeline import InferencePipeline

# ==============================================================================
#  SMART CHAPLIN CLASS
# ==============================================================================
class SmartChaplin(Chaplin):
    def __init__(self):
        super().__init__()
        
        # Stop the default hotkey to prevent crashes
        if hasattr(self, 'hotkey') and self.hotkey:
            self.hotkey.stop()
            
        # Start our custom listener
        self.listener = keyboard.Listener(on_release=self.on_key_release)
        self.listener.start()
        
        # Continuous Mode Logic
        self.stop_loop = False
        if CONTINUOUS_MODE:
            self.loop_thread = threading.Thread(target=self.run_continuous_loop)
            self.loop_thread.daemon = True
            self.loop_thread.start()

    def on_key_release(self, key):
        # In Continuous Mode, keys are ignored (except Ctrl+C to quit)
        if CONTINUOUS_MODE:
            return

        # Manual Mode Toggle
        if key == keyboard.Key.alt or key == keyboard.Key.alt_r:
            self.toggle_recording()
            if self.recording:
                subprocess.Popen(["afplay", "/System/Library/Sounds/Tink.aiff"])
            else:
                subprocess.Popen(["afplay", "/System/Library/Sounds/Pop.aiff"])

    def run_continuous_loop(self):
        """Simulates Real-Time by chopping video into chunks"""
        print("   [Loop Mode Active: Recording 4s chunks...]")
        time.sleep(2) # Wait for camera to warm up
        
        while not self.stop_loop:
            # 1. Start Recording
            self.recording = True
            # print("   (Recording...)") 
            
            # 2. Wait chunk duration (e.g., 4 seconds)
            time.sleep(4)
            
            # 3. Stop (Trigger processing)
            self.recording = False
            # print("   (Processing...)")
            
            # 4. Tiny pause to let file save
            time.sleep(0.5)

    async def correct_output_async(self, output, sequence_num):
        # If output is too short/empty, skip it
        if len(output) < 2:
            return ""

        print(f"   [RAW]: {output}")
        
        try:
            # --- CONTEXT-AWARE PROMPT ---
            vocab_string = ", ".join(MY_VOCABULARY)
            
            prompt = (
                "You are an expert Lip Reader with a specific Context Dictionary.\n"
                f"Context Dictionary: [{vocab_string}]\n"
                "Rules:\n"
                "1. If a word phonetically resembles a word in the Dictionary, REPLACE it with the Dictionary word.\n"
                "   (e.g., if raw is 'Wall' and dictionary has 'Water', output 'Water')\n"
                "2. Fix grammar and capitalization.\n"
                "3. Output JSON with 'corrected_text'."
            )
            
            response = await self.ollama_client.chat(
                model='qwen2.5:3b',
                messages=[
                    {'role': 'system', 'content': prompt},
                    {'role': 'user', 'content': f"Raw Input: {output}"}
                ],
                format=ChaplinOutput.model_json_schema()
            )

            chat_output = ChaplinOutput.model_validate_json(response['message']['content'])
            corrected_text = chat_output.corrected_text.strip()
            
            if corrected_text:
                if corrected_text[-1] not in ['.', '?', '!']:
                    corrected_text += '.'

                async with self.typing_condition:
                    while self.next_sequence_to_type != sequence_num:
                        await self.typing_condition.wait()

                    # Speak Result
                    print(f"\n[AI]: {corrected_text}")
                    subprocess.Popen(["say", "-v", "Siri", corrected_text])

                    self.next_sequence_to_type += 1
                    self.typing_condition.notify_all()

            return corrected_text

        except Exception as e:
            print(f"❌ Error: {e}")
            return output

# ==============================================================================
#  MAIN
# ==============================================================================
@hydra.main(version_base=None, config_path="chaplin/hydra_configs", config_name="default")
def main(cfg: DictConfig):
    app = SmartChaplin()
    device = torch.device("cpu")
    
    print("\nLoading Smart Model...")
    app.vsr_model = InferencePipeline(
        cfg.config_filename, device=device, detector=cfg.detector, face_track=True
    )

    print("\n" + "="*50)
    if CONTINUOUS_MODE:
        print(" 🔴 CONTINUOUS MODE: ON")
        print("    The system will auto-record every 4 seconds.")
        print("    Just speak naturally.")
    else:
        print(" 🟢 MANUAL MODE (Push-to-Talk)")
        print("    1. Option -> 'Tink' -> Speak")
        print("    2. Option -> 'Pop' -> Stop")
        
    print(f"\n 📚 Vocabulary Loaded: {len(MY_VOCABULARY)} words")
    print("="*50 + "\n")

    try:
        app.start_webcam()
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        app.stop_loop = True
        if hasattr(app, 'listener'): app.listener.stop()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        os._exit(0)

if __name__ == "__main__":
    main()
