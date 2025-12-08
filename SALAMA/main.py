# -*- coding: utf-8 -*-
"""
This script implements a multi-modal Swahili assistant pipeline.
The user can choose from the following modes:
1.  Speech-to-Speech: Voice In -> LLM -> Voice Out
2.  Text-to-Text: Text In -> LLM -> Text Out
3.  Speech-to-Text (LLM): Voice In -> LLM -> Text Out
4.  Text-to-Speech (LLM): Text In -> LLM -> Voice Out
5.  Speech-to-Text (Transcription): Voice In -> Text Out
6.  Text-to-Speech (Synthesis): Text In -> Voice Out
"""

import json
import re
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import onnxruntime
import sounddevice as sd
from ollama import chat
import torch
import librosa
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq, AutoTokenizer
import signal
from threading import Event
from queue import Queue
from threading import Thread
import sys


class Weebo:
    def __init__(self):
        # Audio settings
        self.STT_SAMPLE_RATE = 16000  # Whisper model sample rate
        self.TTS_SAMPLE_RATE = 16000  # Swahili TTS model sample rate
        self.SILENCE_THRESHOLD = 0.003  # Volume level that counts as silence
        self.SILENCE_DURATION = 2      # Seconds of silence before cutting recording

        # Text-to-speech settings
        self.CHUNK_SIZE = 300          # Size of text chunks for processing

        # Processing settings
        self.MAX_THREADS = 1

        # Ollama settings
        self.messages = []
        self.SYSTEM_PROMPT = "Wewe ni msaidizi mwenye akili, jibu swali lililoulizwa kwa UFUPI na kwa usahihi. Hakuna jibu refu."

        # Initialize components
        self._init_models()
        self.executor = ThreadPoolExecutor(max_workers=self.MAX_THREADS)

        # Interrupt handling
        self.shutdown_event = Event()
        signal.signal(signal.SIGINT, self._signal_handler)

    def _signal_handler(self, signum, frame):
        """Handles Ctrl+C interruption to gracefully shut down the application."""
        print("\nStopping...")
        self.shutdown_event.set()
        sd.stop()

    def _init_models(self):
        """Initializes all the models required for the pipeline."""
        print("Initializing models...")
        # Check for CUDA availability
        if not torch.cuda.is_available():
            print("Warning: CUDA is not available. Running on CPU will be slow.")
            self.device = "cpu"
        else:
            self.device = "cuda"
            print(f"Using GPU: {torch.cuda.get_device_name(0)}")

        # --- Initialize Swahili Text-to-Speech (TTS) ---
        print("Loading Swahili TTS model: swahili_tts.onnx")
        try:
            self.tts_session = onnxruntime.InferenceSession(
                "swahili_tts.onnx",
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
            )
            self.tts_tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-swh")
            print("Swahili TTS model and tokenizer loaded successfully.")
        except Exception as e:
            print(f"Error loading Swahili TTS model: {e}")
            print("Please ensure 'swahili_tts.onnx' is in the correct directory.")
            sys.exit(1)

        # --- Initialize Swahili Speech-to-Text (STT) ---
        stt_model_path = "models/SALAMA_B3"
        print(f"Loading Swahili STT model from: {stt_model_path}")
        try:
            self.stt_processor = AutoProcessor.from_pretrained(stt_model_path, local_files_only=True)
            self.stt_model = AutoModelForSpeechSeq2Seq.from_pretrained(stt_model_path, local_files_only=True)
            self.stt_model.to(self.device)
            self.stt_model.eval()  # Set to evaluation mode for inference
            print("Swahili STT model loaded successfully.")
        except Exception as e:
            print(f"Error loading Swahili STT model from {stt_model_path}: {e}")
            print("Please ensure the model files are present in the specified directory.")
            sys.exit(1)
        print("-" * 30)

    def generate_audio(self, text: str) -> np.ndarray:
        """Converts Swahili text to an audio waveform using the ONNX TTS model."""
        try:
            inputs = self.tts_tokenizer(text, return_tensors="np")
            input_ids = inputs.input_ids
            ort_inputs = {self.tts_session.get_inputs()[0].name: input_ids}
            ort_outs = self.tts_session.run(None, ort_inputs)
            audio_waveform = ort_outs[0]
            return audio_waveform.flatten()
        except Exception as e:
            print(f"\nError during audio generation: {e}")
            return np.array([], dtype=np.float32)

    def play_audio(self, audio_data: np.ndarray):
        """Plays a numpy audio array."""
        if audio_data.size == 0:
            print("No audio data to play.")
            return
        try:
            sd.play(audio_data, self.TTS_SAMPLE_RATE)
            sd.wait()
        except Exception as e:
            print(f"Error playing audio: {e}")

    def _transcribe_audio_segment(self, audio_segment: np.ndarray) -> str:
        """Transcribes a given audio segment and returns the text."""
        if len(audio_segment) / self.STT_SAMPLE_RATE < 0.5:  # Ignore very short segments
            return ""
        try:
            inputs = self.stt_processor(
                audio_segment,
                sampling_rate=self.STT_SAMPLE_RATE,
                return_tensors="pt"
            ).to(self.device)

            with torch.cuda.amp.autocast():
                with torch.no_grad():
                    generated_ids = self.stt_model.generate(
                        inputs.input_features,
                        do_sample=False,
                        max_length=512
                    )
            text = self.stt_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            return text.strip()
        except Exception as e:
            print(f"Error during transcription: {e}")
            return ""

    def _record_single_utterance(self) -> Optional[np.ndarray]:
        """Records a single utterance from the microphone until silence is detected."""
        audio_buffer = []
        silence_frames = 0
        is_speaking = False
        recording_done = Event()

        print("\nRecording... Start speaking. Recording will stop after 2 seconds of silence.")

        def callback(indata, frames, time_info, status):
            nonlocal audio_buffer, silence_frames, is_speaking
            if self.shutdown_event.is_set() or recording_done.is_set():
                raise sd.CallbackStop()

            audio = indata.flatten()
            level = np.abs(audio).mean()

            if level > self.SILENCE_THRESHOLD:
                if not is_speaking:
                    print("Speaking detected...")
                    is_speaking = True
                silence_frames = 0
                audio_buffer.extend(audio.tolist())
            elif is_speaking:
                silence_frames += len(audio)
                if silence_frames > self.SILENCE_DURATION * self.STT_SAMPLE_RATE:
                    recording_done.set()
                    raise sd.CallbackStop()

        try:
            with sd.InputStream(
                callback=callback, channels=1, samplerate=self.STT_SAMPLE_RATE, dtype=np.float32
            ):
                while not recording_done.is_set() and not self.shutdown_event.is_set():
                    sd.sleep(100)
        except Exception as e:
            print(f"An error occurred during recording: {e}")
            return None
        
        print("Silence detected, processing audio...")
        return np.array(audio_buffer, dtype=np.float32)

    def _split_long_chunk(self, text: str) -> List[str]:
        """If a sentence is longer than CHUNK_SIZE, split it into sub-chunks at spaces."""
        if len(text) <= self.CHUNK_SIZE:
            return [text]
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + self.CHUNK_SIZE, len(text))
            cut = text.rfind(' ', start, end)
            if cut == -1 or cut <= start:
                cut = end
            chunks.append(text[start:cut].strip())
            start = cut
        return chunks

    def _get_llm_response_stream(self, play_audio: bool):
        """
        Gets a streaming response from the LLM.
        If play_audio is True, it synthesizes and plays audio chunks.
        Otherwise, it just prints the text.
        """
        if self.shutdown_event.is_set():
            return

        audio_queue = Queue() if play_audio else None
        player_thread = None

        def _player():
            try:
                with sd.OutputStream(
                    samplerate=self.TTS_SAMPLE_RATE, channels=1, dtype=np.float32, blocksize=0
                ) as out_stream:
                    while True:
                        chunk = audio_queue.get()
                        if chunk is None: break
                        if self.shutdown_event.is_set(): break
                        out_stream.write(chunk.reshape(-1, 1))
            except Exception as e:
                if not self.shutdown_event.is_set():
                    print(f"Error in audio player thread: {e}")

        if play_audio:
            player_thread = Thread(target=_player, daemon=True)
            player_thread.start()

        full_response = ""
        buffer = ""
        
        try:
            print("SALAMA: ", end="", flush=True)
            stream = chat(
                model='ulizallama:latest',
                messages=[{'role': 'system', 'content': self.SYSTEM_PROMPT}] + self.messages,
                stream=True,
            )

            for pkt in stream:
                if self.shutdown_event.is_set(): break
                text_chunk = pkt['message']['content']
                print(text_chunk, end='', flush=True)
                
                full_response += text_chunk
                if play_audio:
                    buffer += text_chunk
                    parts = re.split(r'(?<=[.?!])\s+', buffer)
                    if len(parts) > 1:
                        for sentence in parts[:-1]:
                            if sentence:
                                for sub_chunk in self._split_long_chunk(sentence):
                                    audio = self.generate_audio(sub_chunk)
                                    if audio.size > 0:
                                        audio_queue.put(audio)
                        buffer = parts[-1]

            if play_audio and buffer and not self.shutdown_event.is_set():
                for sub_chunk in self._split_long_chunk(buffer):
                    audio = self.generate_audio(sub_chunk)
                    if audio.size > 0:
                        audio_queue.put(audio)
            
            if full_response:
                self.messages.append({'role': 'assistant', 'content': full_response})

        except Exception as e:
            print(f"\nError during LLM streaming or audio generation: {e}")
        finally:
            print()  # Newline after assistant response
            if play_audio:
                audio_queue.put(None)
                player_thread.join()

    # --- Public Methods for Different Modes ---

    def run_speech_to_speech(self):
        """Full pipeline: Voice In -> LLM -> Voice Out."""
        print("\n--- Mode: Speech-to-Speech ---")
        audio_segment = self._record_single_utterance()
        if audio_segment is not None and audio_segment.size > 0:
            transcription = self._transcribe_audio_segment(audio_segment)
            if transcription and len(transcription) > 2:
                print(f"You said: {transcription}")
                self.messages.append({'role': 'user', 'content': transcription})
                self._get_llm_response_stream(play_audio=True)
            else:
                print("Could not understand, or speech was too short. Please try again.")
        else:
            print("No audio recorded.")

    def run_text_to_text(self):
        """Full pipeline: Text In -> LLM -> Text Out."""
        print("\n--- Mode: Text-to-Text ---")
        try:
            text_input = input("You: ")
            if text_input:
                self.messages.append({'role': 'user', 'content': text_input})
                self._get_llm_response_stream(play_audio=False)
        except (EOFError, KeyboardInterrupt):
            print() # Move to next line after input prompt

    def run_speech_to_llm_to_text(self):
        """Full pipeline: Voice In -> LLM -> Text Out."""
        print("\n--- Mode: Speech-to-LLM-to-Text ---")
        audio_segment = self._record_single_utterance()
        if audio_segment is not None and audio_segment.size > 0:
            transcription = self._transcribe_audio_segment(audio_segment)
            if transcription and len(transcription) > 2:
                print(f"You said: {transcription}")
                self.messages.append({'role': 'user', 'content': transcription})
                self._get_llm_response_stream(play_audio=False)
            else:
                print("Could not understand, or speech was too short. Please try again.")
        else:
            print("No audio recorded.")

    def run_text_to_llm_to_speech(self):
        """Full pipeline: Text In -> LLM -> Voice Out."""
        print("\n--- Mode: Text-to-LLM-to-Speech ---")
        try:
            text_input = input("You: ")
            if text_input:
                self.messages.append({'role': 'user', 'content': text_input})
                self._get_llm_response_stream(play_audio=True)
        except (EOFError, KeyboardInterrupt):
            print() # Move to next line after input prompt

    def run_speech_to_text_direct(self):
        """Direct transcription: Voice In -> Text Out."""
        print("\n--- Mode: Speech-to-Text (Transcription) ---")
        audio_segment = self._record_single_utterance()
        if audio_segment is not None and audio_segment.size > 0:
            transcription = self._transcribe_audio_segment(audio_segment)
            if transcription:
                print(f"\nTranscription: {transcription}")
            else:
                print("\nCould not transcribe the audio.")
        else:
            print("No audio recorded.")

    def run_text_to_speech_direct(self):
        """Direct synthesis: Text In -> Voice Out."""
        print("\n--- Mode: Text-to-Speech (Synthesis) ---")
        try:
            text_input = input("Enter Swahili text to speak: ")
            if text_input:
                print("Generating audio...")
                audio = self.generate_audio(text_input)
                print("Playing audio...")
                self.play_audio(audio)
        except (EOFError, KeyboardInterrupt):
            print() # Move to next line after input prompt


def main():
    try:
        weebo = Weebo()
        
        while not weebo.shutdown_event.is_set():
            print("\n" + "="*15 + " CHAGUA HALI (CHOOSE A MODE) " + "="*15)
            print("\n--- Mazungumzo Kamili (Full Conversation) ---")
            print("1. Sauti -> LLM -> Sauti (Speech-to-Speech)")
            print("2. Maandishi -> LLM -> Maandishi (Text-to-Text)")
            
            print("\n--- Mseto (Hybrid) ---")
            print("3. Sauti -> LLM -> Maandishi (Speech-to-LLM-to-Text)")
            print("4. Maandishi -> LLM -> Sauti (Text-to-LLM-to-Speech)")

            print("\n--- Zana za Moja kwa Moja (Direct Tools) ---")
            print("5. Sauti -> Maandishi (Transcription Only)")
            print("6. Maandishi -> Sauti (Synthesis Only)")
            
            print("\n7. Ondoka (Exit)")
            print("="*55)
            
            choice = input("Weka chaguo lako (Enter your choice): ")

            if choice == '1':
                weebo.run_speech_to_speech()
            elif choice == '2':
                weebo.run_text_to_text()
            elif choice == '3':
                weebo.run_speech_to_llm_to_text()
            elif choice == '4':
                weebo.run_text_to_llm_to_speech()
            elif choice == '5':
                weebo.run_speech_to_text_direct()
            elif choice == '6':
                weebo.run_text_to_speech_direct()
            elif choice == '7':
                print("Kwaheri!")
                weebo.shutdown_event.set()
            else:
                print("Chaguo batili. Tafadhali jaribu tena. (Invalid choice. Please try again.)")

    except (KeyboardInterrupt, EOFError):
        print("\nApplication shutting down.")
    except Exception as e:
        print(f"An unexpected error occurred in main: {e}")
    finally:
        print("Application has shut down.")


if __name__ == "__main__":
    main()
