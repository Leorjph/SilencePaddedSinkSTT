import time
import wave
import discord
from discord.ext import voice_recv
from pydub import AudioSegment
import vosk
import json
import threading
import asyncio
import queue
import gc

vosk.SetLogLevel(-1)

FRAMERATE = 48000
SAMPLEWIDTH = 2
NCHANNELS = 2
BYTES_PER_SECOND = FRAMERATE * SAMPLEWIDTH * NCHANNELS
PACKETSIZE = 0.02
MAX_CHUNK_SIZE = 45000000
VOSK_SAMPLERATE = 16000
STT_MODEL_PATH = '.\\STT_models\\stt_model'

class SilencePaddedSink(voice_recv.AudioSink):
    def __init__(self, save_path, bot, finished_event : asyncio.Event, counter='', ctx=None, channel=None, vosk_model_path = STT_MODEL_PATH):
        super().__init__()
        self.start_time = None
        self.user_sessions = {}
        self.save_path = save_path
        self.counter = counter
        self.vosk_sessions = {}
        self.vosk_model = vosk.Model(vosk_model_path)
        self.bot = bot
        self.ctx = ctx
        self.channel = channel
        self.finished_event = finished_event
        
        self.audio_queue = queue.Queue()
        self.running = True
        self.skip_vosk = False
        self.cleaned = False
        
        self.processing_thread = threading.Thread(target=self._processor, daemon=True)
        self.processing_thread.start()
        
    def wants_opus(self) -> bool:
        return False
        
    def write(self, user, data: voice_recv.VoiceData):
        if user is None:
            return
            
        if self.start_time is None:
            self.start_time = time.time()   # Set global start time
        current_time = time.time()
            
        self.audio_queue.put((user, data, current_time))
            
            
    def _processor(self):
        while self.running or not self.audio_queue.empty():
            try:
                user, data, current_time = self.audio_queue.get(timeout=1)  # Wait for data from the queue with a timeout
            except queue.Empty:
                continue
            elapsed_time = current_time - self.start_time
            
            if user.id not in self.user_sessions:
                f = wave.open(f"{self.save_path}\\temp_audio_{self.counter}_{user.id}.wav", "wb")
                f.setnchannels(NCHANNELS)
                f.setsampwidth(SAMPLEWIDTH)
                f.setframerate(FRAMERATE)
                
                self.user_sessions[user.id] = {
                    'file': f,
                    'seconds_written': 0.0,
                    'last_audio_start': elapsed_time
                }
                self._pad_silence(self.user_sessions[user.id], elapsed_time)    # Pad beginning of audio with silence to align with global start time
                
                self.vosk_sessions[user.id] = vosk.KaldiRecognizer(self.vosk_model, VOSK_SAMPLERATE)
                
            session = self.user_sessions[user.id]
            empty_time = elapsed_time - session['seconds_written']
            audio_time = elapsed_time - session['last_audio_start']
            
            padded_data = data.pcm
            if empty_time > PACKETSIZE:
                silence = self._pad_silence(session, empty_time)
                if silence:
                    silence_capped = silence[-int(BYTES_PER_SECOND*0.2):] # Max 0.2 seconds of silence passed to the voice recognizer
                    padded_data = silence_capped + data.pcm
                
            session['file'].writeframes(data.pcm)
            
            packet_duration = len(data.pcm)/BYTES_PER_SECOND
            session['seconds_written'] += packet_duration
                
            if not self.skip_vosk:
                audio_segment = AudioSegment(
                    data = padded_data,
                    sample_width = SAMPLEWIDTH,
                    frame_rate = FRAMERATE,
                    channels = NCHANNELS
                )
                
                audio_segment = audio_segment.set_frame_rate(VOSK_SAMPLERATE).set_channels(1)
                vosk_recognizer = self.vosk_sessions[user.id]
                text = None
                if vosk_recognizer.AcceptWaveform(audio_segment.raw_data):
                    result = json.loads(vosk_recognizer.Result())
                    session['last_audio_start'] = elapsed_time
                    text = result.get("text", "")
                elif audio_time > 5:
                    result = json.loads(vosk_recognizer.FinalResult())
                    vosk_recognizer.Reset()
                    session['last_audio_start'] = elapsed_time
                    text = result.get("text", "")
                if text:
                    # print(f"{user.display_name}: {text}")
                    self.bot.loop.call_soon_threadsafe(
                        self.bot.dispatch, 'voice_transcript', self.ctx, self.channel, user, text
                    )
            self.audio_queue.task_done()
        
            
    def _pad_silence(self, session, duration_seconds):
        if duration_seconds <= 0:
            return
            
        bytes_to_pad = int(duration_seconds * BYTES_PER_SECOND)
        bytes_to_pad = bytes_to_pad - (bytes_to_pad % 4)    # Ensure multiple of 4 to prevent channel swapping
        
        if bytes_to_pad > 0:
            silence = b'\x00' * bytes_to_pad
            session['file'].writeframes(silence)
            session['seconds_written'] += (bytes_to_pad / BYTES_PER_SECOND)
            return silence
            
    def cleanup(self):
        if self.cleaned:
            return
        self.cleaned = True
        self.running = False
        self.skip_vosk = True
        self.processing_thread.join()
        
        for session in self.user_sessions.values():
            session['file'].close()
        for session in self.user_sessions:
            del session
        for session in self.vosk_sessions:
            del session
        self.user_sessions.clear()
        self.vosk_sessions.clear()
        gc.collect()
        
        
        self.bot.loop.call_soon_threadsafe(
            self.finished_event.set
        )