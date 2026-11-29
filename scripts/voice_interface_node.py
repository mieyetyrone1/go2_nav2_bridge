#!/usr/bin/env python3
import io
import os
import re
import json
import math
import time
import wave
import ctypes
import struct
import urllib.request
import subprocess
import tempfile
import threading
import audioop

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from unitree_go.msg import AudioData
from go2_nav2_bridge.action import ExecuteCognitiveIntent
from collections import deque


def resample_to_16k(pcm_bytes, src_rate):
    if src_rate == 16000 or len(pcm_bytes) < 4:
        return pcm_bytes
    samples = struct.unpack(f'<{len(pcm_bytes)//2}h', pcm_bytes[:(len(pcm_bytes)//2)*2])
    out_len = int(len(samples) * 16000 / src_rate)
    resampled = [
        samples[min(int(i * src_rate / 16000), len(samples) - 1)]
        for i in range(out_len)
    ]
    return struct.pack(f'<{len(resampled)}h', *resampled)


class OpusDecoder:
    def __init__(self, sample_rate=16000, channels=1):
        self.lib = ctypes.CDLL('libopus.so.0')
        self.lib.opus_decoder_create.restype = ctypes.c_void_p
        self.lib.opus_decoder_create.argtypes = [
            ctypes.c_int32, ctypes.c_int, ctypes.POINTER(ctypes.c_int)
        ]
        self.lib.opus_decode.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int16), ctypes.c_int, ctypes.c_int
        ]
        err = ctypes.c_int(0)
        self.dec = self.lib.opus_decoder_create(sample_rate, channels, ctypes.byref(err))
        self.buf = (ctypes.c_int16 * 960)()

    def decode(self, opus_bytes):
        n = self.lib.opus_decode(self.dec, opus_bytes, len(opus_bytes), self.buf, 960, 0)
        return ctypes.string_at(self.buf, n * 2) if n > 0 else b''

class VoiceInterfaceNode(Node):
    def __init__(self):
        super().__init__('voice_interface_node')
        self.declare_parameter('input_mode', 'voice')
        self.declare_parameter('enable_speaker', False)
        self.input_mode = self.get_parameter('input_mode').get_parameter_value().string_value.strip().lower()
        self.enable_speaker = self.get_parameter('enable_speaker').get_parameter_value().bool_value

        if self.input_mode != 'voice':
            self.get_logger().info(f"Input mode is '{self.input_mode}'. Voice listener disabled; use CLI action commands.")
            return

        self.opus = OpusDecoder(16000, 1)
        self.wake_re = re.compile(
            r'\b(hey|hi|okay|a)\s+(t[\s-]*boy|tboy|tea[\s-]*boy|tee[\s-]*boy|t[\s-]*roy)\b',
            re.I
        )
        self.awake = False
        self.is_speaking = False
        self.goal_active = False

        # Adaptive VAD state (learns fan noise floor in first 1.5s)
        self.noise_rms = 400.0
        self.speech_buf = bytearray()
        self.pre_roll = deque(maxlen=20)
        self.in_speech = False
        self.silence_frames = 0

        self._start_whisper_server()
        self.speaker_pub = self.create_publisher(AudioData, '/audioreceiver', 10)
        self.mic_sub = self.create_subscription(AudioData, '/audiosender', self.on_audio, 10)
        self.action_client = ActionClient(self, ExecuteCognitiveIntent, '/execute_cognitive_intent')
        self.get_logger().info("VoiceInterfaceNode (Whisper CUDA) ready. Say 'Hey Tboy...'")

    def _start_whisper_server(self):
        srv = os.path.expanduser('~/whisper.cpp/build/bin/whisper-server')
        mdl = os.path.expanduser('~/whisper.cpp/models/ggml-base.en.bin')
        self.whisper_proc = subprocess.Popen(
            [srv, '-m', mdl, '--port', '8088', '--host', '0.0.0.0'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        time.sleep(2.5)

    def speak(self, text):
        if not self.enable_speaker:
            return
        threading.Thread(target=self._speak_worker, args=(text,), daemon=True).start()

    def _speak_worker(self, text):
        self.is_speaking = True
        try:
            # Play 2 rising tones on arrival, 1 tone on wake/command accepted
            tones = [523.25, 659.25] if "arrived" in text.lower() else [440.0]
            sr = 16000
            for freq in tones:
                samples = [
                    int(12000 * math.sin(2.0 * math.pi * freq * i / sr))
                    for i in range(int(sr * 0.25))
                ]
                pcm = struct.pack(f'<{len(samples)}h', *samples)
                for i in range(0, len(pcm), 640):
                    msg = AudioData(
                        time_frame=int(time.time() * 1000),
                        data=list(pcm[i:i + 640].ljust(640, b'\x00'))
                    )
                    self.speaker_pub.publish(msg)
                    time.sleep(0.02)
                time.sleep(0.08)
            time.sleep(0.25)
        finally:
            self.is_speaking = False

    def on_audio(self, msg):
        if self.is_speaking or self.goal_active:
            return
        pcm = self.opus.decode(bytes(msg.data))
        if len(pcm) < 4:
            return
        samples = struct.unpack(f'<{len(pcm)//2}h', pcm)
        rms = math.sqrt(sum(s * s for s in samples) / len(samples))

        if not self.in_speech:
            self.noise_rms = 0.95 * self.noise_rms + 0.05 * rms
            self.pre_roll.append(pcm)
            if rms > max(self.noise_rms * 1.7, 500.0):
                self.in_speech = True
                self.silence_frames = 0
                self.speech_buf = bytearray(b''.join(self.pre_roll))
                self.pre_roll.clear()
        else:
            self.speech_buf.extend(pcm)
            if rms < max(self.noise_rms * 1.4, 420.0):
                self.silence_frames += 1
                if self.silence_frames >= 35:
                    self.in_speech = False
                    if len(self.speech_buf) > 16000:
                        threading.Thread(
                            target=self._transcribe_worker,
                            args=(bytes(self.speech_buf),),
                            daemon=True
                        ).start()
                    self.speech_buf.clear()
            else:
                self.silence_frames = 0

    def _transcribe_worker(self, pcm_bytes):
        buf = io.BytesIO()
        with wave.open(buf, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm_bytes)
        boundary = '----WhisperBoundary'
        body = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
            f'Content-Type: audio/wav\r\n\r\n'.encode() + buf.getvalue() +
            f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="prompt"\r\n\r\n'
            f'Hey Tboy, go find the cardboard box.\r\n--{boundary}--\r\n'.encode()
        )
        req = urllib.request.Request(
            'http://192.168.123.18:8088/inference',
            data=body,
            headers={'Content-Type': f'multipart/form-data; boundary={boundary}'}
        )
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                text = json.loads(resp.read().decode()).get('text', '').strip()
            self._handle_transcript(text)
        except Exception as e:
            self.get_logger().warn(f"Whisper error: {e}")

    def _handle_transcript(self, text):
        if not text or text.startswith('['):
            return
        self.get_logger().info(f"[STT] Heard: '{text}'")
        m = self.wake_re.search(text)
        if m:
            cmd = text[m.end():].strip(" ,.!?")
            if cmd:
                self.awake = False
                self.dispatch_command(cmd)
            else:
                self.awake = True
                self.speak("Yes? What should I do?")
        elif self.awake:
            self.awake = False
            self.dispatch_command(text.strip(" ,.!?"))

    def dispatch_command(self, cmd):
        if not self.action_client.wait_for_server(timeout_sec=2.0):
            self.get_logger().error("Action server /execute_cognitive_intent not available")
            self.speak("My navigation brain is not running yet.")
            return
        self.goal_active = True
        self.speak(f"Okay, {cmd}")
        goal = ExecuteCognitiveIntent.Goal(command=cmd)
        self.action_client.send_goal_async(goal).add_done_callback(self._on_goal_response)

    def _on_goal_response(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.goal_active = False
            self.speak("I could not start that command.")
            return
        goal_handle.get_result_async().add_done_callback(self._on_result)

    def _on_result(self, future):
        self.goal_active = False
        res = future.result().result
        if res.success:
            target = res.extracted_target or "the target"
            self.speak(f"I have arrived at {target}.")
        else:
            self.speak(res.message or "I could not complete that task.")


def main(args=None):
    rclpy.init(args=args)
    node = VoiceInterfaceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if hasattr(node, 'whisper_proc'):
            node.whisper_proc.terminate()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()



