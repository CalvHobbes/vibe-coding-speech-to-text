#!/usr/bin/env python3
"""
MCP Server for Speech-to-Text using Whisper and FastMCP with Voice Activity Detection (VAD)
"""

import os
import sys
import tempfile
import time
import logging
import base64
import binascii
from contextlib import asynccontextmanager
from typing import Optional

import anyio
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
from fastmcp import FastMCP
import mcp.types as types
from mcp.shared.message import SessionMessage

# --- Configuration ---
MODEL_TYPE = "medium"
SAMPLE_RATE = 16000  # Whisper models are trained on 16kHz audio
CHANNELS = 1
VAD_MODE = 3  # 0: very sensitive, 3: very aggressive
FRAME_DURATION = 30  # ms
SILENCE_TIMEOUT = 3.0  # seconds of silence to consider end of speech
MIN_AUDIO_AMPLITUDE_THRESHOLD = 0.05 # Minimum amplitude to consider audio as speech
LOG_FILE = os.getenv("MCP_LOG_FILE", "mcp_speech_to_text.log")
LOG_LEVEL = os.getenv("MCP_LOG_LEVEL", "INFO").upper()

def _configure_logging() -> logging.Logger:
    logger = logging.getLogger("mcp_speech_to_text")
    if logger.handlers:
        return logger
    logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(LOG_FILE)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger

LOGGER = _configure_logging()

# Whisper model is loaded lazily on first use
WHISPER_MODEL = None

def _load_whisper_model():
    global WHISPER_MODEL
    if WHISPER_MODEL is not None:
        return WHISPER_MODEL
    try:
        import torch
        import whisper
        # Determine the device (GPU if available, otherwise CPU)
        # mps doesn't work well with whisper, so we use cpu
        device = "cuda" if torch.cuda.is_available() else "cpu"
        LOGGER.info("Loading Whisper model '%s' on %s.", MODEL_TYPE, device)
        WHISPER_MODEL = whisper.load_model(MODEL_TYPE, device=device)
        LOGGER.info("Whisper model loaded.")
        return WHISPER_MODEL
    except Exception as e:
        LOGGER.exception("Error loading Whisper model.")
        return None

# Create the FastMCP server instance for the "speech" service
mcp = FastMCP("speech")


@asynccontextmanager
async def _mixed_stdio_server():
    """
    Stdio transport that supports both newline-delimited JSON-RPC and
    Content-Length framed JSON-RPC (LSP-style).
    """
    read_stream_writer: MemoryObjectSendStream[SessionMessage | Exception]
    read_stream: MemoryObjectReceiveStream[SessionMessage | Exception]
    write_stream: MemoryObjectSendStream[SessionMessage]
    write_stream_reader: MemoryObjectReceiveStream[SessionMessage]

    read_stream_writer, read_stream = anyio.create_memory_object_stream(0)
    write_stream, write_stream_reader = anyio.create_memory_object_stream(0)

    use_content_length: bool | None = None

    async def _stdin_readline() -> bytes:
        return await anyio.to_thread.run_sync(sys.stdin.buffer.readline)

    async def _stdin_readexact(nbytes: int) -> bytes:
        return await anyio.to_thread.run_sync(sys.stdin.buffer.read, nbytes)

    async def _stdout_write(data: bytes) -> None:
        await anyio.to_thread.run_sync(sys.stdout.buffer.write, data)
        await anyio.to_thread.run_sync(sys.stdout.buffer.flush)

    async def stdin_reader():
        nonlocal use_content_length
        try:
            async with read_stream_writer:
                while True:
                    line = await _stdin_readline()
                    if not line:
                        break
                    if line.startswith(b"Content-Length:"):
                        try:
                            length = int(line.split(b":", 1)[1].strip())
                        except ValueError:
                            continue
                        # Consume the remaining headers.
                        while True:
                            header_line = await _stdin_readline()
                            if not header_line or header_line in (b"\r\n", b"\n"):
                                break
                        body = await _stdin_readexact(length)
                        if not body:
                            break
                        use_content_length = True
                        try:
                            message = types.JSONRPCMessage.model_validate_json(body)
                        except Exception as exc:
                            await read_stream_writer.send(exc)
                            continue
                        await read_stream_writer.send(SessionMessage(message))
                    else:
                        line = line.strip()
                        if not line:
                            continue
                        if use_content_length is None:
                            use_content_length = False
                        try:
                            message = types.JSONRPCMessage.model_validate_json(line)
                        except Exception as exc:
                            await read_stream_writer.send(exc)
                            continue
                        await read_stream_writer.send(SessionMessage(message))
        except anyio.ClosedResourceError:
            await anyio.lowlevel.checkpoint()

    async def stdout_writer():
        nonlocal use_content_length
        try:
            async with write_stream_reader:
                async for session_message in write_stream_reader:
                    json_str = session_message.message.model_dump_json(
                        by_alias=True, exclude_none=True
                    )
                    if use_content_length:
                        body = json_str.encode("utf-8")
                        header = f"Content-Length: {len(body)}\r\n\r\n".encode("utf-8")
                        await _stdout_write(header + body)
                    else:
                        await _stdout_write((json_str + "\n").encode("utf-8"))
        except anyio.ClosedResourceError:
            await anyio.lowlevel.checkpoint()

    async with anyio.create_task_group() as tg:
        tg.start_soon(stdin_reader)
        tg.start_soon(stdout_writer)
        yield read_stream, write_stream

def record_audio_vad() -> Optional["np.ndarray"]:
    """
    Records audio from the default microphone using VAD to detect speech start and end.
    The recording stops after a period of silence.
    Returns a numpy array of the recorded audio.
    """
    import numpy as np
    import sounddevice as sd
    import webrtcvad
    # Initialize the VAD with the configured mode
    vad = webrtcvad.Vad(VAD_MODE)
    # Calculate frame length in samples
    frame_length = int(SAMPLE_RATE * FRAME_DURATION / 1000)
    # Calculate silence limit in frames
    silence_limit = int(SILENCE_TIMEOUT * 1000 / FRAME_DURATION)
    audio_buffer = [] # Buffer to store recorded audio frames
    silence_counter = 0 # Counter for consecutive silence frames
    speech_started = False # Flag to indicate if speech has been detected
    start_time = time.time() # To track overall recording duration without speech

    def callback(indata, frames, time_info, status):
        """
        Callback function for sounddevice.InputStream.
        Processes incoming audio data for VAD and buffering.
        
        Only append `indata` to `audio_buffer` when `is_speech` is True.
        When `is_speech` is False, we only increment `silence_counter` if `speech_started` is True.
        This prevents buffering large segments of silence when speech is not present.
        """
        nonlocal silence_counter, speech_started
        LOGGER.debug("Callback triggered.")
        
        # Convert incoming float32 audio data to 16-bit PCM bytes, required by webrtcvad
        pcm_data = (indata[:, 0] * 32768).astype(np.int16).tobytes()
        
        # Check if the current frame contains speech
        is_speech = vad.is_speech(pcm_data, SAMPLE_RATE)
        
        if LOGGER.isEnabledFor(logging.DEBUG):
            LOGGER.debug(
                "Is speech: %s, Silence counter: %s, Speech started: %s, Max amplitude: %.4f",
                is_speech,
                silence_counter,
                speech_started,
                np.max(np.abs(indata)),
            )
        
        if is_speech:
            # If speech is detected, reset silence counter and add the speech frame to buffer
            if not speech_started:
                LOGGER.debug("Speech started.")
            audio_buffer.append(indata.copy()) # Append actual speech frame
            silence_counter = 0 # Reset silence counter as speech is detected
            speech_started = True
        else: # Current frame is not speech
            if speech_started: # If speech was previously detected
                silence_counter += 1 # Increment silence counter
                # IMPORTANT: We DO NOT append `indata.copy()` here.
                # This ensures that only speech frames are buffered, minimizing silent audio passed to Whisper.
            # If speech_started is False and current frame is not speech, do nothing (wait for speech).

    # Start the audio input stream
    LOGGER.info("Starting microphone stream for VAD recording.")
    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, dtype='float32', blocksize=frame_length, callback=callback):
            LOGGER.debug("Listening for speech.")
            
            # Keep the stream open until silence limit is reached after speech has started
            # or until speech is detected for the first time.
            while True:
                sd.sleep(FRAME_DURATION) # Sleep for the duration of one frame
                if speech_started and silence_counter >= silence_limit:
                    LOGGER.debug("Silence limit reached, ending recording.")
                    break
                # If speech hasn't started, and we're not accumulating silence, just keep sleeping
                # The loop will break only when speech_started is true AND silence_counter hits the limit.
    except Exception as e:
        LOGGER.exception("Error during audio recording.")
        return np.zeros((1, CHANNELS), dtype=np.float32) # Return empty array on error
    finally:
        LOGGER.info("Stopped microphone stream for VAD recording.")

    # Concatenate all recorded audio frames if any were captured
    if audio_buffer:
        LOGGER.debug("Recorded audio buffer length: %s", len(audio_buffer))
        return np.concatenate(audio_buffer, axis=0)
    else:
        LOGGER.debug("No audio recorded.")
        return None # Changed from np.zeros to None

def capture_audio() -> Optional[str]:
    """
    Handles microphone input capture and saves it to a temporary WAV file.
    Returns the path to the generated audio file or None if no valid audio captured.
    """
    import numpy as np
    import scipy.io.wavfile as wav

    LOGGER.info("capture_audio invoked.")
    try:
        # Record audio using VAD
        audio_data = record_audio_vad()
        if audio_data is None:
            LOGGER.info("No audio captured from microphone.")
            return None
        
        LOGGER.info("Captured audio frames: %s", audio_data.shape[0])

        # Check if any significant audio was recorded
        if audio_data.size > 0 and np.max(np.abs(audio_data)) > MIN_AUDIO_AMPLITUDE_THRESHOLD:
            # Create a temporary WAV file to save the recorded audio
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmpfile:
                output_filename = tmpfile.name
                # Write the audio data to the temporary WAV file
                wav.write(output_filename, SAMPLE_RATE, audio_data)
            LOGGER.info("Wrote temporary WAV file: %s", output_filename)
            return output_filename
        else:
            LOGGER.info("No speech detected after VAD/threshold checks.")
            return None

    except Exception as e:
        LOGGER.exception("Error during audio capture.")
        return None

def run_transcribe(audio_file_path: str) -> str:
    """
    Performs transcription on the provided audio file path.
    Returns the transcription result.
    """
    if not audio_file_path or not os.path.exists(audio_file_path):
        return "Error: Invalid audio file path."

    try:
        # Get the loaded Whisper model
        model = _load_whisper_model()
        if model is None:
            return "Error: Whisper model failed to load."
            
        # Transcribe the audio file using Whisper
        result = model.transcribe(audio_file_path)
        transcribed_text = result["text"]
        LOGGER.info("Transcription complete (%s chars).", len(transcribed_text))
        return transcribed_text
    except Exception as e:
        LOGGER.exception("Error during transcription.")
        return f"Error: {e}"

def run_speech_to_text() -> str:
    """
    Listens to the user's speech, transcribes it using Whisper, and returns the text.
    Debug output is controlled by MCP_LOG_LEVEL=DEBUG.
    """
    LOGGER.info("speech_to_text invoked.")
    output_filename = None
    transcribed_text = ""

    try:
        output_filename = capture_audio()
        
        if output_filename:
            transcribed_text = run_transcribe(output_filename)
        else:
            transcribed_text = "No speech detected."
        
        return transcribed_text
    except Exception as e:
        LOGGER.exception("Error in speech_to_text pipeline.")
        return f"Error: {e}"
    finally:
        # Ensure the temporary audio file is removed
        if output_filename and os.path.exists(output_filename):
            try:
                os.remove(output_filename)
                LOGGER.info("Removed temporary WAV file: %s", output_filename)
            except Exception:
                LOGGER.exception("Failed to remove temporary file: %s", output_filename)

#Noticed that Cursor sometimes doesn't load the tool if there are no parameters.
@mcp.tool()
def speech_to_text(_: str = "") -> str:
    """
    MCP tool for microphone speech-to-text. Use this to listen to the user's speech
    and get the transcription.

    Input schema:
    - _ (optional): placeholder string, ignored

    Example:
    {
      "_": ""
    }
    """
    return run_speech_to_text()

@mcp.tool()
def transcribe_audio_file(audio_path: str) -> str:
    """
    MCP tool for transcribing an audio file from a local file path.

    Input schema:
    - audio_path (required): absolute or workspace-relative path to an audio file

    Example:
    {
      "audio_path": "/Users/priya/Documents/audiotools/example.wav"
    }
    """
    if not audio_path:
        LOGGER.warning("Missing required field 'audio_path' in transcribe_audio_path.")
        return "Error: Missing required field 'audio_path'."
    if not os.path.exists(audio_path):
        LOGGER.warning("Audio path does not exist: %s", audio_path)
        return "Error: Audio file not found."
    return run_transcribe(audio_path)


async def _run_mcp_stdio():
    from fastmcp.server.server import NotificationOptions
    from fastmcp.server.tasks.capabilities import get_task_capabilities
    from fastmcp.utilities.cli import log_server_banner
    from fastmcp.utilities.logging import get_logger, temporary_log_level

    LOGGER.info("Starting speech-to-text MCP server.")
    log_server_banner(server=mcp)
    logger = get_logger(__name__)

    with temporary_log_level(None):
        async with mcp._lifespan_manager():
            async with _mixed_stdio_server() as (read_stream, write_stream):
                logger.info("Starting MCP server %r with transport 'stdio'", mcp.name)
                experimental_capabilities = get_task_capabilities()
                await mcp._mcp_server.run(
                    read_stream,
                    write_stream,
                    mcp._mcp_server.create_initialization_options(
                        notification_options=NotificationOptions(tools_changed=True),
                        experimental_capabilities=experimental_capabilities,
                    ),
                )


if __name__ == "__main__":
    # Run the FastMCP server with stdio framing auto-detect.
    anyio.run(_run_mcp_stdio)
