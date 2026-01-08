# MCP Speech-to-Text Server

This project provides an MCP (Model Context Protocol) server for Speech-to-Text using OpenAI Whisper, FastMCP, and Voice Activity Detection (VAD). It allows MCP clients to send speech data for real-time transcription.

Once this MCP server is added to a vibe coding IDE like Cursor, the user can talk to the Cursor agent instead of typing.

## MCP Tools
- `speech_to_text`: Records from the default microphone and returns a transcript.
- `transcribe_audio_path`: Accepts a local file path to an audio file for transcription.

## Features
- Real-time speech-to-text transcription using Whisper
- Voice Activity Detection for efficient audio processing
- FastMCP integration for seamless communication with MCP clients

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/CalvHobbes/vibe-coding-speech-to-text
cd audiotools
```

### 2. Create and Activate a Virtual Environment (Recommended)
```bash
python3 -m venv mcp_tool_env
source mcp_tool_env/bin/activate
```

### 3. Install FFmpeg (Required for Whisper)
**On macOS (using Homebrew):**
```bash
brew install ffmpeg
```
**On Ubuntu/Debian:**
```bash
sudo apt-get install ffmpeg
```
**On Windows:**
Download from [FFmpeg official site](https://ffmpeg.org/download.html) and add to your PATH.

### 4. Install Python Dependencies
```bash
pip install .
```


## MCP Configuration


```json
{
  "speech-to-text": {
  "command": "<path to start-mcp-server.sh>",
  "args": [],
  "disabled": false,
  "env": {
    "MCP_LOG_FILE": "<path to log file if you want it to log>"
  }
}
}
```


### Notes
The configuration has been tested for the following tools:
- Cursor
- Google Antigravity
- Windsurf
- Codex (VS Code Extension & CLI)

In all cases with the IDE tools, I had to kickstat the chat with an initial message and the agent would then start the tool to listen further.

#### Windsurf
* Windsurf uses Content-Length framed JSON-RPC over stdio, so the server includes a mixed stdio transport that accepts both Content-Length framing and newline-delimited JSON.
Content-Length framing (LSP-style) sends headers like `Content-Length: N` followed by a blank line and exactly `N` bytes of JSON. This lets clients stream messages without relying on newlines in the payload. Some MCP clients instead send one JSON object per line. The mixed transport auto-detects the incoming format and replies in the same framing.

* It can be very picky about custom python paths etc. so it's best to use a shell script that launches the server with the correct environment. This is why the it is configured to use a shell script to launch the server. It's also why we've used the shell script for other tools below (for consistency), although Cursor, Anti Gravity, and Codex had no issues using a custom Python path as the command and the py file path as the args.

#### Codex
* You would need to tell the Codex CLI to actually run the tool when you need it. Also, unlike some of the other IDE tools, it can't re-run it on its own after a turn.

* After I dropped an 'AGENTS.md' file in my workspace that had rules to use the tool, Codex in VS Code was able to understand that it needed to run the tool to receive instructions from me. It wasn't very good with re-running the tool after a turn though.


#### Google Antigravity
I was pleasantly surprised with how well Antigravity was able to folloe my instructions. It was the most consistent with using the tool every time it needed to wait for my inputs, across turns.

### Voice Control Rules
To enable voice control within Cursor, you can configure a project specific rule such as the one in .cursor/voice_control_rules.mdc. Similar rules can be created for other tools (e.g. Agents.md for Codex, Windsurf Rules)


## Microphone Test Utility (`mic_test.py`)
The `mic_test.py` script is a simple utility to test your microphone setup. It records a short audio snippet and plays it back. To use it, simply run:
```bash
python mic_test.py
```

## Logging
By default, logs are written to `mcp_speech_to_text.log` in the repo root.

Environment variables:
- `MCP_LOG_FILE`: Override the log file path.
- `MCP_LOG_LEVEL`: Logging level (default `INFO`).

## Microphone Input
The server uses the system default microphone input. Set your preferred input device in macOS System Settings (or your OS equivalent).

## Troubleshooting Microphone Access
- Ensure your terminal or IDE has microphone permission in macOS Settings → Privacy & Security → Microphone.
- If using VS Code, run the command from the integrated terminal so it inherits VS Code’s mic permission.
- Set macOS Mic Mode to Standard if Voice Isolation is filtering your input.

## Requirements
- Python 3.8+
- `torch`
- `sounddevice`
- `numpy`
- `scipy`
- `openai-whisper`
- `fastmcp`
- `webrtcvad`
- `FFmpeg` (for Whisper)

## License
MIT

---

For questions or contributions, please open an issue or pull request on GitHub.

## My Observations
- I'm using a local Whisper medium model on my Mac (Apple M2 Pro/16 GB), so it was a little slow for sure
- It was very interesting to see what the Whisper model returned when I didn't speak - most times it returned "Thanks for watching", sometimes the equivalent of that in Chinese! Once, it returned "MBC 뉴스 김수근입니다", which is Korean for ""This is MBC News, Kim Soo-geun.". I get the model hallucinating to return "Thanks for watching", as that's apparently a very frequent phrase it saw in its training set, but the other two are rather intriguing.
