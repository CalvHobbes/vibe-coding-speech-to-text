# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import copy_metadata, collect_data_files, collect_submodules

block_cipher = None


a = Analysis(
    ['mcp_speech_to_text_server/main.py'],
    pathex=[],
    binaries=[],
    datas=[
        ('mcp_tool_env/lib/python3.13/site-packages/whisper/assets', 'whisper/assets'),
        *copy_metadata('fastmcp'),
        *collect_data_files('fakeredis'),
        *collect_data_files('tiktoken'),
    ],
    hiddenimports=[
        'sounddevice._sounddevice',
        'lupa.lua51',
        'tiktoken_ext',
        *collect_submodules('tiktoken_ext'),
    ],
    hookspath=[],
    runtime_hooks=[],
    excludes=[],
    noarchive=True,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='mcp-speech-to-text-server',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='mcp-speech-to-text-server'
) 
