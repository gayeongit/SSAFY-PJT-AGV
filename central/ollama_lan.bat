@echo off
rem 12/21: let the Raspberry Pi central server use this PC's Ollama (qwen3:1.7b) over the LAN.
rem Keep this window open while the chatbot is used. Close it to stop.
taskkill /f /im "ollama app.exe" >nul 2>&1
taskkill /f /im ollama.exe >nul 2>&1
set OLLAMA_HOST=0.0.0.0:11434
set OLLAMA_KEEP_ALIVE=30m
echo.
echo This PC IP address (put it in data/live/llm.json on the Raspberry Pi):
ipconfig | findstr /c:"IPv4"
echo.
echo If Windows asks about the firewall, press Allow.
echo Keep this window open. Close it to stop Ollama.
echo.
ollama serve
