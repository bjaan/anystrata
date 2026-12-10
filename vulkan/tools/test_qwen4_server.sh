#!/bin/bash
# Test script for Qwen4-35B-A3B server

echo "=== Qwen4-35B-A3B Server Test ==="
echo ""
echo "Server is running on PID 106201"
echo "Max context: 64 tokens"
echo ""
echo "To test the server, you can use curl or any HTTP client."
echo ""
echo "Example using curl (if the server uses HTTP):"
echo "  curl -X POST http://localhost:8080/generate \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '{\"prompt\": \"Hello, how are you?\", \"max_tokens\": 10}'"
echo ""
echo "Or if it uses a different protocol, check the server documentation."
echo ""
echo "Server log location: /tmp/qwen4_server.log"
echo ""
echo "To stop the server:"
echo "  kill 106201"
echo ""
echo "=== Server Status ==="
tail -3 /tmp/qwen4_server.log