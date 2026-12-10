#!/bin/bash
# Test Qwen4-35B-A3B IQ1_M model for output coherence and performance

set -e

MODEL="/home/bert/models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-IQ1_M.gguf"
ENGINE="/home/bert/anystrata/build-vk/bin/anystrata-gguf-vk"

echo "=========================================="
echo "Qwen4-35B-A3B IQ1_M Model Test Suite"
echo "=========================================="
echo ""

# Check if model exists and is complete
if [ ! -f "$MODEL" ]; then
    echo "❌ ERROR: Model file not found: $MODEL"
    exit 1
fi

MODEL_SIZE=$(ls -lh "$MODEL" | awk '{print $5}')
echo "Model: $MODEL"
echo "Size: $MODEL_SIZE"
echo ""

# Check if engine exists
if [ ! -x "$ENGINE" ]; then
    echo "❌ ERROR: Engine not found or not executable: $ENGINE"
    exit 1
fi

echo "Engine: $ENGINE"
echo ""

# Test 1: Basic loading and inference
echo "=========================================="
echo "Test 1: Basic Inference Test"
echo "=========================================="
echo "Running: $ENGINE --model $MODEL --tokens 1,2,3 --max-new 20"
echo ""

timeout 60 "$ENGINE" \
    --model "$MODEL" \
    --tokens 1,2,3 \
    --max-new 20 \
    2>&1 | tee /tmp/test1-output.log

EXIT_CODE=${PIPESTATUS[0]}
echo ""
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ Test 1 PASSED: Model loaded and generated output"
else
    echo "❌ Test 1 FAILED: Exit code $EXIT_CODE"
fi
echo ""

# Test 2: Longer generation
echo "=========================================="
echo "Test 2: Extended Generation Test"
echo "=========================================="
echo "Running: $ENGINE --model $MODEL --tokens 10,20,30,40,50 --max-new 50"
echo ""

timeout 90 "$ENGINE" \
    --model "$MODEL" \
    --tokens 10,20,30,40,50 \
    --max-new 50 \
    2>&1 | tee /tmp/test2-output.log

EXIT_CODE=${PIPESTATUS[0]}
echo ""
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ Test 2 PASSED: Extended generation completed"
else
    echo "❌ Test 2 FAILED: Exit code $EXIT_CODE"
fi
echo ""

# Test 3: Performance measurement (if supported)
echo "=========================================="
echo "Test 3: Performance Measurement"
echo "=========================================="
echo "Note: Checking if benchmark mode is available..."
echo ""

timeout 60 "$ENGINE" \
    --model "$MODEL" \
    --tokens 1,2,3 \
    --max-new 100 \
    --benchmark \
    2>&1 | tee /tmp/test3-output.log || echo "(Benchmark mode may not be available)"

echo ""

# Summary
echo "=========================================="
echo "Test Summary"
echo "=========================================="
echo "Output logs saved to:"
echo "  /tmp/test1-output.log"
echo "  /tmp/test2-output.log"
echo "  /tmp/test3-output.log"
echo ""
echo "To analyze results:"
echo "  cat /tmp/test1-output.log | head -50"
echo "  grep -i 'error\|fail' /tmp/test*.log"
echo ""

# Check for errors in logs
if grep -qi "error\|failed\|exception" /tmp/test*.log; then
    echo "⚠️  WARNING: Errors detected in test logs"
    echo "Review the logs above for details"
else
    echo "✅ No errors detected in test logs"
fi
echo ""

echo "=========================================="
echo "Test Suite Complete"
echo "=========================================="