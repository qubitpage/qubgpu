#!/usr/bin/env python3
"""
Test chat quality and speed across all model variants.
Tests: base model, JSONL-trained, NDP-trained, NDP+CRC-trained
"""
import json, time, sys, subprocess

API = "http://localhost:8080"

PROMPTS = [
    "Write a Python function to check if a number is prime.",
    "Create a Python class for a binary search tree with insert and search methods.",
    "Write a function to reverse a linked list in Python.",
]

def curl_chat(prompt, max_tokens=200):
    """Send chat request and measure response time."""
    payload = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": False,
        "temperature": 0.7,
    })
    t0 = time.time()
    r = subprocess.run(
        ["curl", "-s", "-X", "POST", f"{API}/api/chat",
         "-H", "Content-Type: application/json", "-d", payload],
        capture_output=True, text=True, timeout=120,
    )
    elapsed = time.time() - t0
    try:
        data = json.loads(r.stdout)
        content = data.get("content", "")
        return content, elapsed
    except:
        return f"ERROR: {r.stdout[:200]}", elapsed

def load_model(base_model, adapter_path=""):
    """Load a model via API."""
    payload = f"base_model={base_model}"
    if adapter_path:
        payload += f"&model_path={adapter_path}"
    r = subprocess.run(
        ["curl", "-s", "-X", "POST", f"{API}/api/model/load",
         "-d", payload],
        capture_output=True, text=True, timeout=30,
    )
    data = json.loads(r.stdout)
    if not data.get("success"):
        print(f"  LOAD FAILED: {data}")
        return False
    # Wait for model to finish loading
    for _ in range(60):
        time.sleep(2)
        r2 = subprocess.run(
            ["curl", "-s", f"{API}/api/model/status"],
            capture_output=True, text=True, timeout=10,
        )
        status = json.loads(r2.stdout)
        if status.get("loaded") and not status.get("loading"):
            return True
    print("  TIMEOUT waiting for model load")
    return False

def score_response(response, prompt):
    """Simple quality scoring."""
    r = response.lower()
    score = 0.0
    if "def " in r or "class " in r: score += 0.3
    if "return " in r: score += 0.2
    if len(response) > 50: score += 0.2
    if "for " in r or "while " in r or "if " in r: score += 0.15
    if len(response) > 100: score += 0.15
    return round(score, 2)

def main():
    results = {}
    base_model = "/opt/qubgpu/models/qwen-1.5b-base"

    models = [
        ("Base (no adapter)", base_model, ""),
        ("JSONL-trained (200 steps)", base_model, "/opt/qubgpu/models/benchmark_jsonl_lora"),
        ("NDP-trained (200 steps)", base_model, "/opt/qubgpu/models/benchmark_ndp_lora"),
        ("NDP+CRC-trained (200 steps)", base_model, "/opt/qubgpu/models/benchmark_ndp_crc_lora"),
    ]

    for model_name, base, adapter in models:
        print(f"\n{'='*60}")
        print(f"Testing: {model_name}")
        print(f"{'='*60}")

        print(f"  Loading model...")
        if not load_model(base, adapter):
            print(f"  SKIP: Failed to load")
            continue

        model_results = []
        for prompt in PROMPTS:
            response, elapsed = curl_chat(prompt)
            quality = score_response(response, prompt)
            tokens = len(response.split())
            tps = tokens / elapsed if elapsed > 0 else 0
            print(f"  Prompt: {prompt[:50]}...")
            print(f"    Quality: {quality}, Time: {elapsed:.1f}s, Tokens: {tokens}, Speed: {tps:.1f} tok/s")
            print(f"    Response: {response[:150]}...")
            model_results.append({
                "prompt": prompt,
                "response": response[:300],
                "quality": quality,
                "time_sec": round(elapsed, 2),
                "tokens": tokens,
                "tokens_per_sec": round(tps, 1),
            })

        avg_quality = sum(r["quality"] for r in model_results) / len(model_results)
        avg_time = sum(r["time_sec"] for r in model_results) / len(model_results)
        avg_tps = sum(r["tokens_per_sec"] for r in model_results) / len(model_results)
        print(f"\n  AVG Quality: {avg_quality:.3f}, Time: {avg_time:.1f}s, Speed: {avg_tps:.1f} tok/s")

        results[model_name] = {
            "prompts": model_results,
            "avg_quality": round(avg_quality, 3),
            "avg_time_sec": round(avg_time, 2),
            "avg_tokens_per_sec": round(avg_tps, 1),
        }

    # Save results
    with open("/opt/qubgpu/benchmarks/chat_model_comparison.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to /opt/qubgpu/benchmarks/chat_model_comparison.json")

    # Summary table
    print(f"\n{'='*60}")
    print(f"CHAT MODEL COMPARISON SUMMARY")
    print(f"{'='*60}")
    print(f"{'Model':<35} {'Quality':>8} {'Time':>8} {'Speed':>10}")
    print(f"{'-'*62}")
    for name, data in results.items():
        print(f"{name:<35} {data['avg_quality']:>8.3f} {data['avg_time_sec']:>7.1f}s {data['avg_tokens_per_sec']:>8.1f} t/s")

if __name__ == "__main__":
    main()
