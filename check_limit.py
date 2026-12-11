import os
from pathlib import Path
import httpx


def load_env_key(env_path: str = ".env", var_name: str = "MISTRAL_API_KEY") -> str:
    if var_name in os.environ and os.environ[var_name].strip():
        return os.environ[var_name].strip()

    path = Path(env_path)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() == var_name:
                return val.strip().strip('"').strip("'")

    raise RuntimeError(f"{var_name} not found in environment or {env_path}")


def main():
    api_key = load_env_key()
    resp = httpx.post(
        "https://api.mistral.ai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": "mistral-small-latest",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 5,
        },
        timeout=30.0,
    )

    print(f"Status: {resp.status_code}")
    for k, v in sorted(resp.headers.items()):
        if "ratelimit" in k.lower() or "retry" in k.lower():
            print(f"{k}: {v}")

    if resp.status_code >= 400:
        print("Body:", resp.text)


if __name__ == "__main__":
    main()