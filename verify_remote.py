"""Independent minimal local verifier for W0 via stock OGBench 1.2.2 + remote action API."""
import argparse, json, os, time, urllib.request, uuid
import ogbench

MODELS = {"cube-quadruple-play-v0": "4cube", "cube-octuple-play-v0": "8cube", "puzzle-4x6-play-v0": "puzzle4x6"}
CAPS = {"cube-quadruple-play-v0": 1000, "cube-octuple-play-v0": 1500, "puzzle-4x6-play-v0": 1000}


def post(api_url, token, path, payload):
    hdr = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    req = urllib.request.Request(f"{api_url}{path}", data=json.dumps(payload).encode(), headers=hdr)
    with urllib.request.urlopen(req, timeout=45) as r:
        return json.loads(r.read().decode())


def main():
    ap = argparse.ArgumentParser(description="Verify W0 against unmodified OGBench 1.2.2 locally.")
    ap.add_argument("env_name", nargs="?", default="cube-quadruple-play-v0", choices=list(MODELS))
    ap.add_argument("task_id", nargs="?", type=int, default=1)
    ap.add_argument("seed", nargs="?", type=int, default=42)
    ap.add_argument("--url", default=os.environ.get("POLICY_API_URL", ""), help="W0 verifier URL (or POLICY_API_URL)")
    ap.add_argument("--token", default=os.environ.get("POLICY_API_KEY", ""), help="Reviewer token (or POLICY_API_KEY)")
    args = ap.parse_args()
    api_url = args.url.strip().rstrip("/")
    token = args.token.strip()
    if not api_url or not token:
        raise SystemExit("Provide --url and --token (or set POLICY_API_URL and POLICY_API_KEY).")

    model, sid = MODELS[args.env_name], str(uuid.uuid4())
    env = ogbench.make_env_and_datasets(args.env_name, env_only=True)
    obs, info = env.reset(seed=args.seed, options={"task_id": args.task_id})
    goal, step, solved, ended, lats = info["goal"], 0, False, False, []
    post(api_url, token, "/v1/reset", {"session_id": sid, "model": model})
    while step < CAPS[args.env_name] and not solved and not ended:
        t0 = time.perf_counter()
        # Server masks robot proprioception channels from goal to match OGBench -oraclerep- evaluation goals.
        res = post(api_url, token, "/v1/act", {"session_id": sid, "model": model, "obs": obs.tolist(), "goal": goal.tolist(), "step": step})
        lats.append(res.get("latency_ms", (time.perf_counter() - t0) * 1000.0))
        for act in res["action_chunk"]:
            clipped_act = [max(-1.0, min(1.0, float(x))) for x in act]
            obs, _, term, trunc, info = env.step(clipped_act)
            step += 1
            if float(info.get("success", 0.0)) > 0.5:
                solved = True
                ended = True
                break
            if term or trunc or step >= CAPS[args.env_name]:
                ended = True
                break
    print(json.dumps({"env": args.env_name, "task_id": args.task_id, "seed": args.seed, "solved": solved, "steps": step, "mean_latency_ms": round(sum(lats) / max(1, len(lats)), 2)}))


if __name__ == "__main__":
    main()
