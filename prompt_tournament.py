import csv
import json
import os
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlparse

from openai import OpenAI

try:
    from phoenix.client import Client as PhoenixClient
except Exception:  # pragma: no cover - optional dependency
    PhoenixClient = None


WORKDIR = Path(__file__).resolve().parent
CSV_PATH = WORKDIR / "profile-comparation-input.csv"
RUNS_DIR = WORKDIR / "runs"


def resolve_env_reference(value: str) -> str:
    if value.startswith("${") and value.endswith("}"):
        key = value[2:-1].strip()
        return os.environ.get(key, value)
    if value in os.environ:
        return os.environ[value]
    return value


def extract_first_url(value: str) -> str:
    match = re.search(r"https?://[^\s\"']+", value)
    return match.group(0) if match else value


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        value = resolve_env_reference(value)
        value = extract_first_url(value) if "http" in value else value
        if key and key not in os.environ:
            os.environ[key] = value


def sanitize_env(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = value.strip().strip('"').strip("'")
    cleaned = resolve_env_reference(cleaned)
    if "http" in cleaned:
        cleaned = extract_first_url(cleaned)
    return cleaned


def ensure_http_scheme(url: str) -> str:
    if url.startswith("http://") or url.startswith("https://"):
        return url
    return f"https://{url}"


def resolve_env_placeholder(value: str) -> str:
    if re.fullmatch(r"[A-Z0-9_]+", value):
        return os.environ.get(value, value)
    return value


def cleanup_url(url: str) -> str:
    url = url.strip()
    # Collapse duplicate schemes like https://https://host
    url = re.sub(r"^(https?://)+", r"\1", url)
    return url


def validate_http_url(label: str, url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"{label} invalida: {url}. Use http(s)://host")
    if re.fullmatch(r"[A-Z0-9_]+", parsed.netloc):
        raise ValueError(f"{label} parece ser nome de variavel: {parsed.netloc}")


def normalize_base_url(url: str) -> str:
    url = cleanup_url(url)
    url = ensure_http_scheme(url)
    if url.endswith("/"):
        url = url[:-1]
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def normalize_phoenix_base_url(url: str) -> str:
    url = cleanup_url(url)
    url = ensure_http_scheme(url)
    if url.endswith("/"):
        url = url[:-1]
    return url


def make_client(base_url: str, api_key: Optional[str] = None) -> OpenAI:
    base_url = resolve_env_placeholder(base_url)
    if re.fullmatch(r"[A-Z0-9_]+", base_url):
        raise ValueError(f"Base URL parece ser nome de variavel: {base_url}")
    normalized = normalize_base_url(base_url)
    validate_http_url("Base URL", normalized)
    return OpenAI(base_url=normalized, api_key=api_key or "EMPTY")


def read_dataset(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def build_phoenix_dataset_payload(
    rows: List[Dict[str, str]],
) -> Tuple[List[Dict[str, str]], Optional[List[Dict[str, str]]], List[Dict[str, str]]]:
    inputs: List[Dict[str, str]] = []
    outputs: List[Dict[str, str]] = []
    metadata: List[Dict[str, str]] = []

    for idx, row in enumerate(rows):
        inputs.append({"input_user": row.get("input_user", "")})
        if row.get("output_messages"):
            outputs.append({"output_messages": row.get("output_messages", "")})
        meta = {k: v for k, v in row.items() if k not in {"input_user", "output_messages"}}
        meta["row_index"] = str(idx)
        metadata.append(meta)

    outputs_payload = outputs if any(outputs) else None
    return inputs, outputs_payload, metadata


def get_or_create_phoenix_dataset(
    client: "PhoenixClient",
    dataset_name: str,
    inputs: List[Dict[str, str]],
    outputs: Optional[List[Dict[str, str]]],
    metadata: List[Dict[str, str]],
) -> Any:
    params: Dict[str, Any] = {
        "name": dataset_name,
        "inputs": inputs,
        "metadata": metadata,
    }
    if outputs is not None:
        params["outputs"] = outputs
    try:
        return client.datasets.create_dataset(**params)
    except Exception as exc:
        if "already exists" in str(exc).lower():
            return client.datasets.get_dataset(dataset=dataset_name)
        raise


def select_base_prompt(rows: List[Dict[str, str]]) -> str:
    system_prompts = [r.get("input_system", "").strip() for r in rows if r.get("input_system")]
    if not system_prompts:
        raise ValueError("input_system column is empty; cannot derive base prompt.")
    counts = Counter(system_prompts)
    return counts.most_common(1)[0][0]


def extract_json_block(text: str) -> Optional[str]:
    fenced = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1)
    brace = re.search(r"(\{.*\})", text, re.DOTALL)
    if brace:
        return brace.group(1)
    return None


def parse_json_strict(text: str) -> Optional[Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def parse_json_from_output(text: str) -> Optional[Any]:
    parsed = parse_json_strict(text.strip())
    if parsed is not None:
        return parsed
    block = extract_json_block(text)
    if block:
        return parse_json_strict(block)
    return None


def extract_schema_keys(prompt: str) -> Optional[List[str]]:
    block = extract_json_block(prompt)
    if not block:
        return None
    schema = parse_json_strict(block)
    if schema is None:
        return None

    keys: List[str] = []

    def walk(obj: Any, prefix: str = "") -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                path = f"{prefix}.{k}" if prefix else k
                keys.append(path)
                walk(v, path)
        elif isinstance(obj, list) and obj:
            walk(obj[0], prefix)

    walk(schema)
    return keys or None


def compare_schema(output_obj: Any, schema_keys: Optional[List[str]]) -> Tuple[int, List[str], List[str]]:
    if schema_keys is None or not isinstance(output_obj, dict):
        return 0, schema_keys or [], []

    found: List[str] = []

    def walk(obj: Any, prefix: str = "") -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                path = f"{prefix}.{k}" if prefix else k
                found.append(path)
                walk(v, path)
        elif isinstance(obj, list) and obj:
            walk(obj[0], prefix)

    walk(output_obj)
    missing = [k for k in schema_keys if k not in found]
    extra = [k for k in found if k not in schema_keys]
    score = 1 if not missing and not extra else 0
    return score, missing, extra


def llm_chat(
    client: OpenAI,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 2048,
) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


def generate_prompt_variants(judge_client: OpenAI, judge_model: str, base_prompt: str) -> Dict[str, str]:
    system = (
        "Você é um especialista em otimização de prompts para extração de JSON. "
        "Crie duas variações do PROMPT_BASE mantendo a mesma estrutura de saída JSON. "
        "A variação pequena deve reduzir levemente o texto (sem remover campos). "
        "A variação média deve ser mais concisa, mas ainda clara e segura. "
        "Retorne JSON estrito com as chaves: small, medium."
    )
    user = f"PROMPT_BASE:\n{base_prompt}"
    raw = llm_chat(
        judge_client,
        judge_model,
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.2,
        max_tokens=2048,
    )
    data = parse_json_from_output(raw)
    if not isinstance(data, dict) or "small" not in data or "medium" not in data:
        raise ValueError("Falha ao gerar variações de prompt. Resposta inválida do modelo.")
    return {"small": str(data["small"]), "medium": str(data["medium"])}


def judge_output(
    judge_client: OpenAI,
    judge_model: str,
    input_text: str,
    output_text: str,
) -> Dict[str, Any]:
    system = (
        "Você é um avaliador rigoroso. Julgue o OUTPUT para o INPUT fornecido. "
        "Use escala objetiva e retorne JSON estrito."
    )
    user = f"""CRITERIOS:
1) completude (1-5): o OUTPUT cobre todas as informações relevantes do INPUT?
2) fidelidade (1-5): o OUTPUT inventa algo não suportado pelo INPUT?
3) instrucoes (0/1): respeitou instruções críticas (não inventar, formato JSON)?

SAIDA (JSON estrito):
{{"completude":1-5,"fidelidade":1-5,"instrucoes":0|1,"rationale":"ate 80 tokens"}}

INPUT:
{input_text}

OUTPUT:
{output_text}
"""
    raw = llm_chat(
        judge_client,
        judge_model,
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.0,
        max_tokens=512,
    )
    data = parse_json_from_output(raw)
    if not isinstance(data, dict):
        return {"completude": None, "fidelidade": None, "instrucoes": None, "rationale": raw}
    return data


def run_experiment(
    name: str,
    prompt_text: str,
    rows: List[Dict[str, str]],
    gen_client: OpenAI,
    gen_model: str,
    judge_client: OpenAI,
    judge_model: str,
    schema_keys: Optional[List[str]],
    max_rows: Optional[int] = None,
) -> Dict[str, Any]:
    results: List[Dict[str, Any]] = []
    used_rows = rows[:max_rows] if max_rows else rows

    for row in used_rows:
        input_user = row.get("input_user", "")
        messages = [
            {"role": "system", "content": prompt_text},
            {"role": "user", "content": input_user},
        ]
        start = time.monotonic()
        output_text = llm_chat(
            gen_client,
            gen_model,
            messages,
            temperature=0.2,
            max_tokens=2048,
        )
        latency_ms = int((time.monotonic() - start) * 1000)

        parsed = parse_json_from_output(output_text)
        json_parsable = 1 if parsed is not None else 0
        schema_score, missing, extra = compare_schema(parsed if parsed is not None else {}, schema_keys)
        judge_scores = judge_output(judge_client, judge_model, input_user, output_text)

        results.append(
            {
                "example_id": row.get("example_id"),
                "output": output_text,
                "latency_ms": latency_ms,
                "json_parsable": json_parsable,
                "schema_match": schema_score,
                "schema_missing": missing,
                "schema_extra": extra,
                "judge": judge_scores,
            }
        )

    return {"name": name, "prompt": prompt_text, "results": results}


def run_experiment_phoenix(
    name: str,
    prompt_text: str,
    rows: List[Dict[str, str]],
    dataset: Any,
    client: "PhoenixClient",
    gen_client: OpenAI,
    gen_model: str,
    judge_client: OpenAI,
    judge_model: str,
    schema_keys: Optional[List[str]],
) -> Dict[str, Any]:
    outputs: Dict[str, str] = {}
    latencies: Dict[str, int] = {}
    parsed_cache: Dict[str, Optional[Any]] = {}
    judge_cache: Dict[str, Dict[str, Any]] = {}

    def task(input: Dict[str, str], metadata: Dict[str, str]) -> str:
        messages = [
            {"role": "system", "content": prompt_text},
            {"role": "user", "content": input.get("input_user", "")},
        ]
        start = time.monotonic()
        output_text = llm_chat(
            gen_client,
            gen_model,
            messages,
            temperature=0.2,
            max_tokens=2048,
        )
        latency_ms = int((time.monotonic() - start) * 1000)
        key = metadata.get("row_index") or metadata.get("example_id") or str(len(outputs))
        outputs[key] = output_text
        latencies[key] = latency_ms
        return output_text

    def get_parsed(output: str, key: str) -> Optional[Any]:
        if key not in parsed_cache:
            parsed_cache[key] = parse_json_from_output(output)
        return parsed_cache[key]

    def get_judge(output: str, input_text: str, key: str) -> Dict[str, Any]:
        if key not in judge_cache:
            judge_cache[key] = judge_output(judge_client, judge_model, input_text, output)
        return judge_cache[key]

    def json_parsable_eval(output: str, metadata: Dict[str, str]) -> int:
        key = metadata.get("row_index") or metadata.get("example_id") or "unknown"
        parsed = get_parsed(output, key)
        return 1 if parsed is not None else 0

    def schema_match_eval(output: str, metadata: Dict[str, str]) -> Dict[str, Any]:
        key = metadata.get("row_index") or metadata.get("example_id") or "unknown"
        parsed = get_parsed(output, key)
        score, missing, extra = compare_schema(parsed if parsed is not None else {}, schema_keys)
        return {"score": score, "metadata": {"missing": missing, "extra": extra}}

    def judge_completude_eval(output: str, input: Dict[str, str], metadata: Dict[str, str]) -> Dict[str, Any]:
        key = metadata.get("row_index") or metadata.get("example_id") or "unknown"
        scores = get_judge(output, input.get("input_user", ""), key)
        score = scores.get("completude")
        return {"score": score or 0, "explanation": scores.get("rationale")}

    def judge_fidelidade_eval(output: str, input: Dict[str, str], metadata: Dict[str, str]) -> Dict[str, Any]:
        key = metadata.get("row_index") or metadata.get("example_id") or "unknown"
        scores = get_judge(output, input.get("input_user", ""), key)
        score = scores.get("fidelidade")
        return {"score": score or 0, "explanation": scores.get("rationale")}

    def judge_instrucoes_eval(output: str, input: Dict[str, str], metadata: Dict[str, str]) -> Dict[str, Any]:
        key = metadata.get("row_index") or metadata.get("example_id") or "unknown"
        scores = get_judge(output, input.get("input_user", ""), key)
        score = scores.get("instrucoes")
        return {"score": score if score is not None else 0, "explanation": scores.get("rationale")}

    evaluators = {
        "json_parsable": json_parsable_eval,
        "schema_match": schema_match_eval,
        "judge_completude": judge_completude_eval,
        "judge_fidelidade": judge_fidelidade_eval,
        "judge_instrucoes": judge_instrucoes_eval,
    }

    client.experiments.run_experiment(
        dataset=dataset,
        task=task,
        evaluators=evaluators,
        experiment_name=name,
        experiment_metadata={
            "prompt_name": name,
            "gen_model": gen_model,
            "judge_model": judge_model,
        },
    )

    results: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        key = str(idx)
        output_text = outputs.get(key, "")
        parsed = parsed_cache.get(key)
        json_parsable = 1 if parsed is not None else 0
        schema_score, missing, extra = compare_schema(parsed if parsed is not None else {}, schema_keys)
        judge_scores = judge_cache.get(key, {"completude": None, "fidelidade": None, "instrucoes": None})
        results.append(
            {
                "example_id": row.get("example_id"),
                "output": output_text,
                "latency_ms": latencies.get(key, 0),
                "json_parsable": json_parsable,
                "schema_match": schema_score,
                "schema_missing": missing,
                "schema_extra": extra,
                "judge": judge_scores,
            }
        )

    return {"name": name, "prompt": prompt_text, "results": results}


def aggregate_metrics(exp: Dict[str, Any]) -> Dict[str, Any]:
    results = exp["results"]
    total = len(results)
    if total == 0:
        return {}
    avg_latency = sum(r["latency_ms"] for r in results) / total
    parse_rate = sum(r["json_parsable"] for r in results) / total
    schema_rate = sum(r["schema_match"] for r in results) / total

    def avg_judge(key: str) -> Optional[float]:
        values = [r["judge"].get(key) for r in results if isinstance(r.get("judge"), dict)]
        values = [v for v in values if isinstance(v, (int, float))]
        return sum(values) / len(values) if values else None

    metrics = {
        "count": total,
        "avg_latency_ms": round(avg_latency, 2),
        "json_parse_rate": round(parse_rate, 3),
        "schema_match_rate": round(schema_rate, 3),
        "avg_completude": avg_judge("completude"),
        "avg_fidelidade": avg_judge("fidelidade"),
        "avg_instrucoes": avg_judge("instrucoes"),
    }
    return metrics


def choose_best(exps: List[Dict[str, Any]]) -> Dict[str, Any]:
    def score(metrics: Dict[str, Any]) -> float:
        return (
            (metrics.get("schema_match_rate") or 0) * 0.45
            + (metrics.get("json_parse_rate") or 0) * 0.25
            + ((metrics.get("avg_fidelidade") or 0) / 5) * 0.2
            + ((metrics.get("avg_completude") or 0) / 5) * 0.1
        )

    ranked = sorted(exps, key=lambda e: score(e["metrics"]), reverse=True)
    return ranked[0]


def adapt_prompt(
    judge_client: OpenAI,
    judge_model: str,
    base_prompt: str,
    summary: List[Dict[str, Any]],
) -> str:
    system = (
        "Você é um especialista em melhorar prompts para extração de JSON. "
        "Use o PROMPT_BASE e os RESULTADOS para criar um NOVO_PROMPT que "
        "melhore fidelidade e aderência ao schema sem aumentar muito o tamanho."
    )
    user = f"""PROMPT_BASE:
{base_prompt}

RESULTADOS (resumo):
{json.dumps(summary, ensure_ascii=False, indent=2)}

Retorne apenas o NOVO_PROMPT (texto puro, sem JSON)."""
    return llm_chat(
        judge_client,
        judge_model,
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.2,
        max_tokens=2048,
    ).strip()


def save_run(run_dir: Path, data: Dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for exp in data["experiments"]:
        name = exp["name"]
        path = run_dir / f"results_{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for row in exp["results"]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    load_env(WORKDIR / ".env")

    phoenix_base = sanitize_env(os.getenv("PHOENIX_BASE_URL"))
    phoenix_persist = os.getenv("PHOENIX_PERSIST", "").lower() in {"1", "true", "yes"}
    phoenix_dataset_name = sanitize_env(os.getenv("PHOENIX_DATASET_NAME"))
    gen_base = sanitize_env(os.getenv("SGLANG_BASE_URL"))
    gen_model = sanitize_env(os.getenv("SGLANG_GEN_MODEL"))
    judge_base = sanitize_env(os.getenv("JUDGE_BASE_URL")) or gen_base
    judge_model = sanitize_env(os.getenv("JUDGE_MODEL"))

    if judge_base:
        judge_base = resolve_env_placeholder(judge_base)
        if re.fullmatch(r"[A-Z0-9_]+", judge_base):
            judge_base = gen_base
    if judge_model:
        judge_model = resolve_env_placeholder(judge_model)

    if not gen_base or not gen_model or not judge_base or not judge_model:
        raise ValueError("Env vars faltando: SGLANG_BASE_URL, SGLANG_GEN_MODEL, JUDGE_BASE_URL, JUDGE_MODEL.")

    rows = read_dataset(CSV_PATH)
    base_prompt = select_base_prompt(rows)
    schema_keys = extract_schema_keys(base_prompt)

    gen_client = make_client(gen_base)
    judge_client = make_client(judge_base)

    phoenix_client = None
    phoenix_dataset = None
    if phoenix_persist:
        if not phoenix_base:
            raise ValueError("PHOENIX_BASE_URL nao definido para persistencia no Phoenix.")
        if PhoenixClient is None:
            raise ValueError("Pacote arize-phoenix nao instalado. Instale em requirements.txt.")
        phoenix_base = normalize_phoenix_base_url(phoenix_base)
        validate_http_url("PHOENIX_BASE_URL", phoenix_base)
        phoenix_client = PhoenixClient(base_url=phoenix_base)
        inputs, outputs, metadata = build_phoenix_dataset_payload(rows)
        dataset_name = phoenix_dataset_name or f"prompt-tournament-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}"
        phoenix_dataset = get_or_create_phoenix_dataset(
            phoenix_client,
            dataset_name,
            inputs,
            outputs,
            metadata,
        )

    variants = generate_prompt_variants(judge_client, judge_model, base_prompt)
    prompt_map = {
        "large": base_prompt,
        "small": variants["small"],
        "medium": variants["medium"],
    }

    experiments: List[Dict[str, Any]] = []
    for name, prompt_text in prompt_map.items():
        if phoenix_persist and phoenix_client and phoenix_dataset:
            exp = run_experiment_phoenix(
                name,
                prompt_text,
                rows,
                phoenix_dataset,
                phoenix_client,
                gen_client,
                gen_model,
                judge_client,
                judge_model,
                schema_keys,
            )
        else:
            exp = run_experiment(
                name,
                prompt_text,
                rows,
                gen_client,
                gen_model,
                judge_client,
                judge_model,
                schema_keys,
            )
        exp["metrics"] = aggregate_metrics(exp)
        experiments.append(exp)

    best = choose_best(experiments)
    summary = [{"name": e["name"], **e["metrics"]} for e in experiments]
    adapted_prompt = adapt_prompt(judge_client, judge_model, best["prompt"], summary)

    if phoenix_persist and phoenix_client and phoenix_dataset:
        adapted_exp = run_experiment_phoenix(
            "adapted",
            adapted_prompt,
            rows,
            phoenix_dataset,
            phoenix_client,
            gen_client,
            gen_model,
            judge_client,
            judge_model,
            schema_keys,
        )
    else:
        adapted_exp = run_experiment(
            "adapted",
            adapted_prompt,
            rows,
            gen_client,
            gen_model,
            judge_client,
            judge_model,
            schema_keys,
        )
    adapted_exp["metrics"] = aggregate_metrics(adapted_exp)
    experiments.append(adapted_exp)

    run_dir = RUNS_DIR / datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    save_run(
        run_dir,
        {
            "base_prompt_name": "large",
            "phoenix_base_url": phoenix_base,
            "schema_keys": schema_keys,
            "experiments": experiments,
        },
    )

    print("Run concluido.")
    for exp in experiments:
        print(f"- {exp['name']}: {exp['metrics']}")
    print(f"Resultados salvos em: {run_dir}")


if __name__ == "__main__":
    main()
