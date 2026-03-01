#!/usr/bin/env python3
"""
SDV-Gen MVP — Final v3
Fixed: gate_code tests each service only with its own signal types
pip install langchain-groq langgraph langchain-core pydantic pytest
"""

import os, sys, json, math, random, time, re, subprocess, importlib.util, shutil
from pathlib import Path
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import Optional, TypedDict
from textwrap import dedent
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, START, END

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CONFIG
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
load_dotenv()  # load .env file for GROQ_API_KEY
MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
OUT   = Path("generated_mvp").resolve()
OUT.mkdir(exist_ok=True)

if not os.environ.get("GROQ_API_KEY"):
    print("export GROQ_API_KEY=gsk_..."); sys.exit(1)

llm = ChatGroq(model=MODEL, temperature=0.1, max_tokens=4096)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PARSERS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def extract_json(text: str) -> dict:
    text = text.strip()
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0]
    elif "```" in text:
        text = text.split("```")[1].split("```")[0]
    start = text.find("{")
    end = text.rfind("}") + 1
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end])
        except json.JSONDecodeError:
            pass
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"_raw": text, "_parse_error": True}


def extract_code(text: str) -> str:
    text = text.strip()
    for prefix in ["```python", "```py", "```"]:
        if text.startswith(prefix):
            text = "\n".join(text.split("\n")[1:])
            break
    if text.endswith("```"):
        text = text[:-3].rstrip()
    return text


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STATE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class PipelineState(TypedDict):
    user_input: str
    spec: Optional[dict]
    design: Optional[dict]
    generated_services: Optional[dict]
    generated_tests: Optional[list]
    test_results: Optional[dict]
    sim_results: Optional[dict]
    gate_errors: list[str]
    codegen_iteration: int
    codegen_feedback: list[str]
    audit: list[dict]
    stage_times: dict


def audit_entry(state: PipelineState, stage: str, detail: str):
    state["audit"].append({
        "stage": stage, "detail": detail[:300],
        "ts": datetime.now(timezone.utc).isoformat(),
    })


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# HELPER: figure out what kind of service this is
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def detect_service_type(svc: dict) -> str:
    """Determine if service handles battery, tyre, or unknown signals."""
    consumes = " ".join(svc.get("consumes", [])).lower()
    name = svc.get("service_name", "").lower()
    desc = svc.get("description", "").lower()
    combined = f"{consumes} {name} {desc}"

    if any(k in combined for k in ["battery", "soc", "charge", "energy"]):
        return "battery"
    if any(k in combined for k in ["tyre", "tire", "pressure", "wheel"]):
        return "tyre"
    return "unknown"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# NODE 1 — REQUIREMENT AGENT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def requirement_agent(state: PipelineState) -> PipelineState:
    print("\n╔══ STAGE 1: Requirement Agent ══╗")
    t0 = time.time()

    prompt = ChatPromptTemplate.from_messages([
        ("system", dedent("""\
            You are an SDV requirements engineer.
            Convert the user feature request into a structured JSON spec.
            Use VSS-style signal paths.

            Return ONLY valid JSON — no markdown, no explanation:
            {{
              "feature_name": "string",
              "feature_id": "snake_case_id",
              "description": "string",
              "telemetry": [
                {{
                  "signal_name": "Vehicle.Some.Signal.Path",
                  "unit": "string",
                  "frequency_hz": 1.0,
                  "threshold_low": 20.0,
                  "threshold_high": 100.0
                }}
              ],
              "services": [
                {{
                  "service_name": "snake_case_name",
                  "description": "what it does",
                  "language": "python",
                  "consumes": ["vehicle/battery/soc"],
                  "produces": ["vehicle/alerts/battery"],
                  "health_score_formula": "max(0, min(100, value))"
                }}
              ],
              "alert_rules": [
                {{"condition": "soc < 20", "severity": "critical",
                  "message": "Low battery"}}
              ],
              "acceptance_criteria": ["testable criterion"]
            }}

            RULES:
            - Include at least 2 services
            - Each service MUST have at least one topic in consumes
            - Use vehicle/ prefix with slashes for topics
            - Battery service consumes: "vehicle/battery/soc"
            - Tyre service consumes: "vehicle/tyre" (covers all wheels)
        """)),
        ("human", "{input}"),
    ])

    chain = prompt | llm | StrOutputParser()
    raw = chain.invoke({"input": state["user_input"]})
    spec = extract_json(raw)

    if spec.get("_parse_error"):
        print(f"  ⚠ JSON parse failed, retrying...")
        raw = chain.invoke({"input": state["user_input"] +
                            "\n\nReturn ONLY the JSON object."})
        spec = extract_json(raw)

    (OUT / "spec.json").write_text(json.dumps(spec, indent=2))

    state["spec"] = spec
    state["stage_times"]["requirements"] = round(time.time() - t0, 1)
    audit_entry(state, "requirements",
                f"{spec.get('feature_name','?')}: "
                f"{len(spec.get('telemetry',[]))} signals, "
                f"{len(spec.get('services',[]))} services")

    print(f"  ✔ {spec.get('feature_name','?')} ({spec.get('feature_id','?')})")
    print(f"    {len(spec.get('telemetry',[]))} signals, "
          f"{len(spec.get('services',[]))} services")
    for svc in spec.get("services", []):
        stype = detect_service_type(svc)
        print(f"    → {svc.get('service_name')} [{stype}]: "
              f"consumes {svc.get('consumes', [])}")
    return state


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# GATE 1 — VALIDATE SPEC
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def gate_spec(state: PipelineState) -> PipelineState:
    print("\n── Gate 1: Spec Validation ──")
    spec = state["spec"]
    errors = []

    if spec.get("_parse_error"):
        errors.append("spec JSON failed to parse")
    if not spec.get("telemetry"):
        errors.append("no telemetry signals")
    if len(spec.get("services", [])) < 2:
        errors.append("fewer than 2 services")
    for s in spec.get("services", []):
        if not s.get("consumes"):
            errors.append(f"{s.get('service_name','?')} has no consumes")

    if errors:
        print(f"  ✗ {errors}")
    else:
        print(f"  ✔ Spec valid")
    state["gate_errors"] = errors
    return state


def route_after_gate1(state: PipelineState) -> str:
    return "contract_agent" if not state["gate_errors"] else "gate_failed"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# NODE 2 — CONTRACT AGENT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def contract_agent(state: PipelineState) -> PipelineState:
    print("\n╔══ STAGE 2: Contract Agent ══╗")
    t0 = time.time()

    prompt = ChatPromptTemplate.from_messages([
        ("system", dedent("""\
            You are an SDV service architect.
            Given a requirement spec, produce a design as JSON:
            {{
              "asyncapi_spec": {{
                "asyncapi": "3.0.0",
                "info": {{"title": "string", "version": "1.0.0"}},
                "channels": {{
                  "vehicle/signal/topic": {{
                    "description": "string",
                    "message": {{
                      "payload": {{
                        "type": "object",
                        "properties": {{
                          "value": {{"type": "number"}},
                          "timestamp": {{"type": "string"}}
                        }}
                      }}
                    }}
                  }}
                }}
              }},
              "schemas": [
                {{"name": "SignalName", "type": "record",
                  "fields": [{{"name": "value", "type": "double"}},
                             {{"name": "timestamp", "type": "string"}}]}}
              ],
              "service_graph": {{"service_name": ["depends_on"]}}
            }}
            No markdown. ONLY JSON.
        """)),
        ("human", "{spec}"),
    ])

    chain = prompt | llm | StrOutputParser()
    raw = chain.invoke({"spec": json.dumps(state["spec"], indent=2)})
    design = extract_json(raw)

    contracts_dir = OUT / "contracts"
    contracts_dir.mkdir(exist_ok=True)
    (contracts_dir / "asyncapi.json").write_text(
        json.dumps(design.get("asyncapi_spec", {}), indent=2))
    (contracts_dir / "schemas.json").write_text(
        json.dumps(design.get("schemas", []), indent=2))

    graph = design.get("service_graph", {})
    mermaid = "graph LR\n"
    for svc, deps in graph.items():
        for d in (deps or []):
            mermaid += f"    {d} --> {svc}\n"
        if not deps:
            mermaid += f"    {svc}\n"
    (contracts_dir / "architecture.mmd").write_text(mermaid)

    state["design"] = design
    state["stage_times"]["contracts"] = round(time.time() - t0, 1)
    audit_entry(state, "contracts", f"{len(design.get('schemas',[]))} schemas")
    print(f"  ✔ AsyncAPI + {len(design.get('schemas',[]))} schemas")
    return state


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# NODE 3 — CODEGEN AGENT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def codegen_agent(state: PipelineState) -> PipelineState:
    iteration = state.get("codegen_iteration", 0) + 1
    print(f"\n╔══ STAGE 3: Code Generation (iter {iteration}) ══╗")
    t0 = time.time()

    services_dir = OUT / "services"
    services_dir.mkdir(exist_ok=True)
    generated = {}

    feedback = ""
    if state.get("codegen_feedback"):
        feedback = ("\n\nFIX THESE ISSUES FROM PREVIOUS ATTEMPT:\n"
                    + "\n".join(f"  - {f}" for f in state["codegen_feedback"]))

    code_prompt = ChatPromptTemplate.from_messages([
        ("system", dedent("""\
            You are a Python developer for automotive SDV systems.
            Generate a COMPLETE single-file Python service.

            CRITICAL: The service handles ONE type of signal only.
            Look at the consumes topics to know what type:
            - If consumes has "battery" or "soc": this is a BATTERY service
            - If consumes has "tyre" or "pressure": this is a TYRE service

            HEALTH SCORE RULES:
            - health = 100 = PERFECTLY HEALTHY
            - health = 0 = COMPLETELY FAILED
            - BATTERY service: health = value (SoC percentage directly)
              SoC=95 → health=95. SoC=10 → health=10. SoC=0 → health=0.
            - TYRE service: health based on pressure in bar
              2.0-2.8 bar → health=100 (normal)
              1.5 bar → health=50
              0.5 bar → health=10
              Formula: health = min(100, max(0, (value / 2.5) * 100))
            - ALWAYS: health = max(0.0, min(100.0, float(health)))

            MANDATORY CODE STRUCTURE:

            import json
            from datetime import datetime, timezone

            state = {{}}

            def process(topic: str, payload: dict) -> dict:
                value = payload.get("value", 0)
                timestamp = payload.get("timestamp",
                    datetime.now(timezone.utc).isoformat())
                signal = topic.split("/")[-1]

                # Health computation — ONLY for this service's signal type
                health = <YOUR LOGIC>
                health = max(0.0, min(100.0, float(health)))

                state[signal] = {{
                    "value": value, "health": health,
                    "timestamp": timestamp
                }}
                return {{
                    "signal": signal,
                    "value": float(value),
                    "health": float(health),
                    "timestamp": timestamp
                }}

            Return EXACTLY 4 keys in the result dict: signal, value,
            health, timestamp. No extra keys like 'alerts'.
            {feedback}

            Return ONLY Python code. No markdown. Start with import.
        """)),
        ("human", "Service spec:\n{svc_json}\n\nThis is a {svc_type} service."),
    ])

    chain = code_prompt | llm | StrOutputParser()

    for svc in state["spec"]["services"]:
        svc_name = svc["service_name"]
        svc_type = detect_service_type(svc)
        print(f"  → Generating {svc_name} [{svc_type}]...")

        code = chain.invoke({
            "svc_json": json.dumps(svc, indent=2),
            "svc_type": svc_type,
            "feedback": feedback,
        })
        code = extract_code(code)

        svc_dir = services_dir / svc_name
        svc_dir.mkdir(exist_ok=True)
        (svc_dir / "service.py").write_text(code)
        (svc_dir / "__init__.py").write_text("")
        generated[svc_name] = str(svc_dir)

        audit_entry(state, f"codegen/{svc_name}/iter{iteration}",
                    f"{len(code)} chars, type={svc_type}")
        print(f"    ✔ {svc_name}/service.py ({len(code)} chars)")

    state["generated_services"] = generated
    state["codegen_iteration"] = iteration
    state["stage_times"]["codegen"] = round(time.time() - t0, 1)
    return state


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# GATE 2 — VALIDATE CODE (signal-aware)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def gate_code(state: PipelineState) -> PipelineState:
    print("\n── Gate 2: Code Validation ──")
    issues = []

    for svc in state["spec"]["services"]:
        svc_name = svc["service_name"]
        svc_file = OUT / "services" / svc_name / "service.py"
        svc_type = detect_service_type(svc)

        if not svc_file.exists():
            issues.append(f"{svc_name}: service.py not found")
            continue

        code = svc_file.read_text()

        # CHECK 1: has process()
        if "def process(" not in code:
            issues.append(f"{svc_name}: missing def process()")
            print(f"  ✗ {svc_name}: no process()")
            continue

        # CHECK 2: syntax
        try:
            compile(code, str(svc_file), "exec")
        except SyntaxError as e:
            issues.append(f"{svc_name}: SyntaxError L{e.lineno}: {e.msg}")
            print(f"  ✗ {svc_name}: syntax error L{e.lineno}")
            continue

        # CHECK 3: smoke test with CORRECT signal type
        try:
            ms = importlib.util.spec_from_file_location(
                f"gate_{svc_name}_{time.time_ns()}", str(svc_file))
            mod = importlib.util.module_from_spec(ms)
            ms.loader.exec_module(mod)

            if not hasattr(mod, "process"):
                issues.append(f"{svc_name}: process() not importable")
                continue

            # pick test cases based on service type
            if svc_type == "battery":
                checks = [
                    ("vehicle/battery/soc", 95.0, 50, True,
                     "SoC=95% → health>50"),
                    ("vehicle/battery/soc", 5.0, 30, False,
                     "SoC=5% → health<30"),
                ]
            elif svc_type == "tyre":
                checks = [
                    ("vehicle/tyre/fl", 2.4, 50, True,
                     "tyre=2.4bar → health>50"),
                    ("vehicle/tyre/fl", 0.3, 30, False,
                     "tyre=0.3bar → health<30"),
                ]
            else:
                checks = [
                    ("vehicle/sensor/value", 50.0, 0, True,
                     "value=50 → health>0"),
                ]

            svc_ok = True
            for topic, value, threshold, expect_above, desc in checks:
                result = mod.process(topic, {
                    "value": value,
                    "timestamp": "2025-01-01T00:00:00Z"
                })

                if not isinstance(result, dict):
                    issues.append(f"{svc_name}: process() returned "
                                  f"{type(result).__name__}, need dict")
                    svc_ok = False
                    break

                h = result.get("health")
                if h is None:
                    issues.append(f"{svc_name}: no 'health' in result")
                    svc_ok = False
                    break

                h = float(h)
                if not (0 <= h <= 100):
                    issues.append(
                        f"{svc_name}: health={h} outside [0,100]")
                    svc_ok = False
                    break

                if expect_above and h < threshold:
                    issues.append(
                        f"{svc_name}: {desc} but health={h:.0f}. "
                        f"BATTERY: health≈SoC value. "
                        f"TYRE: 2.4bar→health≈96.")
                    print(f"  ✗ {svc_name}: {desc} → health={h:.0f}")
                    svc_ok = False
                    break

                if not expect_above and h > threshold:
                    issues.append(
                        f"{svc_name}: {desc} but health={h:.0f}")
                    svc_ok = False
                    break

                # check return keys
                expected_keys = {"signal", "value", "health", "timestamp"}
                actual_keys = set(result.keys())
                extra = actual_keys - expected_keys
                if extra:
                    issues.append(
                        f"{svc_name}: extra keys in result: {extra}. "
                        f"Return ONLY: signal, value, health, timestamp")
                    svc_ok = False
                    break

            if svc_ok:
                print(f"  ✔ {svc_name} [{svc_type}]: all checks passed")

        except Exception as e:
            issues.append(f"{svc_name}: runtime error: {e}")
            print(f"  ✗ {svc_name}: {e}")

    state["codegen_feedback"] = issues

    if issues:
        print(f"\n  ✗ GATE 2 FAILED ({len(issues)} issues):")
        for i in issues:
            print(f"    - {i}")
    else:
        print(f"\n  ✔ GATE 2 PASSED")
    return state


def route_after_gate2(state: PipelineState) -> str:
    if not state.get("codegen_feedback"):
        return "testgen_agent"
    if state.get("codegen_iteration", 0) >= 3:
        print(f"  ⚠ Max retries, proceeding")
        return "testgen_agent"
    print(f"  ↺ Retrying codegen")
    return "codegen_agent"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# NODE 4 — TESTGEN AGENT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def testgen_agent(state: PipelineState) -> PipelineState:
    print("\n╔══ STAGE 4: Test Generation ══╗")
    t0 = time.time()

    tests_dir = OUT / "tests"
    tests_dir.mkdir(exist_ok=True)
    test_files = []

    test_prompt = ChatPromptTemplate.from_messages([
        ("system", dedent("""\
            You are a test engineer. Write pytest tests.

            The service has: def process(topic: str, payload: dict) -> dict
            Returns EXACTLY 4 keys: {{"signal": str, "value": float,
            "health": float, "timestamp": str}}

            This is a {svc_type} service.

            HEALTH RULES for {svc_type}:
            - BATTERY: health ≈ SoC value (95% → ~95, 5% → ~5)
            - TYRE: 2.4 bar → ~96, 0.3 bar → ~12, 0.0 → 0

            Write these tests using ONLY topics this service consumes:
            - test_normal_value: healthy input → health > 50
            - test_critical_value: critical input → health < 30
            - test_result_keys: result has exactly signal, value,
              health, timestamp (use assert set(result.keys()) >=
              {{"signal","value","health","timestamp"}})
            - test_health_bounds: health always 0-100
            - test_zero_value: value=0 → doesn't crash
            - test_negative_value: negative value → health 0-100

            Import: from service import process
            Payload: {{"value": float, "timestamp": "2025-01-01T00:00:00Z"}}
            Use topics from: {consumes}

            DO NOT test this service with signals it doesn't handle.

            Return ONLY Python code. No markdown. Start with import.
        """)),
        ("human",
         "Service: {svc_name}\nType: {svc_type}\nConsumes: {consumes}"),
    ])

    chain = test_prompt | llm | StrOutputParser()

    for svc in state["spec"]["services"]:
        svc_name = svc["service_name"]
        svc_type = detect_service_type(svc)
        print(f"  → Tests for {svc_name} [{svc_type}]...")

        code = chain.invoke({
            "svc_name": svc_name,
            "svc_type": svc_type,
            "consumes": json.dumps(svc.get("consumes", [])),
        })
        code = extract_code(code)

        test_file = tests_dir / f"test_{svc_name}.py"
        test_file.write_text(code)
        test_files.append(str(test_file))
        print(f"    ✔ {test_file.name}")

    state["generated_tests"] = test_files
    state["stage_times"]["testgen"] = round(time.time() - t0, 1)
    return state


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# NODE 5 — TEST RUNNER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def test_runner(state: PipelineState) -> PipelineState:
    print("\n╔══ STAGE 5: Test Runner ══╗")
    t0 = time.time()

    results = {"passed": 0, "failed": 0, "errors": [], "details": []}

    for svc in state["spec"]["services"]:
        svc_name = svc["service_name"]
        test_file = (OUT / "tests" / f"test_{svc_name}.py").resolve()
        svc_dir = (OUT / "services" / svc_name).resolve()

        if not test_file.exists():
            results["errors"].append(f"{svc_name}: test file missing")
            continue
        if not svc_dir.exists():
            continue

        print(f"  → Running tests: {svc_name}")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(svc_dir)

        try:
            r = subprocess.run(
                [sys.executable, "-m", "pytest",
                 str(test_file), "-v", "--tb=short", "--no-header"],
                capture_output=True, text=True, timeout=30,
                env=env, cwd=str(svc_dir),
            )
            output = (r.stdout + r.stderr).strip()

            for line in output.split("\n"):
                print(f"    {line}")

            for line in output.split("\n"):
                pm = re.search(r'(\d+) passed', line)
                fm = re.search(r'(\d+) failed', line)
                if pm: results["passed"] += int(pm.group(1))
                if fm: results["failed"] += int(fm.group(1))

            results["details"].append({
                "service": svc_name, "rc": r.returncode})

        except subprocess.TimeoutExpired:
            results["errors"].append(f"{svc_name}: timeout")
        except Exception as e:
            results["errors"].append(f"{svc_name}: {e}")

    state["test_results"] = results
    state["stage_times"]["tests"] = round(time.time() - t0, 1)

    print(f"\n  ══ {results['passed']} passed, {results['failed']} failed, "
          f"{len(results['errors'])} errors ══")
    return state


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# NODE 6 — SIMULATOR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
@dataclass
class Vehicle:
    soc: float = 95.0
    tyre_fl: float = 2.4
    tyre_fr: float = 2.4
    tyre_rl: float = 2.4
    tyre_rr: float = 2.4
    speed: float = 0.0


def simulator(state: PipelineState) -> PipelineState:
    print("\n╔══ STAGE 6: Simulation (60s) ══╗")
    t0 = time.time()

    services = {}
    for svc in state["spec"].get("services", []):
        name = svc["service_name"]
        svc_file = OUT / "services" / name / "service.py"
        if svc_file.exists():
            try:
                ms = importlib.util.spec_from_file_location(
                    f"sim_{name}_{time.time_ns()}", str(svc_file))
                mod = importlib.util.module_from_spec(ms)
                ms.loader.exec_module(mod)
                if hasattr(mod, "process"):
                    services[name] = {
                        "fn": mod.process,
                        "consumes": [c.lower().strip("/")
                                     for c in svc.get("consumes", [])],
                    }
                    print(f"  ✔ Loaded {name}")
                    print(f"    routes: {svc.get('consumes', [])}")
            except Exception as e:
                print(f"  ⚠ {name}: {e}")

    v = Vehicle()
    duration, hz = 60, 2
    dt = 1.0 / hz
    log, alerts = [], []

    print(f"\n  ▶ Simulating {duration}s @ {hz}Hz")
    print(f"    Anomalies: battery degrade 20-40s, "
          f"tyre leak FL>25s, blowout RR@45s\n")

    for tick in range(duration * hz):
        t = tick * dt

        v.speed = 50 + 30 * math.sin(t / 30 * math.pi)
        v.soc -= 0.008 * dt * (v.speed / 80)
        v.soc = max(0, v.soc)
        for attr in ("tyre_fl", "tyre_fr", "tyre_rl", "tyre_rr"):
            setattr(v, attr, getattr(v, attr) + random.gauss(0, 0.002))

        if 20 < t < 40:     v.soc -= 0.3 * dt
        if t > 25:           v.tyre_fl -= 0.004 * dt
        if 44.5 < t < 45.5: v.tyre_rr = 0.3

        ts = datetime.now(timezone.utc).isoformat()

        all_signals = {
            "vehicle/battery/soc": ("battery_soc", v.soc),
            "vehicle/tyre/fl":     ("tyre_fl",     v.tyre_fl),
            "vehicle/tyre/fr":     ("tyre_fr",     v.tyre_fr),
            "vehicle/tyre/rl":     ("tyre_rl",     v.tyre_rl),
            "vehicle/tyre/rr":     ("tyre_rr",     v.tyre_rr),
        }

        for topic, (sig_key, val) in all_signals.items():
            topic_clean = topic.lower().strip("/")

            for svc_name, svc_info in services.items():
                match = False
                for consume in svc_info["consumes"]:
                    if (topic_clean.startswith(consume) or
                        consume in topic_clean or
                        topic_clean in consume):
                        match = True
                        break
                if not match:
                    continue

                try:
                    result = svc_info["fn"](
                        topic, {"value": val, "timestamp": ts})
                    if result and isinstance(result, dict):
                        h = result.get("health", 100)
                        if isinstance(h, (int, float)) and h < 30:
                            alerts.append({
                                "t": round(t, 1),
                                "service": svc_name,
                                "signal": sig_key,
                                "health": round(float(h), 1),
                                "value": round(val, 3),
                            })
                except Exception:
                    pass

        if tick % (hz * 10) == 0:
            print(f"    t={t:4.0f}s │ SoC={v.soc:5.1f}% │ "
                  f"FL={v.tyre_fl:.2f} FR={v.tyre_fr:.2f} "
                  f"RL={v.tyre_rl:.2f} RR={v.tyre_rr:.2f} bar")

        log.append({"t": round(t, 2), "soc": round(v.soc, 2),
                     "tyre_fl": round(v.tyre_fl, 3),
                     "tyre_rr": round(v.tyre_rr, 3)})

    soc_hit = any("soc" in a["signal"] or "battery" in a["signal"]
                   for a in alerts)
    tyre_hit = any("tyre" in a["signal"] for a in alerts)

    sim_results = {
        "battery_detected": soc_hit,
        "tyre_detected": tyre_hit,
        "total_alerts": len(alerts),
        "alert_signals": list({a["signal"] for a in alerts}),
    }

    (OUT / "sim_log.json").write_text(json.dumps(log, indent=2))
    (OUT / "alerts.json").write_text(json.dumps(alerts, indent=2))

    print(f"\n  ── Simulation Results ──")
    print(f"  🚨 Total alerts: {len(alerts)}")

    by_sig = {}
    for a in alerts:
        by_sig.setdefault(a["signal"], []).append(a)
    for sig, sa in by_sig.items():
        print(f"    {sig}: {len(sa)} alerts "
              f"(t={sa[0]['t']}-{sa[-1]['t']}s)")
    if not alerts:
        print("    (none)")

    print(f"\n  🔋 Battery detect: {'✔' if soc_hit else '✗'}")
    print(f"  🛞 Tyre detect:    {'✔' if tyre_hit else '✗'}")

    state["sim_results"] = sim_results
    state["stage_times"]["simulation"] = round(time.time() - t0, 1)
    return state


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TERMINALS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def gate_failed(state: PipelineState) -> PipelineState:
    print(f"\n🚫 SPEC GATE FAILED: {state['gate_errors']}")
    return state


def summary(state: PipelineState) -> PipelineState:
    print(f"\n{'━'*55}")
    print(f"  PIPELINE COMPLETE")
    print(f"{'━'*55}")

    total = sum(state["stage_times"].values())
    for stage, dur in state["stage_times"].items():
        print(f"  ⏱  {stage:20s}  {dur}s")
    print(f"  ⏱  {'TOTAL':20s}  {total:.1f}s")

    tr = state.get("test_results") or {}
    sr = state.get("sim_results") or {}
    gs = state.get("generated_services") or {}
    iters = state.get("codegen_iteration", 1)

    print(f"\n  📦 Services generated:  {len(gs)}")
    print(f"  🔄 Codegen iterations:  {iters}")
    print(f"  ✅ Tests passed:        {tr.get('passed', 0)}")
    print(f"  ❌ Tests failed:        {tr.get('failed', 0)}")
    print(f"  🔋 Battery detect:      "
          f"{'✔' if sr.get('battery_detected') else '✗'}")
    print(f"  🛞 Tyre detect:         "
          f"{'✔' if sr.get('tyre_detected') else '✗'}")
    print(f"  🚨 Sim alerts:          {sr.get('total_alerts', 0)}")
    print(f"  📝 Audit entries:       {len(state['audit'])}")

    (OUT / "audit.json").write_text(json.dumps(state["audit"], indent=2))
    (OUT / "metrics.json").write_text(json.dumps({
        "stage_times": state["stage_times"],
        "codegen_iterations": iters,
        "codegen_feedback": state.get("codegen_feedback", []),
        "test_results": tr,
        "sim_results": sr,
    }, indent=2, default=str))

    print(f"\n  📁 Artifacts → {OUT}/")
    print("\n  Files:")
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and "__pycache__" not in str(p) and ".pyc" not in str(p):
            print(f"    {p.relative_to(OUT)}  ({p.stat().st_size:,}b)")
    print(f"{'━'*55}")
    return state


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# BUILD GRAPH
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def build_pipeline():
    g = StateGraph(PipelineState)

    g.add_node("requirement_agent", requirement_agent)
    g.add_node("gate_spec",         gate_spec)
    g.add_node("contract_agent",    contract_agent)
    g.add_node("codegen_agent",     codegen_agent)
    g.add_node("gate_code",         gate_code)
    g.add_node("testgen_agent",     testgen_agent)
    g.add_node("test_runner",       test_runner)
    g.add_node("simulator",         simulator)
    g.add_node("summary",           summary)
    g.add_node("gate_failed",       gate_failed)

    g.add_edge(START,               "requirement_agent")
    g.add_edge("requirement_agent", "gate_spec")
    g.add_conditional_edges("gate_spec", route_after_gate1,
                            {"contract_agent": "contract_agent",
                             "gate_failed":    "gate_failed"})
    g.add_edge("contract_agent",    "codegen_agent")
    g.add_edge("codegen_agent",     "gate_code")
    g.add_conditional_edges("gate_code", route_after_gate2,
                            {"codegen_agent": "codegen_agent",
                             "testgen_agent": "testgen_agent"})
    g.add_edge("testgen_agent",     "test_runner")
    g.add_edge("test_runner",       "simulator")
    g.add_edge("simulator",         "summary")
    g.add_edge("summary",           END)
    g.add_edge("gate_failed",       END)

    return g.compile()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MAIN
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DEMO_PROMPT = (
    "I need a Vehicle Health & Diagnostics feature: "
    "1) Battery SoC trend analysis — track state-of-charge, "
    "detect degradation, alert when SoC drops below 20%. "
    "2) Tyre pressure anomaly detection — monitor all 4 tyres, "
    "detect slow leaks and sudden blowouts. "
    "Services in Python, data via MQTT topics, health scores via REST."
)


def run_pipeline(user_input: str = DEMO_PROMPT):
    print("━" * 55)
    print("  SDV-Gen MVP │ LangGraph + Groq")
    print(f"  Model: {MODEL}")
    print("━" * 55)
    print(f"\n📝 {user_input[:80]}...\n")

    for sub in ["services", "tests", "contracts"]:
        d = OUT / sub
        if d.exists():
            shutil.rmtree(d)

    pipeline = build_pipeline()
    try:
        print(pipeline.get_graph().draw_ascii())
        print()
    except Exception:
        pass

    initial: PipelineState = {
        "user_input": user_input,
        "spec": None, "design": None,
        "generated_services": None, "generated_tests": None,
        "test_results": None, "sim_results": None,
        "gate_errors": [], "codegen_iteration": 0,
        "codegen_feedback": [], "audit": [], "stage_times": {},
    }

    return pipeline.invoke(initial)


if __name__ == "__main__":
    in_notebook = 'ipykernel' in sys.modules or 'google.colab' in sys.modules
    if in_notebook:
        run_pipeline()
    elif len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        run_pipeline(" ".join(sys.argv[1:]))
    else:
        run_pipeline()