from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Optional

import litellm
from litellm import acompletion

# Suppress verbose provider list messages
litellm.suppress_debug_info = True
litellm.set_verbose = False

import logging

logger = logging.getLogger("swarm")
logging.getLogger("litellm").setLevel(logging.WARNING)

# =========================================================
# LLM Provider Config (loaded from .env or environment)
# =========================================================
# Supported providers via LiteLLM:
#   OpenRouter:  openrouter/google/gemini-2.5-flash
#   Google:      gemini/gemini-2.5-flash
#   OpenAI:      gpt-4o
#   Anthropic:   claude-sonnet-4-6
#   Ollama:      ollama/llama3
#   Any LiteLLM-supported provider works.
#
# Set LLM_API_KEY + LLM_PROVIDER in .env or environment.
# See .env.example for details.

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv is optional; env vars still work

# Map provider name -> env var that LiteLLM expects
_PROVIDER_KEY_MAP = {
    "openrouter": "OPENROUTER_API_KEY",
    "google": "GOOGLE_API_KEY",
    "gemini": "GOOGLE_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "ollama": None,  # no key needed
}

def _setup_api_key() -> None:
    """Set the correct env var for LiteLLM based on LLM_PROVIDER or LLM_API_KEY."""
    api_key = os.getenv("LLM_API_KEY", "")
    provider = os.getenv("LLM_PROVIDER", "").lower()

    if not api_key:
        return  # no key set — user manages env vars directly

    # Auto-detect provider from model prefix if not set
    if not provider:
        model = os.getenv("SWARM_COORD_MODEL", os.getenv("LLM_MODEL", ""))
        if "/" in model:
            provider = model.split("/")[0]

    env_var = _PROVIDER_KEY_MAP.get(provider)
    if env_var and not os.getenv(env_var):
        os.environ[env_var] = api_key

_setup_api_key()

# =========================================================
# Config
# =========================================================
AFFINITY_LIMIT = 3

_default_model = os.getenv("LLM_MODEL", "gemini/gemini-2.5-flash")
DEFAULT_COORD_MODEL = os.getenv("SWARM_COORD_MODEL", _default_model)
DEFAULT_WORKER_MODEL = os.getenv("SWARM_WORKER_MODEL", _default_model)

def _env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except ValueError:
        logger.warning("Invalid integer for %s, using default %d", key, default)
        return default

MAX_PARALLEL = _env_int("SWARM_MAX_PARALLEL", 4)
MAX_LLM_CALLS = _env_int("SWARM_MAX_LLM_CALLS", 30)
MAX_REVISIONS_PER_TASK = _env_int("SWARM_MAX_REVISIONS", 1)

# VISTA mode: parallel drafting + code pruning + reflection
VISTA_ENABLED = os.getenv("SWARM_MODE", "classic").lower() == "vista"
VISTA_DRAFT_COUNT = _env_int("SWARM_DRAFT_COUNT", 3)
VISTA_MAX_REFLECT = _env_int("SWARM_MAX_REFLECT", 2)
VISTA_CODE_TIMEOUT = _env_int("SWARM_CODE_TIMEOUT", 5)


# =========================================================
# Helpers
# =========================================================
def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


_KEY_PATTERN = re.compile(r"(sk-[a-zA-Z0-9_\-]{10,}|AIzaSy[a-zA-Z0-9_\-]{20,})")


def _sanitize_error(err: Exception) -> str:
    """Strip potential API keys from exception messages."""
    msg = str(err)[:300]
    return _KEY_PATTERN.sub("[REDACTED]", msg)


def parse_json_loose(raw: str) -> Any:
    raw = raw.strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    fence_match = re.search(
        r"```(?:json)?\s*(.*?)\s*```",
        raw,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fence_match:
        fenced = fence_match.group(1).strip()
        try:
            return json.loads(fenced)
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    for i, ch in enumerate(raw):
        if ch not in "{[":
            continue
        try:
            obj, _ = decoder.raw_decode(raw[i:])
            return obj
        except json.JSONDecodeError:
            continue

    raise ValueError(f"Could not parse JSON from model output: {raw[:300]}")


# =========================================================
# Code Pruner (VISTA mode)
# =========================================================
_DANGEROUS_IMPORTS = re.compile(
    r"\b(import\s+(os|sys|shutil|subprocess|socket|http|urllib|requests|pathlib)"
    r"|from\s+(os|sys|shutil|subprocess|socket|http|urllib|requests|pathlib)\s+import"
    r"|open\s*\(|exec\s*\(|eval\s*\(|__import__)",
)


@dataclass
class PruneResult:
    is_valid: bool
    feedback: str
    output: str = ""


class CodePruner:
    """Deterministic code verifier. Executes Python code in a sandboxed
    subprocess to check if it actually runs. Only activates in VISTA mode."""

    @staticmethod
    def extract_python(text: str) -> Optional[str]:
        """Pull python code from markdown fences or detect bare code."""
        fence = re.search(
            r"```python\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE
        )
        if fence:
            return fence.group(1).strip()
        if "def " in text or "import " in text or "print(" in text:
            return text.strip()
        return None

    @staticmethod
    def verify(code: str) -> PruneResult:
        if _DANGEROUS_IMPORTS.search(code):
            return PruneResult(False, "Blocked: code uses forbidden imports/builtins.")

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                suffix=".py", delete=False, mode="w", encoding="utf-8"
            ) as f:
                f.write(code)
                tmp_path = f.name

            result = subprocess.run(
                ["python", "-u", tmp_path],
                capture_output=True,
                text=True,
                timeout=VISTA_CODE_TIMEOUT,
            )
            if result.returncode == 0:
                return PruneResult(True, "Code executed successfully.", result.stdout)
            return PruneResult(False, f"Runtime error: {result.stderr[:300]}")

        except subprocess.TimeoutExpired:
            return PruneResult(False, "Timeout: possible infinite loop.")
        except Exception as exc:
            return PruneResult(False, f"Pruner error: {_sanitize_error(exc)}")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)


# =========================================================
# Budget / DTOs
# =========================================================
@dataclass
class Budget:
    max_llm_calls: int
    max_parallel: int
    llm_calls_used: int = 0

    def reserve_call(self) -> None:
        if self.llm_calls_used >= self.max_llm_calls:
            raise RuntimeError(
                f"LLM budget exceeded: {self.llm_calls_used}/{self.max_llm_calls}"
            )
        self.llm_calls_used += 1


@dataclass
class TaskNode:
    id: str
    prompt: str
    required_skills: set[str]
    acceptance_criteria: list[str] = field(default_factory=list)
    budget_weight: int = 1
    depth: int = 0
    origin_agent_id: Optional[str] = None
    parent_task_id: Optional[str] = None

    @property
    def energy(self) -> int:
        return max(1, 5 - self.depth)


@dataclass
class AgentResult:
    top_task_id: str
    task_id: str
    agent_id: str
    agent_name: str
    content: str
    confidence: float
    notes: list[str]
    latency_s: float
    model: str
    revised_from: Optional[str] = None


@dataclass
class EvalVerdict:
    verdict: str
    score: float
    issues: list[str]
    suggested_skills: list[str] = field(default_factory=list)


@dataclass
class RunResult:
    final_answer: str
    task_results: list[AgentResult]
    topology: str
    llm_calls_used: int


# =========================================================
# ID Graph
# =========================================================
class IDNode:
    def __init__(self, node_id: str, tags: Optional[list[str]] = None):
        self.id = node_id
        self.tags: set[str] = set(tags or [])
        self.parent: Optional["IDNode"] = None
        self.children: list["IDNode"] = []

    def add_child(self, child: "IDNode") -> None:
        child.parent = self
        self.children.append(child)

    def remove_child(self, child: "IDNode") -> None:
        self.children = [c for c in self.children if c is not child]
        child.parent = None

    def get_ancestors(self) -> list["IDNode"]:
        result: list["IDNode"] = []
        cur = self.parent
        while cur is not None:
            result.append(cur)
            cur = cur.parent
        return result


class IDCluster(IDNode):
    def __init__(self, node_id: str, name: str, tags: Optional[list[str]] = None):
        super().__init__(node_id, tags)
        self.name = name
        self.shared_memory: list[str] = []

    def remember(self, item: str, limit: int = 8) -> None:
        self.shared_memory.append(item)
        if len(self.shared_memory) > limit:
            self.shared_memory = self.shared_memory[-limit:]


# =========================================================
# Worker agent
# =========================================================
class WorkerAgent(IDNode):
    def __init__(
        self,
        node_id: str,
        name: str,
        skills: list[str],
        system_prompt: str,
        model: str = DEFAULT_WORKER_MODEL,
    ):
        super().__init__(node_id, tags=skills)
        self.name = name
        self.skills = set(skills)
        self.system_prompt = system_prompt
        self.model = model

        self.load = 0
        self.completed = 0
        self.quality_ema = 0.70
        self.recent_failures = 0
        self.local_memory: list[str] = []

    def skill_overlap(self, required: set[str]) -> int:
        return len(self.skills & required)

    def quality_score(self) -> float:
        return self.quality_ema

    def remember(self, item: str, limit: int = 6) -> None:
        self.local_memory.append(item)
        if len(self.local_memory) > limit:
            self.local_memory = self.local_memory[-limit:]

    def update_quality(self, new_score: float) -> None:
        self.completed += 1
        clipped = max(0.0, min(1.0, new_score))
        self.quality_ema = 0.75 * self.quality_ema + 0.25 * clipped

    async def handle(
        self,
        gateway: "LLMGateway",
        top_task_id: str,
        task: TaskNode,
        cluster_context: str = "",
        revised_from: Optional[str] = None,
    ) -> AgentResult:
        self.load += 1
        started = time.perf_counter()

        try:
            criteria = (
                "\n".join(f"- {x}" for x in task.acceptance_criteria)
                or "- Solve the task."
            )
            memory_block = ""
            if self.local_memory:
                memory_block = "\nRecent local memory:\n" + "\n".join(
                    f"- {m}" for m in self.local_memory[-3:]
                )

            cluster_block = (
                f"\nCluster context:\n{cluster_context}\n" if cluster_context else ""
            )

            prompt = f"""
Task:
{task.prompt}

Required skills:
{sorted(task.required_skills)}

Acceptance criteria:
{criteria}
{cluster_block}{memory_block}

Return ONLY JSON:
{{
  "answer": "final answer for this subtask",
  "confidence": 0.0,
  "notes": ["short notes", "risks", "assumptions"]
}}
""".strip()

            data = await gateway.complete_json(
                model=self.model,
                system=self.system_prompt,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=800,
                temperature=0.2,
            )

            answer = str(data.get("answer", "")).strip()
            confidence = float(data.get("confidence", 0.5))
            notes = [str(x) for x in data.get("notes", [])][:6]

            if not answer:
                raise ValueError("Empty answer")

            self.remember(f"{self.name}: {answer[:220]}")

            return AgentResult(
                top_task_id=top_task_id,
                task_id=task.id,
                agent_id=self.id,
                agent_name=self.name,
                content=answer,
                confidence=max(0.0, min(1.0, confidence)),
                notes=notes,
                latency_s=time.perf_counter() - started,
                model=self.model,
                revised_from=revised_from,
            )

        except Exception as e:
            self.recent_failures += 1
            return AgentResult(
                top_task_id=top_task_id,
                task_id=task.id,
                agent_id=self.id,
                agent_name=self.name,
                content=f"[{self.name} failed: {_sanitize_error(e)}]",
                confidence=0.0,
                notes=["execution failure"],
                latency_s=time.perf_counter() - started,
                model=self.model,
                revised_from=revised_from,
            )
        finally:
            self.load -= 1


# =========================================================
# LLM Gateway
# =========================================================
class LLMGateway:
    def __init__(self, budget: Budget, max_retries: int = 2):
        self.budget = budget
        self.max_retries = max_retries

    async def complete_text(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        system: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> str:
        last_error: Optional[Exception] = None

        # litellm can handle system prompt
        if system:
            messages = [{"role": "system", "content": system}] + messages

        self.budget.reserve_call()

        for attempt in range(self.max_retries + 1):
            try:
                response = await asyncio.wait_for(
                    acompletion(
                        model=model,
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        timeout=30,
                    ),
                    timeout=45,
                )

                text = response.choices[0].message.content
                if not text:
                    raise ValueError("Empty response text")
                return text

            except (
                litellm.AuthenticationError,
                litellm.NotFoundError,
            ) as e:
                raise RuntimeError(f"Non-retryable LLM error: {e}") from e

            except Exception as e:
                logger.warning("LLM call attempt %d failed: %s", attempt, e)
                last_error = e
                if attempt >= self.max_retries:
                    break
                wait_time = min(60, 5 * (3**attempt))
                await asyncio.sleep(wait_time)

        raise RuntimeError(f"LLM call failed after retries: {last_error}")

    async def complete_json(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        system: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        raw = await self.complete_text(
            model=model,
            messages=messages,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        data = parse_json_loose(raw)
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object, got {type(data).__name__}")
        return data


# =========================================================
# Registry + routing + clustering
# =========================================================
class SwarmRegistry:
    def __init__(self):
        self.root = IDNode("global")
        self.agents: dict[str, WorkerAgent] = {}
        self._affinity: dict[str, int] = {}

    def register(self, agent: WorkerAgent) -> None:
        self.agents[agent.id] = agent
        self.root.add_child(agent)

    def get_agent(self, agent_id: Optional[str]) -> Optional[WorkerAgent]:
        return self.agents.get(agent_id) if agent_id else None

    def get_cluster(self, agent: WorkerAgent) -> Optional[IDCluster]:
        for anc in agent.get_ancestors():
            if isinstance(anc, IDCluster):
                return anc
        return None

    def cluster_context(self, agent: WorkerAgent) -> str:
        cluster = self.get_cluster(agent)
        if not cluster or not cluster.shared_memory:
            return ""
        return "\n".join(f"- {x}" for x in cluster.shared_memory[-4:])

    def same_cluster(self, a: WorkerAgent, b: WorkerAgent) -> bool:
        ca = self.get_cluster(a)
        cb = self.get_cluster(b)
        return ca is not None and cb is not None and ca.id == cb.id

    def affinity_count(self, a: Optional[WorkerAgent], b: WorkerAgent) -> int:
        if not a:
            return 0
        key = ":".join(sorted([a.id, b.id]))
        return self._affinity.get(key, 0)

    def route(
        self,
        task: TaskNode,
        origin: Optional[WorkerAgent] = None,
        max_candidates: int = 3,
        exclude: Optional[set[str]] = None,
    ) -> list[tuple[WorkerAgent, float]]:
        exclude = exclude or set()
        ranked: list[tuple[WorkerAgent, float]] = []

        for agent in self.agents.values():
            if agent.id in exclude:
                continue

            overlap = agent.skill_overlap(task.required_skills)
            if overlap == 0:
                continue

            transfer_cost = 0.0
            if origin and not self.same_cluster(origin, agent):
                transfer_cost = 1.0

            if task.energy - transfer_cost <= 0:
                continue

            score = (
                overlap * 4.0
                + agent.quality_score() * 2.0
                + (1.5 if origin and self.same_cluster(origin, agent) else 0.0)
                + min(1.5, self.affinity_count(origin, agent) * 0.25)
                + -agent.load * 1.25
                - agent.recent_failures * 0.5
                - transfer_cost
            )
            ranked.append((agent, score))

        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked[:max_candidates]

    def record_team(self, agents: list[WorkerAgent]) -> None:
        uniq: list[WorkerAgent] = []
        seen = set()

        for agent in agents:
            if agent.id not in seen:
                uniq.append(agent)
                seen.add(agent.id)

        for a, b in combinations(uniq, 2):
            key = ":".join(sorted([a.id, b.id]))
            self._affinity[key] = self._affinity.get(key, 0) + 1
            if self._affinity[key] >= AFFINITY_LIMIT:
                self._maybe_cluster(a, b)

    def _maybe_cluster(self, a: WorkerAgent, b: WorkerAgent) -> None:
        if self.same_cluster(a, b):
            return

        cluster = IDCluster(
            node_id=f"cluster_{a.id}_{b.id}",
            name=f"Team({a.name},{b.name})",
            tags=sorted(list(a.tags | b.tags)),
        )

        for agent in (a, b):
            if agent.parent:
                agent.parent.remove_child(agent)
            cluster.add_child(agent)

        self.root.add_child(cluster)

    def topology_text(self) -> str:
        lines: list[str] = []

        def walk(node: IDNode, indent: str = "") -> None:
            if isinstance(node, IDCluster):
                lines.append(f"{indent}- {node.id} [Cluster: {node.name}]")
            elif isinstance(node, WorkerAgent):
                lines.append(
                    f"{indent}- {node.id} [{node.name}] "
                    f"skills={sorted(node.skills)} "
                    f"q={node.quality_score():.2f} "
                    f"load={node.load}"
                )
            else:
                lines.append(f"{indent}- {node.id}")

            for child in node.children:
                walk(child, indent + "  ")

        walk(self.root)
        return "\n".join(lines)


# =========================================================
# Runtime
# =========================================================
class SwarmRuntime:
    def __init__(
        self,
        registry: SwarmRegistry,
        gateway: LLMGateway,
        coord_model: str = DEFAULT_COORD_MODEL,
    ):
        self.registry = registry
        self.gateway = gateway
        self.coord_model = coord_model
        self.semaphore = asyncio.Semaphore(gateway.budget.max_parallel)

    async def decompose(self, user_input: str) -> list[TaskNode]:
        available_skills = sorted(
            {skill for agent in self.registry.agents.values() for skill in agent.skills}
        )

        prompt = f"""
Break the user request into concrete subtasks.

Available agent skills:
{available_skills}

Return ONLY JSON:
{{
  "strategy": "brief plan",
  "subtasks": [
    {{
      "prompt": "clear subtask prompt",
      "required_skills": ["skill1", "skill2"],
      "acceptance_criteria": ["criterion 1", "criterion 2"],
      "budget_weight": 1
    }}
  ]
}}

User request:
{user_input}
""".strip()

        try:
            data = await self.gateway.complete_json(
                model=self.coord_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1000,
                temperature=0.0,
            )
            items = data.get("subtasks", []) or []
            tasks: list[TaskNode] = []

            for item in items:
                req = set(str(x) for x in item.get("required_skills", []))
                if not req:
                    continue
                tasks.append(
                    TaskNode(
                        id=new_id("task"),
                        prompt=str(item["prompt"]).strip(),
                        required_skills=req,
                        acceptance_criteria=[
                            str(x) for x in item.get("acceptance_criteria", [])
                        ][:6],
                        budget_weight=int(item.get("budget_weight", 1)),
                    )
                )

            if tasks:
                return tasks

        except Exception as exc:
            logger.warning("decompose failed, using fallback: %s", exc)

        return [
            TaskNode(
                id=new_id("task"),
                prompt=user_input,
                required_skills=self._infer_skills(user_input),
                acceptance_criteria=["Solve the user request directly and clearly."],
            )
        ]

    def _infer_skills(self, text: str) -> set[str]:
        low = text.lower()
        guessed: set[str] = {"reasoning"}

        keyword_map = {
            "coding": ["code", "api", "python", "bug", "test", "function", "refactor"],
            "research": ["research", "analyze", "compare", "summary", "pros", "cons"],
            "planning": ["plan", "architecture", "design", "roadmap", "strategy"],
            "review": ["review", "critique", "risks", "weakness", "qa"],
            "testing": ["test", "unit", "integration", "coverage"],
            "analysis": ["analyze", "tradeoff", "metrics"],
        }

        for skill, keywords in keyword_map.items():
            if any(re.search(rf"\b{k}\b", low) for k in keywords):
                guessed.add(skill)

        return guessed

    async def evaluate(self, task: TaskNode, result: AgentResult) -> EvalVerdict:
        prompt = f"""
Evaluate a subtask result.

Subtask:
{task.prompt}

Acceptance criteria:
{task.acceptance_criteria}

Agent answer:
{result.content}

Return ONLY JSON:
{{
  "verdict": "accept|revise|reroute",
  "score": 0.0,
  "issues": ["short issue list"],
  "suggested_skills": ["optional", "skills"]
}}
""".strip()

        try:
            data = await self.gateway.complete_json(
                model=self.coord_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500,
                temperature=0.0,
            )
            return EvalVerdict(
                verdict=str(data.get("verdict", "accept")),
                score=float(data.get("score", 0.5)),
                issues=[str(x) for x in data.get("issues", [])][:6],
                suggested_skills=[str(x) for x in data.get("suggested_skills", [])][:6],
            )
        except Exception as e:
            return EvalVerdict(
                verdict="accept" if result.confidence >= 0.6 else "revise",
                score=result.confidence,
                issues=[f"Evaluator fallback: {e}"],
                suggested_skills=[],
            )

    async def _execute_one(self, top_task_id: str, task: TaskNode) -> AgentResult:
        async with self.semaphore:
            origin_agent = self.registry.get_agent(task.origin_agent_id)
            candidates = self.registry.route(
                task, origin=origin_agent, max_candidates=3
            )

            if not candidates:
                return AgentResult(
                    top_task_id=top_task_id,
                    task_id=task.id,
                    agent_id="none",
                    agent_name="NoAgent",
                    content="No suitable agent found.",
                    confidence=0.0,
                    notes=["routing failure"],
                    latency_s=0.0,
                    model="none",
                )

            primary = candidates[0][0]
            cluster_context = self.registry.cluster_context(primary)

            result = await primary.handle(
                gateway=self.gateway,
                top_task_id=top_task_id,
                task=task,
                cluster_context=cluster_context,
            )

            verdict = await self.evaluate(task, result)
            primary.update_quality(verdict.score)

            if verdict.verdict == "accept" or task.depth >= MAX_REVISIONS_PER_TASK:
                cluster = self.registry.get_cluster(primary)
                if cluster:
                    cluster.remember(f"{primary.name}: {result.content[:200]}")
                return result

            revised_skills = set(task.required_skills) | set(verdict.suggested_skills)
            revised_task = TaskNode(
                id=new_id("task"),
                prompt=(
                    f"{task.prompt}\n\n"
                    f"Revise the answer using these issues:\n"
                    + "\n".join(f"- {issue}" for issue in verdict.issues)
                ),
                required_skills=revised_skills,
                acceptance_criteria=task.acceptance_criteria,
                budget_weight=task.budget_weight,
                depth=task.depth + 1,
                origin_agent_id=primary.id,
                parent_task_id=task.id,
            )

            exclude = {primary.id} if verdict.verdict == "reroute" else set()
            follow_up = self.registry.route(
                revised_task,
                origin=primary,
                max_candidates=3,
                exclude=exclude,
            )
            revision_agent = follow_up[0][0] if follow_up else primary
            revised_context = self.registry.cluster_context(revision_agent)

            revised = await revision_agent.handle(
                gateway=self.gateway,
                top_task_id=top_task_id,
                task=revised_task,
                cluster_context=revised_context,
                revised_from=primary.id,
            )

            second_verdict = await self.evaluate(task, revised)
            revision_agent.update_quality(second_verdict.score)

            chosen = revised if second_verdict.score >= verdict.score else result
            cluster = self.registry.get_cluster(
                revision_agent if chosen is revised else primary
            )
            if cluster:
                cluster.remember(f"{chosen.agent_name}: {chosen.content[:200]}")
            return chosen

    # ----- VISTA: Parallel Drafting + Pruning + Reflection -----

    async def _execute_vista(self, top_task_id: str, task: TaskNode) -> AgentResult:
        """Draft & Prune: run multiple agents in parallel, verify code, pick best."""
        async with self.semaphore:
            origin_agent = self.registry.get_agent(task.origin_agent_id)
            candidates = self.registry.route(
                task, origin=origin_agent, max_candidates=VISTA_DRAFT_COUNT,
            )
            if not candidates:
                return AgentResult(
                    top_task_id=top_task_id, task_id=task.id,
                    agent_id="none", agent_name="NoAgent",
                    content="No suitable agent found.", confidence=0.0,
                    notes=["routing failure"], latency_s=0.0, model="none",
                )

            # 1. Parallel Drafting — all candidates work simultaneously
            cluster_ctx = self.registry.cluster_context(candidates[0][0])
            drafts = await asyncio.gather(*(
                agent.handle(
                    gateway=self.gateway, top_task_id=top_task_id,
                    task=task, cluster_context=cluster_ctx,
                )
                for agent, _ in candidates
            ), return_exceptions=True)

            valid_drafts: list[AgentResult] = []
            pruner = CodePruner()

            for i, draft in enumerate(drafts):
                if isinstance(draft, BaseException):
                    logger.warning("VISTA draft %d failed: %s", i, draft)
                    continue

                # 2. Code Pruning — if response contains code, verify it
                code = pruner.extract_python(draft.content)
                if code:
                    check = pruner.verify(code)
                    if not check.is_valid:
                        logger.info(
                            "VISTA pruned %s: %s", draft.agent_name, check.feedback
                        )
                        draft.notes.append(f"pruned: {check.feedback}")
                        agent_obj = self.registry.get_agent(draft.agent_id)
                        if agent_obj:
                            agent_obj.update_quality(0.2)
                        continue
                    draft.notes.append("code verified")

                valid_drafts.append(draft)

            # Pick best surviving draft
            if valid_drafts:
                valid_drafts.sort(key=lambda d: d.confidence, reverse=True)
                best = valid_drafts[0]
                agent_obj = self.registry.get_agent(best.agent_id)
                if agent_obj:
                    agent_obj.update_quality(best.confidence)
                    cluster = self.registry.get_cluster(agent_obj)
                    if cluster:
                        cluster.remember(f"{best.agent_name}: {best.content[:200]}")
                return best

            # 3. Reflection — all drafts pruned, rewrite prompt and retry
            return await self._reflect_and_retry(
                top_task_id, task, drafts, depth=0,
            )

    async def _reflect_and_retry(
        self,
        top_task_id: str,
        task: TaskNode,
        failed_drafts: list[Any],
        depth: int,
    ) -> AgentResult:
        """Structural reflection: analyze failures, rewrite prompt, retry."""
        if depth >= VISTA_MAX_REFLECT:
            # Give up — return best failed draft or error
            for d in failed_drafts:
                if isinstance(d, AgentResult):
                    d.notes.append("reflection limit reached")
                    return d
            return AgentResult(
                top_task_id=top_task_id, task_id=task.id,
                agent_id="reflect", agent_name="Reflector",
                content="All drafts failed after reflection.",
                confidence=0.0, notes=["max reflection depth"],
                latency_s=0.0, model=self.coord_model,
            )

        # Collect error feedback
        errors = []
        for d in failed_drafts:
            if isinstance(d, AgentResult):
                errors.extend(n for n in d.notes if "pruned:" in n)
            elif isinstance(d, BaseException):
                errors.append(str(d)[:200])

        prompt = f"""All {len(failed_drafts)} agent drafts failed verification.

Errors:
{json.dumps(errors[:6], ensure_ascii=False)}

Original task:
{task.prompt}

Rewrite the task instructions to avoid these errors. Be more specific about:
- Expected output format
- Edge cases to handle
- What NOT to do

Return ONLY JSON: {{"rewritten_prompt": "improved task prompt"}}"""

        try:
            data = await self.gateway.complete_json(
                model=self.coord_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=600, temperature=0.3,
            )
            new_prompt = str(data.get("rewritten_prompt", task.prompt))
        except Exception as exc:
            logger.warning("Reflection LLM call failed: %s", exc)
            new_prompt = task.prompt

        # Create revised task with new prompt
        revised = TaskNode(
            id=new_id("task"),
            prompt=new_prompt,
            required_skills=task.required_skills,
            acceptance_criteria=task.acceptance_criteria,
            budget_weight=task.budget_weight,
            depth=task.depth + 1,
            origin_agent_id=task.origin_agent_id,
            parent_task_id=task.id,
        )

        logger.info("VISTA reflection round %d, retrying with rewritten prompt", depth + 1)

        # Retry with single best agent (not full parallel — save budget)
        candidates = self.registry.route(revised, max_candidates=1)
        if not candidates:
            return AgentResult(
                top_task_id=top_task_id, task_id=revised.id,
                agent_id="reflect", agent_name="Reflector",
                content="No agents available after reflection.",
                confidence=0.0, notes=["no candidates post-reflect"],
                latency_s=0.0, model=self.coord_model,
            )

        agent = candidates[0][0]
        result = await agent.handle(
            gateway=self.gateway, top_task_id=top_task_id,
            task=revised, cluster_context=self.registry.cluster_context(agent),
        )

        # Verify the retry result
        pruner = CodePruner()
        code = pruner.extract_python(result.content)
        if code:
            check = pruner.verify(code)
            if not check.is_valid:
                return await self._reflect_and_retry(
                    top_task_id, revised, [result], depth=depth + 1,
                )
            result.notes.append("code verified after reflection")

        agent.update_quality(result.confidence)
        return result

    async def aggregate(self, original_task: str, results: list[AgentResult]) -> str:
        if not results:
            return "No successful results."

        payload = [
            {
                "agent": r.agent_name,
                "model": r.model,
                "confidence": r.confidence,
                "notes": r.notes,
                "content": r.content,
            }
            for r in results
        ]

        prompt = f"""
Synthesize a final answer for the user.

Original request:
{original_task}

Subtask results:
{json.dumps(payload, ensure_ascii=False, indent=2)}

Return ONLY JSON:
{{
  "final_answer": "merged final answer",
  "open_risks": ["optional caveats"]
}}
""".strip()

        try:
            data = await self.gateway.complete_json(
                model=self.coord_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1200,
                temperature=0.1,
            )
            answer = str(data.get("final_answer", "")).strip()
            risks = [str(x) for x in data.get("open_risks", [])]
            if risks:
                answer += "\n\nOpen risks / caveats:\n" + "\n".join(
                    f"- {r}" for r in risks
                )
            return answer or "\n\n".join(r.content for r in results)
        except Exception as exc:
            logger.warning("aggregate failed, returning raw results: %s", exc)
            return "\n\n".join(f"[{r.agent_name}] {r.content}" for r in results)

    async def run(self, user_input: str) -> RunResult:
        top_task_id = new_id("run")
        subtasks = await self.decompose(user_input)

        executor = self._execute_vista if VISTA_ENABLED else self._execute_one
        raw_results = await asyncio.gather(
            *(executor(top_task_id, task) for task in subtasks),
            return_exceptions=True,
        )

        task_results: list[AgentResult] = []
        for i, r in enumerate(raw_results):
            if isinstance(r, BaseException):
                logger.warning("subtask %s failed: %s", subtasks[i].id, r)
                task_results.append(AgentResult(
                    top_task_id=top_task_id,
                    task_id=subtasks[i].id,
                    agent_id="error",
                    agent_name="ErrorHandler",
                    content=f"Subtask failed: {_sanitize_error(r)}",
                    confidence=0.0,
                    notes=["exception in gather"],
                    latency_s=0.0,
                    model="none",
                ))
            else:
                task_results.append(r)

        used_agents = [
            agent for r in task_results
            if (agent := self.registry.get_agent(r.agent_id)) is not None
        ]
        self.registry.record_team(used_agents)

        final_answer = await self.aggregate(user_input, task_results)

        return RunResult(
            final_answer=final_answer,
            task_results=task_results,
            topology=self.registry.topology_text(),
            llm_calls_used=self.gateway.budget.llm_calls_used,
        )


# =========================================================
# Build system
# =========================================================
def build_swarm() -> SwarmRuntime:
    budget = Budget(max_llm_calls=MAX_LLM_CALLS, max_parallel=MAX_PARALLEL)
    gateway = LLMGateway(budget=budget)
    registry = SwarmRegistry()

    registry.register(
        WorkerAgent(
            node_id="agent_coder",
            name="Coder",
            skills=["coding", "python", "typescript", "debugging", "testing"],
            model=os.getenv("SWARM_CODER_MODEL", DEFAULT_COORD_MODEL),
            system_prompt=(
                "You are a senior software engineer. "
                "Produce practical, correct, implementation-ready answers."
            ),
        )
    )

    registry.register(
        WorkerAgent(
            node_id="agent_researcher",
            name="Researcher",
            skills=["research", "search", "analysis", "summarization"],
            model=os.getenv("SWARM_RESEARCH_MODEL", DEFAULT_WORKER_MODEL),
            system_prompt=(
                "You are a precise researcher. "
                "Summarize clearly, surface assumptions, and avoid unsupported claims."
            ),
        )
    )

    registry.register(
        WorkerAgent(
            node_id="agent_planner",
            name="Planner",
            skills=["planning", "strategy", "architecture", "reasoning"],
            model=os.getenv("SWARM_PLANNER_MODEL", DEFAULT_COORD_MODEL),
            system_prompt=(
                "You are a systems architect. "
                "Decompose work, design execution plans, and optimize for clarity and leverage."
            ),
        )
    )

    registry.register(
        WorkerAgent(
            node_id="agent_critic",
            name="Critic",
            skills=["review", "qa", "testing", "critique", "risk"],
            model=os.getenv("SWARM_CRITIC_MODEL", DEFAULT_COORD_MODEL),
            system_prompt=(
                "You are a strict reviewer. "
                "Find weaknesses, contradictions, missing cases, and ways to improve quality."
            ),
        )
    )

    return SwarmRuntime(
        registry=registry,
        gateway=gateway,
        coord_model=DEFAULT_COORD_MODEL,
    )


# =========================================================
# Demo
# =========================================================
async def main() -> None:
    swarm = build_swarm()

    demo_tasks = [
        "Write a small Python REST API with a /health endpoint and explain the structure.",
        "Analyze the trade-offs of microservices versus a modular monolith.",
        "Write a unit test strategy for an email validation function and identify edge cases.",
    ]

    for i, task in enumerate(demo_tasks, start=1):
        print("=" * 80)
        print(f"Task {i}: {task}")
        print("=" * 80)

        result = await swarm.run(task)

        print("\nFINAL ANSWER\n" + "-" * 80)
        print(result.final_answer)

        print("\nSUBTASK RESULTS\n" + "-" * 80)
        for item in result.task_results:
            print(
                f"[{item.agent_name}] conf={item.confidence:.2f} "
                f"model={item.model} latency={item.latency_s:.2f}s"
            )
            print(item.content)
            if item.notes:
                print("notes:", item.notes)
            print()

        print("TOPOLOGY\n" + "-" * 80)
        print(result.topology)
        print(f"\nLLM calls used so far: {result.llm_calls_used}\n")


if __name__ == "__main__":
    asyncio.run(main())
